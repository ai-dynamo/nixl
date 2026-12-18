# Chaos test

`tests/chaos_test.py` runs many Agent processes against one metadata server (ETCD, or with
`--provider tcpstore` a PyTorch TCPStore), keeps them busy with
stores and loads, kills and restarts them at random, and fails when data is corrupt,
lost, or when a process stops making progress. It uses the Python bindings, direct
I/O disks and location hints (remote stores), so it exercises every layer of a
cluster. It is not part of `cargo test` (it needs minutes, 1 GiB of disk per node
and the native binding, NIXL and `etcd`, or PyTorch for `--provider tcpstore`).

```sh
# The interpreter has the NIXL wheels built with NIXL SSD Pooling installed (built with
# contrib/build-wheel.sh --build-ssd-pooling), so `import nixl.ssd_pooling`
# works and brings its own NIXL/UCX. tools/chaos_local.sh and tools/chaos_wheels.sh do this for you.
python tests/chaos_test.py \
    --procs 16 --duration 120 --heal-secs 15            # defaults; seed is printed
python tests/chaos_test.py --seed 1234 ...             # same chaos schedule
# TCPStore instead of etcd (PyTorch in the server's interpreter, not in the Agents'):
NIXL_SSD_POOLING_TCPSTORE_PYTHON=/path/to/python-with-torch \
    python tests/chaos_test.py --provider tcpstore ...
```

Exit status 0 passes, 1 fails (the work dir with all disks and per-node logs is kept
and printed), 77 skips (no `etcd`, or no PyTorch for the TCPStore server). The Agent preallocates its disk: 16 nodes need
16 GiB free in `--workdir`.

## Workload (`tests/chaos_worker.py`)

Each node is one process with its own Agent (`direct_io=True`, ETCD discovery), a
1 GiB disk file (`unit_bytes` 4096) and a page-aligned buffer pool. It keeps
`--outstanding` (6) batches of 1–4 objects in flight:

- **store** (40 %): random keys, each to a random node chosen by `location_hints`
  (15 % to itself), i.e. mostly remote stores.
- **load** (52 %): half of the keys were stored by this process before, half are random
  keys it never stored (possibly stored by others, otherwise absent). Hints are the
  node it stored to, none (ETCD lookup) or a random node. 2 % of the batches are
  cancelled right after submission; 4 % of the loads of own keys ask for a wrong length.
- **exists** (8 %).

Keys are `chaos-key-NNNNNNN`, values are 4–32 KiB in 4 KiB steps (direct I/O needs
`unit_bytes` multiples). Size and content are a function of the key alone and a fixed
seed (`tests/chaos_common.py`), so all processes agree on every key's value and any
load can be verified without coordination. The first 32 bytes name the key and size,
so misdirected data is recognisable.

### Capacity

The key space is `max_keys(disk)`: the number of 32 KiB values that fit the payload units of
one disk (geometry in [g3_compressed_snapshot_protocol.md](g3_compressed_snapshot_protocol.md)).

## Chaos (`chaos_test.py`)

On average every `--chaos-interval` (3 s) one to three nodes (never below
`--min-alive`, default half) are hurt, for up to `--max-downtime` seconds:

- `SIGKILL` (60 %) or `SIGTERM` (20 %; 75 % and 25 % without `--freeze`): the node drains, closes CLEAN and exits 0 (or
  reports that its close failed, see `CLOSE_FAILED`);
- with `--freeze`, also `SIGSTOP`/`SIGCONT` (20 %; see known problems).

A dead node is restarted either on its previous disk image or on a deleted one (50 %
each). A crash during startup, a restart on a half written image and stale ETCD
records of the previous incarnation are covered by this. After `--duration` seconds the
chaos stops, every node is restarted and, once the cluster was undisturbed for a while,
has to work again (**heal phase**, a [quiet window](#quiet-windows)), then all nodes are
stopped with `SIGTERM` and have to exit cleanly.

## Assertions

Failures reported by a node end the run immediately (kind in brackets):

| Check | Kind |
|---|---|
| Every successful load is byte-identical to the key's value. Failed loads may leave anything in the buffer. | `CORRUPT` |
| A load with a length different from the stored one never succeeds (no truncated read). | `TRUNCATED_READ` |
| A key stored successfully on a node that was not disturbed (killed, stopped, frozen) since, and that has been back up for the discovery grace period (below), is found by loads that can reach it (own disk, or the owner is hinted), and by `exists`: `NOT_FOUND` means lost data. | `DATA_LOST` |
| `SUCCESS` names a node as owner, a store lands on the hinted node, other statuses carry no owner; a store never answers `NOT_FOUND`. | `BAD_OWNER`, `STORE_FAILED` |
| A batch that was cancelled, or whose client deadline (15 s) passed, reaches a terminal state within 10 s. A node's main loop never stalls longer than `--stall-secs`. | `DEADLOCK` |
| After draining there are no retained or in-progress handles. | `LEAK` |
| A restart after a clean close replays exactly the keys it held (reported `STORED` and not `REMOVED` since: an eviction, or a store whose announcement failed and was taken back, removes a key) (`replay_existing_keys`); a restart on a deleted disk replays none; a restart after an unclean exit (`SIGKILL`) recovers the last committed snapshot ([compressed snapshots](g3_compressed_snapshot_protocol.md)), which the node cannot predict. It must still find the keys of its last clean close or last recovery (`<disk>.floor`, forgotten once a key was removed) and no key outside the key space; the loads verify the values. | `RECOVERY_MISMATCH` |
| A result has one entry per submitted object, in order. | `BAD_RESULT` |
| A load from a healthy owner (see `DATA_LOST`) submitted in a [quiet window](#quiet-windows) answers anything but `SUCCESS` (a load the test cancelled, or one in a batch with a deliberately wrong length, is not judged). | `QUIET_ERROR` |

The orchestrator fails the run for:

| Check | Kind |
|---|---|
| A node exits or crashes without being told to (also in its startup). | `UNEXPECTED_EXIT`, `STARTUP_FAILED`, `STARTUP_TIMEOUT` |
| A node completes no transfer (any terminal status) for `--stall-secs` (20 s, above the 15 s UCX timeout a `close` may wait for a killed peer), or sends no heartbeat. Its outstanding batches and stacks are dumped to its log. A single dead node must not stop the others. | `STALL` |
| A node has no successful transfer for three times that. | `NO_SUCCESS` |
| A node is not able to store *and* load again in a quiet window. | `NOT_HEALED` |
| Fewer than 10 loads were judged in a quiet window. | `NO_COVERAGE` |
| `SIGTERM` is not honoured or the node exits non-zero. | `SHUTDOWN_HANG`, `UNCLEAN_SHUTDOWN` |
| A node's `close` raises (it could not drain or retire native resources) although no other node was killed or frozen in the 11 s the Agent's close waits for its tasks plus UCX's failure time before it was stopped (or in the 11 s after), or at the final stop of all nodes. A task that waits for a transfer to a killed peer outlasts the drain limit, so a failed close right after a kill is only counted (`close_failed_explained`); the node exits and its disk is treated as unclean. | `CLOSE_FAILED` |
| More than `--max-strict-error-rate` (25 %, a sanity limit) of the loads that must succeed (see `DATA_LOST`) return `ERROR` while the chaos runs. | `STRICT_ERRORS` |
| More than `--max-local-store-error-rate` (2 %) of the stores to the own disk fail. | `LOCAL_STORES_FAILING` |

"Not killed since" is tracked by the orchestrator: it increments a per-node counter in a
shared memory file just before it kills (or freezes) a node and when the node is ready
again. A node remembers the owner's counter when it stored a key and expects the key
only while the counter is unchanged, read when the load completes.

## Quiet windows

While the disturber keeps killing nodes, nothing can be expected of the cluster: a load
fails when its owner, its requester or the connections in between are being disturbed, and
the rate of such failures only measures how hard the chaos hits. What the system has to
guarantee is that it **serves again once it is left alone**. So the loads are judged in
*quiet windows*, in which the chaos is paused:

1. every dead or frozen node is restarted (`wait_all_up`);
2. the cluster is left undisturbed for `--quiet-secs`, by default `DISCOVERY_GRACE_SECS` (the
   peers rediscover restarted nodes) plus UCX's failure time for the transports of `UCX_TLS`
   (`(UCX_RC_MLX5_RETRY_COUNT + 1) * UCX_RC_MLX5_TIMEOUT`, about 9 s for RDMA with the UCX
   defaults, 0 for TCP; what UCX needs to give up its connections to the dead incarnations)
   plus a margin of 2 s. An untypical timer, such as the 30 s `UCX_UD_MLX5_TIMEOUT` of the
   wire-up, needs a larger `--quiet-secs`;
3. for the next `--quiet-measure-secs` (the heal phase: `--heal-secs`), every load from a healthy owner that
   a worker submits (the loads of `DATA_LOST`) has to answer `SUCCESS`: `QUIET_ERROR`, judged
   by the worker at once (`cc.QuietWindow`, a shared memory slot like the generations),
   and every node has to store and load again (`NOT_HEALED`);
4. the window closes, the loads submitted last finish (6 s, above the load timeout; a load
   that finishes later is not judged) and the chaos goes on.

The heal phase at the end is such a window. With `--breather-every N` one follows every N
seconds of chaos, which also finds a cluster that gets stuck for good in the middle of a
long soak.

**Discovery grace.** A lookup that meets no live owner answers `NOT_FOUND`, never `ERROR`
(`keyloc` is a hint; a dead, retired or not yet rediscovered owner is a miss). `ERROR` is
only for lookups that cannot be answered (ETCD unreachable, corrupt data). So after a
disturbance a miss for a key the owner still holds is legitimate until its peers
rediscovered it. The orchestrator also records, per node (`incarnations.bin`, written by
`Incarnations` in `chaos_common.py`), when the node last became ready (0 while it is down,
stopping, starting or frozen). `DATA_LOST` is only raised when that moment is at least
`DISCOVERY_GRACE_SECS` (8 s, above the ETCD heartbeat/peer-discovery propagation of a few
seconds) before the lookup was submitted (`chaos_common.discoverable`); a lookup of a node
that was never disturbed since the store still fires.

`ERROR` is allowed wherever a peer died for loads and stores that are sent to the dead
owner (hinted) and for failed transfers; a lookup through ETCD never needs it
(the dead owner is a miss). Also allowed: concurrent
stores of the same identity on one disk (`BUSY`, see `docs/store.md`).

## Dead owners (`--dead-owner-prob`, default 0 = off; 0.1 is a good value)

A node killed with `SIGKILL` never retires its ETCD records: its member record, its
`keyloc/` entries and its `diskid-lookup/` entries stay. The other nodes' lookups
(loads and `exists` without location hints) must treat such an owner as absent: a key that
also has a live owner is found, a key with only dead owners is `NOT_FOUND` (not `ERROR`, not
a hit), and the dead owner never fails the lookup or the other keys of its batch. With
`--dead-owner-prob P`, each node that is hurt is, with probability `P`, SIGKILLed (a *stale
kill*; the draw is made only when the option is on, so other seeds keep their schedule) and
restarted on an empty disk: a previous image would recover a snapshot with its keys.
Needs `--procs` of at least 3.

Meanwhile every worker stores *probe keys* (`cd-<node index>-<incarnation>-NNNNN`, at most
160 per incarnation) on one other node (**solo**) or two other nodes (**pair**), no node
else, and looks them up without hints, in batches of 1–4 (loads and `exists`), more often
after some node lost its data. A lookup is judged when the owner lost the key (restart
on an empty disk) and the replacement had been ready for one second at
submission and was still the same incarnation at completion (for `exists`, which is a
best-effort fast path answered from the metadata provider and may still name the previous
incarnation until the new one is discovered, for the discovery grace period of 8 s;
loads are exact and are judged after one second). A probe whose target lost data between
submission and completion of the store is dropped: the store may have been served by a
later incarnation, which legitimately holds the key:

| Check | Kind |
|---|---|
| A solo key whose owner lost it is not found; a successful load is impossible, a successful `exists` only within the discovery grace. | `DEAD_OWNER_HIT` |
| A pair key with an owner that was never down since the store is never `NOT_FOUND`, also while its other owner is dead or replaced; successful loads are byte-identical. | `DATA_LOST`, `CORRUPT` |
| At most `--max-dead-owner-error-rate` (25 %, a sanity limit: the lookups run while the chaos disturbs other nodes too, and a connection to a node that was just restarted may fail; wrong answers are judged exactly, see above) of the judged lookups return `ERROR`. | `DEAD_OWNER_ERRORS` |
| Fewer than 20 judged lookups although at least 2 stale kills happened. | `NO_COVERAGE` |

Peers keep being discovered after a kill: the pair keys of live owners are loaded from
nodes that were discovered through ETCD, and the heal phase needs every node to store and load again.

Not covered: a PeerDirectory that rejects one peer's record. Through ETCD the real directory (`PeerPool`) cannot be made to reject
a record: invalid records (empty backend, bad instance) are dropped by the record parser
before the directory, owner names are pre-filtered, and the transfer metadata blob is not
validated until a connection is made. It stays covered by the unit test
`directory_rejection_does_not_abort_discovery` (`crates/ssd_pooling/tests/etcd.rs`).

## Providers (`--provider {etcd,tcpstore}`, default `etcd`; env `CHAOS_PROVIDER`)

The workload, the chaos and every assertion are the same for both; only the metadata
server and the Agents' `peer_discovery_method` and `key_lookup_method` differ.

- **`etcd`**: one etcd on two free loopback ports (see "Running on wheels" below), a fresh
  `NIXL_ETCD_NAMESPACE`.
- **`tcpstore`**: a PyTorch `TCPStore` server in its own process (`start_server` of
  `tests/with_tcpstore.py`, libuv backend; the interpreter is `NIXL_SSD_POOLING_TCPSTORE_PYTHON`,
  default the test's own). The server binds
  port 0 itself and reports the port, so there is no pick-then-bind race and no fixed port.
  The namespace `chaos-<uuid>` is unique per run. The Agents get
  `{"type": "tcpstore", "host": "127.0.0.1", "port": ..., "namespace": ...}` and import no PyTorch.

Only Agents are killed; the metadata server is never restarted or killed (TCPStore is
volatile and has no failover, `docs/tcpstore.md`). It is stopped at the end.

What differs for TCPStore and why the checks stay unchanged:

- Liveness is an application heartbeat that readers expire after 5 s (`docs/tcpstore.md`).
  A killed node's member record therefore turns stale within 5 s. A restarted node claims
  the member slot of its name with a new epoch (the previous incarnation is replaced; the
  old, dead one has no heartbeat left to be fenced). `DISCOVERY_GRACE_SECS` (8 s) covers
  heartbeat expiry plus the discovery period, so `DATA_LOST` and the dead-owner checks
  are the same for both providers.
- A dead owner is a miss (`NOT_FOUND`), a malformed or unreachable store is an error: the
  same semantics as ETCD (`docs/tcpstore.md`, Lookup). `--dead-owner-prob` therefore applies
  unchanged: after a stale kill the member record is expired or replaced, the `keyloc/` and
  `disk/` records stay, and lookups must skip the retired owner.
- Not covered for TCPStore, as for ETCD: a server restart or data loss (not simulated, see
  above) and PeerDirectory rejections (unit tests of the crate).

## Options

`--provider`, `--procs`, `--duration`, `--heal-secs`, `--quiet-secs`, `--quiet-measure-secs`,
`--breather-every`, `--max-strict-error-rate`, `--seed`, `--disk-bytes`, `--keys`,
`--outstanding`, `--stall-secs`, `--chaos-interval` (0 disables the chaos: a pure
concurrency test), `--max-downtime`, `--min-alive`, `--freeze`, `--direct-receive`, `--dead-owner-prob`, `--max-dead-owner-error-rate`,
`--workdir`, `--keep`.

## Known problems found by the test

These make the run fail when the option is enabled:

- **`--direct-receive`**: when an owner is killed, loads in flight to it stay `IN_PROG`
  (`direct_quarantined_handles`) for longer than `--stall-secs`; with six batches
  outstanding a requester can end up with all of them parked and stalls (`STALL`).
  The Agent API allows this (the buffer cannot be handed back before the transfer is
  known to be dead), but one dead owner can thereby stop its requesters.
- **`--freeze`**: a process that was stopped for a few seconds aborts after `SIGCONT`
  with `ucp_request.inl: Fatal: unexpected error: Endpoint timeout` (`SIGABRT`).

## Running on wheels (`tools/chaos_wheels.sh`)

`tools/chaos_wheels.sh` installs the wheels (`WHEEL_DIR`: the backend wheel and the meta wheel
from `contrib/build-wheel.sh --build-ssd-pooling`) into a throwaway venv, so the nodes run on
the NIXL/UCX of the wheels and nothing of an installed NIXL leaks in, and runs
`tests/chaos_test.py`. With `CHAOS_TRANSPORT=rdma` (the default) every node talks over the
host's RDMA NIC (loopback RC/UD verbs with `UCX_TLS=rc_mlx5,ud_mlx5,self,cuda_copy` and
`UCX_NET_DEVICES=<device>:<port>`, no TCP) and with the reliable-connection timeout shortened to
250 ms (`UCX_RC_MLX5_TIMEOUT`, UCX: 1 s; a transfer to a killed peer fails after 8 retries, so
2 s instead of 9 s, which keeps the quiet period of a window and the stuck tasks of a closing
node short). `CHAOS_TRANSPORT=default` leaves the transport to the chaos test and runs on any
host. The logs are kept in `<workdir>/logs/` (also on failure); everything else in the work
directory (node disks and key files, etcd data, the venv with the wheels) is deleted when the
script ends, also on failure and when the script gets TERM, INT or HUP (not after SIGKILL);
`CHAOS_KEEP=1` keeps it for debugging.

Requirements of the RDMA transport: `/dev/infiniband`, `memlock` unlimited and `IPC_LOCK` (in a
container), and an ACTIVE RoCE v2 port (an IPv6 link-local GID is enough; the script prefers a
port with an IPv4 address). `RDMA_DEVICE=mlx5_2:1` overrides the port choice. The UCX must be
built with rdma-core headers so that it has `rc_mlx5`; the script fails early if the UCX it finds
(`UCX_PATH`) has none.

etcd listens on two loopback ports that `chaos_test.py` picks free (never fixed ports: several
runs may share the network of one host). They are chosen together, so they differ; if
another process takes one before etcd binds it, etcd exits and the start is retried on new ports
(up to 5 times). A healthy answer counts only from the etcd that lists our peer URL, never from
someone else's on that port. Each run also has its own `NIXL_ETCD_NAMESPACE`.

A short run that suits a regular check: 30 s, 8 nodes on 256 MiB disks, `--dead-owner-prob 0.1`
(about a minute in all). A failure prints the seed; reproduce it with `CHAOS_SEED`. With
`CHAOS_PROVIDER=tcpstore` the TCPStore server runs in `NIXL_SSD_POOLING_TCPSTORE_PYTHON`, an
interpreter with PyTorch; the script fails early when it cannot import `torch.distributed`, and it
does not need `etcd` for this provider. `tools/chaos_local.sh` takes `CHAOS_PROVIDER` too.

### Longer or larger runs

Set `CHAOS_DURATION`, `CHAOS_PROCS` (for example 300 s and 16 nodes), `CHAOS_SEED` and
`CHAOS_ARGS` when running `tools/chaos_wheels.sh`.
