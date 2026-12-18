# TCPStore metadata provider

NIXL SSD Pooling (the `nixl_ssd_pooling` codebase) can use an external PyTorch TCPStore for
job-scoped discovery and key locations **without PyTorch in Rust or Python
Agents**. It runs on the Agent thread and uses the same lookup, publication and
peer interfaces as the etcd provider. Object bytes travel through G3 and NIXL UCX, never
through TCPStore.

TCPStore is a job-scoped alternative to the etcd metadata service. Manual `location_hints`
and the key-lookup callback are independent of it.

## Architecture

Three paths stay distinct:

```text
Metadata:    Agent -> native TCPStore client -> TCP -> external TCPStore
Peer RPC:    PeerRpcClient -> Control / wire -> NIXL notifications / UCX
Object data: requester <-> NIXL / UCX transfers <-> owner G3 <-> SSD
```

A peer endpoint is transfer metadata, not a host/listening port. `register_memory`,
including an empty list for a pure owner, exports the Agent's metadata and enables its
peer channel. TCPStore distributes that metadata through the peer directory; it carries
neither peer RPC nor object bytes. A member is advertised online once its disks are
registered and its transfer metadata is exported. The server's TCP host/port
configuration is separate from NIXL peer endpoints.

Provider ownership, startup, lookup selection and shutdown live in
`crates/ssd_pooling/src/agent` (`core.rs`); the TCPStore implementation is the crate module
`tcpstore` (see its [README](../crates/ssd_pooling/src/tcpstore/README.md)).

## Scope

TCPStore covers the **application functions** needed here: discovering Agents,
exchanging transfer metadata, publishing/removing key locations, and detecting replaced
or expired owners. It does **not** provide etcd's replicated, durable, multi-key
transactional service. Use etcd for deployments needing those properties.

| Aspect | etcd provider | TCPStore provider |
|---|---|---|
| Standalone Rust and Python Agents | Native HTTP client | Native TCP client; no torch import/link |
| Membership | Prefix snapshot and watch | CAS-maintained member-name registry and polling |
| Liveness | Application heartbeat and expiry | Application heartbeat and expiry; not a server lease |
| Disk identity | Persistent disk ID per disk UUID | The persistent disk UUID itself |
| Key locations | Disk IDs per key | Disk UUIDs per key |
| Concurrent replicas | Revision-conditional updates | Atomic compare-and-set of each key record |
| Replacement fencing | Transaction checks the disk record | Heartbeat checks the member slot; publication relies on the lifetime assumption |
| Restart on the same disks | Recorded locations stay valid | Recorded locations stay valid |
| Metadata service loss | Configured endpoint failover | No failover; stop/restart job in a fresh namespace |
| Metadata persistence | etcd-backed | In-memory server lifetime only |
| Notifications | Watches | No watches; fresh lookup reads and polling |

Both providers behave the same for the application: after an Agent restarts on its
existing disks, the keys it published before are still found and loadable without being
published again. `replay_existing_keys` only controls whether recovered keys are
re-announced (to the provider again and to the callback), see [key changes](key_changes.md).

### Configuration surface

- Native: `AgentConfig::peer_discovery_method` (`Option<PeerDiscoveryMethod>`) and
  `AgentConfig::key_lookup_method` (`Option<KeyLookupMethod>`; variants `Etcd`, `TcpStore`
  and `Callback`). The default is `None` for both.
- Python: `peer_discovery_method` and `key_lookup_method` are dictionaries with `"type": "etcd"`
  or `"type": "tcpstore"` (`EtcdEndpoint`, `TcpStoreEndpoint`); `key_lookup_method` may also be a
  lookup callable.
- TCPStore is selected as both `peer_discovery_method` and `key_lookup_method` of the same server
  and namespace; TCPStore discovery without its key lookup is rejected (etcd only, see
  [discovery_key_lookup.md](discovery_key_lookup.md)).
- The callback lookup (`MetadataLookup`, or a callable `key_lookup_method`) cannot be combined with
  TCPStore discovery. The key-change callback can coexist with either built-in service.
- Private implementation: `Transport` (the wire client) and `TcpStoreClient`
  (discovery, catalog, lookup, observer).

## How an operation travels through NIXL SSD Pooling

```text
Rust application               Python application
       |                           | PyO3
       +-------- SsdPoolingAgent ---+
                      |
               single agent thread
                 /            \
       TaskFactory              TcpStoreClient
      /     |      \           /             \
   G3    peer RPC  NIXL UCX   key lookup   key-change observer
   |        |         |          \          /
 local SSD  +-- remote Agent      Transport
                                      |
                           external TCPStore server
                           (only this process needs torch)
```

1. **Startup:** recover local G3 disks; CAS-claim the owner's member slot with a new
   generation and incarnation UUID, initially offline; add its name to the registry;
   register every local disk (see below). Registration is retried every second until it
   succeeds, the provider is closed or it is fenced; a TCPStore that is down or flaky at
   start only delays it. While the slot is claimed but registration still fails, each retry
   first refreshes the member heartbeat and checks for a replacement. `close` during the
   retries aborts them. The owner goes online once
   `register_memory` has exported transfer metadata. With `replay_existing_keys`,
   recovered keys are additionally announced again and batch admission opens when that is
   done.
2. **Discovery:** every second after the preceding cycle completes, refresh the local
   heartbeat, read the member registry and each remote member record, and call the
   existing `PeerDirectory` add/update/remove methods. Memory registration adds opaque
   transfer metadata to the member record and wakes the refresh loop. NIXL peer
   notifications and payload transfers remain managed by existing components.
3. **Store:** the placement policy selects an owner; its G3 makes the value readable.
   `KeyChangeObserver::on_key_changes` adds that disk's UUID to the key record using CAS,
   preserving all other disks. Publication success is required before reporting store
   success. Repeated stores retry publication without rewriting an already-readable
   value.
4. **Exists:** check local G3 first when selected by hints; otherwise resolve locations
   from TCPStore and validate that each disk's owner is online. `batch_exists` trusts
   provider results; it does **not** ask the owner to verify bytes. It is an optimistic
   prediction, not a durability guarantee.
5. **Load:** use local G3 if possible; an unhinted remote load resolves owners through the
   provider, then uses peer RPC, owner G3 reads, and UCX. The owner verifies local
   readability. Explicit remote load hints bypass the provider; see
   [the hint matrix](remote_keys.md#hints-and-the-metadata-provider).
6. **Eviction:** `REMOVED` events remove only the specified local disk's UUID. Another
   disk or replica remains visible. An emptied key record stays as an empty list.
7. **Close:** cancel provider timers/in-flight sockets and attempt an
   incarnation-conditional offline update of the member and disk records. A delayed close
   cannot retire a newer incarnation. On crash, readers expire the last heartbeat instead.

A failed publication returns `ERROR` even when the local data write succeeded; it is not
a rollback, and storing again retries the publication. Application callbacks run
independently on their existing worker.

## Metadata layout

Every key starts with `nixl_ssd_pooling/tcpstore/v1/<base64(job_run_namespace)>/`. TCPStore's
wire-level `/` prefix is added by the transport. Base64 encodes names and arbitrary key
bytes; object namespaces are separate from the required job-run namespace.

| Suffix | Value |
|---|---|
| `members` | JSON object `{owner_name: true, ...}` |
| `member/<base64(owner)>` | `{instance, epoch, timestamp, online, transfer?}` |
| `disk/<base64(disk_uuid)>` | `{owner, instance, disk_uuid, generation, status, numa_node?}` |
| `key/<base64(object_namespace)>:<base64(key_bytes)>` | JSON array of disk UUIDs holding the key |

- `epoch` is a uint64 incremented by CAS whenever a new process claims the same owner
  name. `instance` is the Agent startup UUID also used by peer connections. `timestamp`
  is Unix seconds. `transfer` holds the transfer backend name and base64-encoded opaque
  metadata.
- A disk is identified by its persistent G3 UUID. Its `disk/` record names the owner
  incarnation currently serving it; `status` is `online` or `offline`. Registering a disk
  at startup (every Agent start) rewrites its record for the new incarnation, so a
  restarted owner takes its disks over and the key records that list the UUID stay valid.
  No identifier needs to be allocated. `generation` is `"1"` until the G3 format has one.
- The member-name registry is append-only for a job. Discovery skips self and ignores
  offline/expired records. Names remain registered after close so concurrent restart and
  retirement cannot remove each other's discovery entries.

### Lookup

A lookup reads each requested key record, then the `disk/` record of every distinct UUID
and resolves it to an owner. These reads are pipelined in three round trips (key
records, disk records, owner member records). A disk resolves when its status is
`online`, and its owner is this Agent's current incarnation or an online, unexpired
member whose `instance` matches the disk record. A disk whose owner is retired, offline,
expired, unknown or a different incarnation is skipped, as in the etcd provider: a key keeps
its live owners and is absent from the result (`NOT_FOUND`) if it has none. `keyloc` is a
hint, not a guarantee. A member record of an owner that cannot be used (malformed, or
rejected by the peer directory) also makes that owner unavailable for the lookup, like an
unknown owner (the discovery logs it). Corrupt catalog data (a malformed key or disk record,
a disk record missing fields, a listed disk without a record) and an unreachable store are
errors, not misses. An empty list or a missing key is a confirmed miss.

## CAS and fencing

All reads use `compare_set(key, "", "")`: unlike `get`, it does not wait for a missing
key. Every update reads the current value and retries CAS with the returned competing
value, at most 32 attempts. A read of an absent key creates an empty value; this is
deliberately not presented as read-only storage behavior.

Publishing does no fencing reads. A batch pipelines its reads and then its
compare-and-sets (one round trip each per chunk of at most 128 distinct keys; keys that
lose a race are retried individually), so it costs at most 2 requests per key and 2
round trips per chunk. A lookup of N keys over D distinct disks and O distinct remote
owners costs N + D + O reads in 3 round trips. Only the heartbeat checks the member slot
(generation and instance): when it finds the slot replaced or lost it fences this
provider, which stops publishing, and every later operation fails.

### Lifetime assumption

A second incarnation of an Agent with access to the same disks may start only after the
first one is dead, i.e. no longer publishes metadata. Operators and embedders must ensure
this (stop or kill the old process, confirm it is gone, then start the new one). The
provider takes **no exclusive lock** on the disks and cannot: NIXL offers no such lock.
Publication therefore does not check that the member slot or the disk records are still
ours, and lookups do not re-check the member slot.

Consider old process A and replacement B for the same owner name and disks, with A dead
before B starts:

1. B claims the member slot (generation +1) offline, then registers the disks, replacing
   A's disk records.
2. Lookups before B is online fail (the disk's owner is not online); afterwards the keys
   A published resolve to B, which serves the same disk.

If the assumption is violated and A keeps publishing, its changes edit the same
per-key disk-UUID lists as B's: stale entries remain for keys that A no longer (or not
yet) has, giving false hints (a hit that fails at the owner) or misses. Readers still
validate the disk record and the owner's liveness in `resolve_disk`, and A's heartbeat
fences A once it sees B's member slot, but nothing prevents publications in between.

### Caller precondition

The caller of `KeyChangeObserver::on_key_changes` must not publish changes for a disk that
failed or was cleaned up. The provider does not check that a change's disk is registered
(it is a precondition) and does not check that the disk is still healthy. A change for an
unregistered device fails with `Error::InvalidArgument` (Python `ValueError`); the whole
batch is validated before the first write, so nothing is published.

This is **not** an etcd transaction across keys: a batch can partially publish. A positive
exists result can become stale immediately. Actual loads must still succeed at the owner.
Use exclusive physical disk ownership: metadata is not a storage lock and does not make
two processes writing the same G3 file safe.

## Failure behavior and operating limits

| Condition | Behavior |
|---|---|
| Missing key / empty disk list | Confirmed metadata miss (`NOT_FOUND`); the key is absent from the `find_remote` result |
| Expired, offline, absent or replaced disk owner | That disk is skipped; the key keeps its other live owners and is a miss (`NOT_FOUND`) if none is left |
| Corrupt catalog record (malformed key or disk record, listed disk without record) | `find_remote` error |
| Unreachable/unresponsive TCPStore | Bounded socket error; no invented empty owner list |
| Unknown publication outcome | `ERROR`; already-written data remains; retry is idempotent |
| Failed registration (server down, timeouts, conflicts) | Retried every second (logged once per distinct error); publication and lookup wait up to ten seconds for it, then fail with a runtime error and succeed on a later call once registered |
| Heartbeat fails (not fencing) | Logged; discovery and expiry still run that cycle, the next cycle retries |
| Malformed or rejected member record of one peer | That peer is dropped from the local table and the directory, logged once per distinct error; discovery of the other peers continues and the peer returns as soon as a valid record appears (a peer rejected by the directory is retried on every poll; etcd instead keeps the discovered entry untouched and retries on the next change of the record). Lookups skip that owner |
| Owner slot replaced or lost (seen by the heartbeat or a registration retry), including losing a startup race to another incarnation of the same name | Fence this provider (intended: the newer incarnation wins); recreate Agent rather than reclaiming automatically |
| Graceful close publication fails, or `close()` runs after a claim whose reply was lost and before it was confirmed | Other Agents eventually expire its heartbeat (the unconfirmed record stays offline until then) |
| TCPStore restart/data loss | Stop old Agents, use a fresh job namespace and republish with `replay_existing_keys` |

The server is a single point of failure. After server loss a fresh namespace is
mandatory: the member generations vanished, so reusing the old namespace while old
requests remain in flight can poison new metadata. G3 recovery follows its existing
CLEAN/DIRTY rules; metadata replay cannot recover data discarded by DIRTY-media
initialization.

Validated connections are pooled (at most 8 idle, `TCP_NODELAY`; concurrent exchanges
each use their own connection) instead of one connection per RPC. Batches of requests
are pipelined on one connection in chunks of at most 512 requests and about 4 MiB of
request payload; replies are read in order. The three-second deadline is re-armed on
every progress (connect, each written slice, each reply part), so it bounds a stall, not
the duration of a large batch. Values/replies are capped at 16 MiB. If a parked
connection fails (for example the server closed it while idle) the whole idle pool is
dropped; when no reply byte had arrived the request (or the whole pipelined chunk, which
may then have been partly applied) is resent once on a fresh connection. A
compare-and-set whose reply was lost therefore reads back as already applied, which
callers treat as success (their desired values are unique to the writer or idempotent).
Timeouts and cancellation are never resent. Callers wait at most ten
seconds for registration. A registration retry re-reads the member slot first: our
incarnation and epoch mean the lost attempt was applied; another incarnation at an epoch
not below ours means it claimed the slot after us and fences this provider; otherwise the
epoch is derived again from the slot.

Heartbeats expire after five seconds. Hosts need synchronized clocks; clock skew, large
clusters, slow CAS traffic or server overload can cause false expiry. There is no
independent lease clock. Discovery costs one registry read and one pipelined read of the
remote owners' member records per cycle, so this polling design targets bounded jobs, not
a large shared metadata service. A lookup issues one read per identity, one per distinct
referenced disk and one per distinct remote owner, plus ownership validation, in about
three round trips. There is no key-location cache.

Empty reads, emptied key records and historical member names accumulate until the server
exits. A fresh namespace isolates a job but does **not** reclaim old namespaces' memory.
Operate a job-scoped server and monitor memory; there is no GC, sharding, watch or
performance SLO.

TCPStore connections have **no authentication or TLS**. The namespace is isolation by
convention, not an access-control boundary. Keys, endpoints and UCX transfer metadata are
visible/modifiable by clients reaching the server. Restrict it to a trusted job network,
and do not expose it publicly. Python configuration rejects unknown TCPStore fields,
including silently ignored credentials.

## Configure and run

Start the external server in an environment with PyTorch; hold it for the job's
lifetime. Use a numeric reachable IP in Agents (IPv4 or IPv6), not `localhost`. Port zero
is allowed for the server to allocate a port, but Agents need its actual nonzero port. No
process group, CUDA or training framework is needed by the Agents.

The server is a PyTorch `TCPStore` created with `is_master=True` and `wait_for_workers=False`
(the Python server and agent examples are in the user guide:
[Metadata Providers](../../../fern/docs/pages/user-guide/nixl-ssd-pooling/metadata-providers.md)).

```rust
use ssd_pooling::agent::SsdPoolingAgent;
use ssd_pooling::types::{AgentConfig, KeyLookupMethod, PeerDiscoveryMethod};

let agent = SsdPoolingAgent::new(AgentConfig {
    name: "worker-a".into(),
    peer_discovery_method: Some(PeerDiscoveryMethod::TcpStore {
        host: "127.0.0.1".into(),
        port: 29501,
        namespace: "job-unique-run-id".into(),
    }),
    key_lookup_method: Some(KeyLookupMethod::TcpStore {
        host: "127.0.0.1".into(),
        port: 29501,
        namespace: "job-unique-run-id".into(),
    }),
    ..Default::default()
})?;
agent.register_memory(&[])?;
```

For etcd, use `PeerDiscoveryMethod::Etcd { hosts }` and `KeyLookupMethod::Etcd { hosts }` with the
same `hosts: vec!["http://127.0.0.1:2379".into()]`; `None` selects no built-in service.

Every participant in one job must share the same namespace; every active Agent must have
a distinct name. Reusing a name deliberately replaces the old process. The example
configures disks or caller buffers. To store/load data, configure `disks` as needed and
replace the empty registration with the caller's buffers; registration is a one-time
operation. Multi-host peer traffic uses the NIXL/UCX transport, not a `listen_host` or
peer TCP port.

## Wire compatibility

The adapter uses just two wire commands: `VALIDATE` (0, magic `0x3C85F7CE`) and
`COMPARE_SET` (2). The latter carries uint64-length-prefixed key/expected/desired byte
strings and returns a length-prefixed value. Both ends must be little-endian. There is no
libtorch linkage and no reimplementation of the server.

This is PyTorch's **private wire protocol**, not a promised stable interoperability API.
The API reference describes [TCPStore and compare_set](https://docs.pytorch.org/docs/main/distributed.html#torch.distributed.TCPStore);
the framing comes from the upstream [client source](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/TCPStore.cpp)
and [backend protocol definitions](https://github.com/pytorch/pytorch/blob/main/torch/csrc/distributed/c10d/store/TCPStoreBackend.hpp).
Pin and retest the server version before upgrading. A protocol change requires updating
this small adapter, not installing PyTorch in each Agent.

## Tests

```sh
cargo test -p ssd_pooling --test tcpstore -- --test-threads=1          # in-process fake server
NIXL_SSD_POOLING_TCPSTORE_PYTHON=/path/to/server-python \
  python tests/with_tcpstore.py tools/run_py_tests.sh test_tcpstore.TcpStoreTest
NIXL_SSD_POOLING_TCPSTORE_PYTHON=/path/to/server-python \
  python tests/with_tcpstore.py tools/run_py_each.sh test_metadata_restart.TcpStoreRestartTest
tools/run_py_each.sh test_metadata_restart.EtcdRestartTest   # needs etcd
# multi-process chaos (random kills and restarts of Agents, server never restarted):
NIXL_SSD_POOLING_TCPSTORE_PYTHON=/path/to/server-python CHAOS_PROVIDER=tcpstore tools/chaos_local.sh
```

The harness (`tests/with_tcpstore.py`) starts separate real servers for both the libuv
and legacy backends, with ephemeral ports and unique test namespaces, then stops only
those servers. If the server Python has no PyTorch, the tests fail rather than skip or
use a mock. Python client tests assert that `torch` was not imported.

The multi-process chaos test (`tests/chaos_test.py --provider tcpstore`, see
[chaos_test.md](chaos_test.md)) runs for 30 s with 8 Agents by default: a real TCPStore in its
own process on a self-picked port with a unique namespace, Agents killed (`SIGKILL`/`SIGTERM`)
and restarted at random, including dead-owner lookups, every load verified byte for byte. It
covers heartbeat expiry and slot re-claim by restarted Agents under load. The server is not
restarted.

Behavior that both providers must share is written once and run against each:

- `crates/ssd_pooling/tests/etcd.rs` and `tests/tcpstore.rs`: transfer-metadata publication, remote
  load of a stored key, unknown keys, key-change callback together with the provider,
  eviction, and replay of recovered keys.
- `test_metadata_restart` (`RestartCases`, subclassed by `TcpStoreRestartTest` and
  `EtcdRestartTest`): a reader loads a key from an owner that restarted on the same disk
  with and without `replay_existing_keys`.

TCPStore-specific tests cover the wire protocol, CAS publication and removal, heartbeat
fencing of replaced owners, registration retries (lost claim reply, fencing during retries), lookups that skip dead owners, transfer-metadata gating and expiry, malformed records, Python
configuration and Rust peer/Python interoperability (`crates/ssd_pooling/tests/tcpstore.rs`,
`tests/test_tcpstore.py`). The etcd tests keep their server prerequisite (`etcd` or
`NIXL_SSD_POOLING_ETCD_BINARY`).
