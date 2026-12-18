# Remote key subsystem

`RemoteKeyLookup::find_remote` maps namespace/key identities to candidate owners.
ETCD batches catalog reads and resolves each distinct disk once per lookup.
[TCPStore](tcpstore.md) reads each key and resolves each distinct disk UUID to its
owner. Both providers keep a disk's identity across restarts, so recovered keys stay valid.
All I/O and lookup callbacks run on the Agent thread. Callbacks must
return promptly without blocking or calling back into the Agent. The Python binding
releases the GIL before native waits; inline lookup acquires it without Agent locks.

`batch_exists(X)` predicts in a fast, optimistic way whether `batch_load(X)`
will succeed. If no location hint is given, or the local client name is one of
the hints, the local index is queried first. Remotes are considered if no hint
is given or a hint names another client:

- With ETCD or another metadata provider, NIXL SSD Pooling queries the metadata server
  through one provider call per batch and trusts its response; no peer verification is performed.
  Remote hints are checked against the response: hints `[A, B]` with a response
  `[C]` yield NOT_FOUND.
- Without a metadata provider, NIXL SSD Pooling asks the hinted peers over persistent
  peer connections (`EXISTS_BATCH`, opcode 7), one batch per peer, all peers concurrently. The
  key is found if one of them has it.

`batch_load` selects the local disks like `batch_exists`. Hinting only the
local client name is therefore a fast local-only check or load, for example
`batch_exists([{"key": b"keyA", "location_hints": ["myClientName"]}])`.
Values missing locally are loaded from their owners through staging DRAM and
UCX (see [remote loads](remote_load.md) and the Agent's `batch_load`
documentation).

## Hints and the metadata provider

Where `batch_exists` and `batch_load` look for an identity. "Local" is this
Agent's local index; remote steps run only when it does not hold the identity.

| Hints | Provider | `batch_exists` | `batch_load` |
|---|---|---|---|
| none | none | local only | local only |
| none | yes | local, then the provider's owner list decides: nonempty is `SUCCESS` naming this Agent if listed, else the first owner; no peer is asked | local, then the listed owners other than this Agent, in list order, until one delivers |
| only this Agent | either | local only | local only |
| other Agents | none | local if this Agent is hinted, then all other hinted Agents at once (`EXISTS_BATCH`, opcode 7) | local if this Agent is hinted, then the other hinted Agents one after another in hint order (`LOAD_BATCH`) |
| other Agents | yes | local if this Agent is hinted, then the provider decides: `SUCCESS` naming the first hinted Agent it lists, else `NOT_FOUND`; no peer is asked | as without provider: the provider is not consulted |

If the provider lookup fails, `batch_exists` yields `ERROR` for every identity
it checks remotely, hinted ones included; `batch_load` yields `ERROR` only for
unhinted identities and still asks the hinted Agents. Neither asks Agents
outside the hints or the provider's list.

The two differ where a provider is configured, so `batch_exists` need not
agree with `batch_load` exactly:

- With hints, `batch_exists` trusts the provider and `batch_load` the hints:
  the provider may miss a value the hinted peer holds, or list one it no longer
  holds.
- Without hints, `batch_exists` may name this Agent from the provider's list
  although the local index missed; `batch_load` skips this Agent there.
- On a lookup failure, see above.

Batch status precedence is ERROR, NOT_FOUND, SUCCESS.
See the Agent API for input, result and handle-lifetime contracts.

`max_inflight` bounds pending and retained terminal handles (default 32767,
range 1–65536). Cancellation completes with ERROR after outstanding work drains.
An owner serves at most 128 requests at once (more are answered `BUSY`); checks have a two-second deadline (peer
loads `load_timeout_ms`); retirement wakes pending requests, and incarnation/request IDs fence
late replies.

ETCD uses the `NIXL_ETCD_NAMESPACE` prefix and these catalog records:

- `<PF>/ssd_pooling/keyloc/<namespace>/<key>`: comma-separated uint32 disk IDs.
- `<PF>/ssd_pooling/diskid-lookup/<id>`: JSON with `owner`, `instance_id`,
  `disk_uuid`, `generation` (nonempty strings), `status` (`online`) and
  optional owner-local `numa_node`.
- Existing `client-status` discovery validates the active instance and heartbeat.

Disk IDs identify an immutable disk UUID/generation/owner incarnation.
A key without a live owner is `NOT_FOUND`: an unannounced key, or a key whose owners are
retired, stale (a killed owner's records stay in ETCD), unknown or dead. `keyloc` is a hint,
not a guarantee. `ERROR` is for questions that could not be answered: ETCD unreachable or
unhealthy, corrupt or malformed records. Fresh catalog reads avoid stale hints;
there is no watch-based caching.

## Publication by the owner

The owner writes the catalog (`EtcdClient`, see [ETCD client](etcdclient.md)):

- Once its `client-status` is registered, it gives every local disk a disk ID.
  `<PF>/ssd_pooling/diskuuid/<disk_uuid>` maps the
  persistent G3 UUID to its ID, so a restarted Agent reuses the ID and the locations of
  its recovered keys stay valid. A new UUID allocates the ID from `<PF>/ssd_pooling/diskid-next`
  in one transaction: counter compare-and-swap, UUID unclaimed, `diskuuid` and
  `diskid-lookup/<id>` written. `generation` is `"1"` until the G3 format has one.
- Announcements carry a `KeyChangeKind` (`STORED` or `REMOVED`, see [key changes](key_changes.md)). `REMOVED` (sent when [eviction](store.md#eviction) or a [delete](delete.md) removes a key) reads
  the `keyloc` set, drops the disk ID and writes it back conditionally on the revision; the key is deleted
  when no disk remains.
- Closing sets the `status` of its disk records to `offline`.
- After the local disk write, `batch_store` adds the disk ID to
  `keyloc/<namespace>/<key>` before the object turns `SUCCESS`: a compare-and-swap on
  the key's revision (absent: create; present: append the ID unless listed). Publication is
  not fenced on the `diskid-lookup` record; see the lifetime assumption in
  [ETCD client](etcdclient.md). A batch is written in order, up to 64 distinct keys per
  transaction (see there).
- Without registered disks within 10 s, or on any ETCD failure, the object is `ERROR` and a
  value this call wrote is taken off the disk again (announced `REMOVED` best effort, since the
  failed announcement may have reached ETCD or the callback), so no stored value is unknown to
  the metadata. A value that was readable before the call stays; storing again repeats the
  announcement without disk I/O.

Local checks, for this Agent and for peers asking it over P2P, use the local G3
index (`locate()`) of the Agent's configured `disks`; an Agent without disks
has an empty local index. Local loads read
those disks through `LoadTask`, and [stores](store.md) write them through
`StoreTask`. Stores announce their keys to ETCD (see above) and to the optional
[key-change callback](key_changes.md). The Python tests cover
ETCD and callbacks between two clients, including
misses and failures.
