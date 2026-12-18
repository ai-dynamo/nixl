# `types`

Plain value types shared by every part of the crate and by its callers:
the agent configuration (`AgentConfig` and its sub-configs), descriptors of
the memory and objects a batch operates on, and the status/result types a
batch produces. The module holds data and validation only; it starts no
threads and performs no I/O.

## Configuring an agent

`AgentConfig` has a `Default` impl; set a `name` (required, 1..=512 bytes) and
override what you need. Each local disk is a `DiskConfig` wrapping a
`DeviceConfig`.

```rust
use std::time::Duration;
use ssd_pooling::types::*;

let cfg = AgentConfig {
    name: "worker-0".into(),
    disks: vec![DiskConfig {
        device: DeviceConfig {
            device_id: 1,
            path: "/mnt/nvme0/ssd_pooling.dat".into(),
            allow_creation: true,
            capacity_bytes: 1 << 40,
            direct_io: true,
            ..Default::default()
        },
        numa_node: Some(0),
    }],
    peer_discovery_method: Some(PeerDiscoveryMethod::TcpStore {
        host: "10.0.0.5".into(),
        port: 29500,
        namespace: "job-42".into(),
    }),
    key_lookup_method: Some(KeyLookupMethod::TcpStore {
        host: "10.0.0.5".into(),
        port: 29500,
        namespace: "job-42".into(),
    }),
    placement: PlacementPolicy::Rr,
    eviction: EvictionConfig { policy: EvictionPolicy::Lru, ..Default::default() },
    load_timeout: Some(Duration::from_secs(10)),
    ..Default::default()
};
cfg.validate()?; // also run by SsdPoolingAgent::new
```

`peer_discovery_method` (`PeerDiscoveryMethod::{Etcd, TcpStore}`) and `key_lookup_method`
(`KeyLookupMethod::{Etcd, TcpStore, Callback}`) configure peer discovery and key lookup
independently; `None` means application-managed peers / no key lookup (`docs/discovery_key_lookup.md`).
`Etcd { hosts }` and `TcpStore { host, port, namespace }` name the service;
`KeyLookupMethod::Callback(MetadataLookup)` is a caller-supplied lookup (it runs on the
agent thread and must return promptly).
A `KeyChangeCallback` in `AgentConfig::key_change_callback` receives
non-empty, ordered `Vec<KeyChangeEvent>` batches on a worker thread; events
carry a per-agent sequence number starting at 1.

`UcxConfig` holds the transport policy; `groups` must be empty or contain
1-64 `UcxGroupConfig`s, each with one or more RDMA devices that are distinct
across all groups.

## Describing a batch

Buffers are host DRAM (`device_id` 0). Register them once with
`SsdPoolingAgent::register_memory`, then describe each object of a batch:

```rust
let buf = BufferDescriptor { address: ptr as u64, length: 1 << 20, ..Default::default() };
agent.register_memory(&[buf])?;

let obj = ObjectDescriptor {
    key: b"layer0/block7".to_vec(),
    namespace: "kv".into(),
    buffer: Some(buf),
    location_hints: vec!["worker-1".into()], // owners to try first
};
let handle: TransferHandle = agent.batch_load(&[obj], "")?;
```

A batch has no fixed object-count limit; store/load require at least one object
(`batch_exists` also accepts none). The object's
identity is `(namespace, key)` (`ObjectDescriptor::identity`, type
`ObjectIdentity`).

## Reading results

```rust
while agent.poll(handle)? == TransferStatus::InProg { /* wait */ }
let res: BatchResult = agent.get_results(handle)?;
for ((ns, key), r) in &res.objects {
    match r.status {
        TerminalStatus::Success => { /* r.owner served or stores it */ }
        TerminalStatus::NotFound => {}
        TerminalStatus::Error | TerminalStatus::FragmentationFull | TerminalStatus::CapacityFull => {}
    }
}
agent.release(handle)?;
```

`BatchResult::objects` has one entry per submitted object, in submission order,
duplicates included. `TransferStatus` (`InProg`, `Success`, `NotFound`,
`Error`) is the status while a batch runs; `TerminalStatus` is the final
status of an object or batch. `TransferStatus::as_str` and
`TerminalStatus::as_str` give the status strings `"IN_PROG"`, `"SUCCESS"`,
`"NOT_FOUND"`, `"ERROR"`, and for store objects `"FRAGMENTATION_FULL"` and
`"CAPACITY_FULL"`. The last two are per-object outcomes; the containing batch and
poll status are `ERROR`, and failure owners are absent.

## Peers and identity

`SsdPoolingAgent::info()` returns a `LocalAgentInfo` (`name`, `incarnation`,
`transfer`); `endpoint()` yields the `PeerEndpoint` other agents pass to
`add_peer`. `get_peers()` returns `PeerInfo` per peer whose `state` is
`"connected"`, `"connecting"` or `"failed"`. `stats()` returns an
`AgentStats` snapshot of counters and gauges.

## Disk capacity (`types::capacity`)

`SsdPoolingAgent::disk_capacity` returns a `DiskCapacityEntry` per agent: `Disks(PeerDisks)` with
one `DiskCapacity` per disk (identity `disk_uuid` + `generation`, `status`, `unit_bytes`, and the
byte counters `capacity_bytes`, `used_bytes`, `reserved_bytes`, `free_bytes`,
`pending_reclaim_bytes`, `live_records`; `status` is `Ok` or `Failed`, a failed disk has zero counters), or `Unreachable { reason }`. See `agent/README.md`.

## Key queries (`types::key`)

`QueryStatus` (`Success`, `NotFound`, `Error`, `FragmentationFull`, `CapacityFull`) is the state of a key-presence
query and `PresenceResult { status, owner }` is the answer for one key (default:
`Error`, no owner).

`valid_identity` (crate-internal) is the identity rule: key 1..=256 ASCII bytes, namespace of
`[A-Za-z0-9,.:_-]*`.

## Rules to know

- Invalid configuration is reported as `Error` of kind invalid argument by
  `AgentConfig::validate`; the message names the offending field. Timeouts of
  `None` mean "wait forever"; zero or out-of-range durations are rejected.
- `staging_slot_bytes` must be a positive multiple of 4096, and
  `pipeline_group_bytes` a multiple of 4096 within 4096..=64 MiB.
- `clean_start` (default `false`) opens every disk empty with a new incarnation instead of
  recovering its keys (`docs/store.md`, "Clean start").
- `ephemeral_index` (default `false`, requires `clean_start`) keeps the disk index in memory
  only: deletes complete without a checkpoint and their space is reusable at once, no routine
  snapshot is written and `checkpoint` fails; a crash loses every local key, a CLEAN close
  persists them (`docs/store.md`, "Ephemeral index").
- `replay_existing_keys` requires a `key_change_callback` or an Etcd/TcpStore
  provider.
- Types are `Clone` (config holds `Arc` callbacks) and the callbacks must be
  `Send + Sync`; descriptors carry raw addresses, so the memory must stay
  registered and alive until the batch is released.
- `CloseMode` (`Clean` persists state, `Discard` drops it) is selected by the
  `"CLEAN"` / `"DISCARD"` string passed to `SsdPoolingAgent::close`.
