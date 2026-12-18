# Remote transfer

Peer loads let an owner write values into a requester's memory; peer
[stores](remote_store.md) let an owner read values from it. That needs a
data path between Agents (`RemoteTransfer`) and, on the owner, the
requester's transfer metadata, which Agents announce through ETCD or the
application.

## UCX transfer

The Agent registers the staging pool and every caller region with
`RemoteTransfer`. It owns UCX-only NIXL agents, separate from local G3's
POSIX agents, so diskless Agents can load remotely. The canonical context is
named `<Agent name>@<incarnation>`. Grouping, balancing across all groups,
background progress and constructor NUMA affinity are enabled by default through
`AgentConfig::ucx` and Python `ucx`. Empty group configuration uses one context
per eligible RDMA NIC (see below); otherwise the transport uses one context.
Every context has a background UCX progress thread by default, including the single-context fallback. Notifications
also progress all contexts on each busy event-loop turn and through an idle
polling timer. UCX must be built thread safe. Completion of its own writes is checked
once right after posting and then polled from the executor every
`net_poll_interval_us` (default 0; 0 re-polls on every event-loop turn while a
transfer is in flight, which the spinning Agent thread does anyway, so a timer
interval would only add latency). An owner imports a requester's metadata
only when it is newer than the imported one, after all writes using the old
metadata finished.

Local disk payload workers are selected by `AgentConfig::execute_threads` or
Python `execute_threads` (0–64, default 0). A positive count creates that many
private POSIX agents/kernel queues, with requests and polling serialized per
worker; index/metadata stays on the public Agent's executor. Registered memory is
mirrored into those payload contexts. Caller registration tokens and ownership
are unchanged, and close drains work before retiring registrations and joining
workers. Zero keeps payload execution on the Agent executor; without disks no
payload workers are created. This behavior is shared by Rust and Python.

With buffered I/O (no `direct_io`) the kernel copies a write synchronously in the thread that
submits it. With `execute_threads` 0 that is the Agent thread, so a multi-GiB value blocks its event
loop for seconds (observed from about 1.5 GiB): peers see no answers and a remote store of such a
value is lost. Use `direct_io` or `execute_threads` > 0 on Agents that serve values of that size.

## NUMA-local staging and UCX configuration

The disk-local staging policy is `AgentConfig::staging_device_numa_nodes` or
Python `staging_device_numa_nodes`, a map from local disk device IDs to physical
NUMA nodes. It defaults to an empty map, which retains the process memory policy
and ordinary linear slot layout. The map is copied when each Agent is constructed;
Agents in the same process can use independent policies. Disk `numa_node` hints
continue to control store placement separately.

A nonempty map must cover every configured local disk exactly, with no extra
IDs and nonnegative node values. Each staging slot is divided equally among the
sorted distinct nodes; every slab must be a positive multiple of 2 MiB. For
example, four distinct nodes and 192 MiB slots produce four 48 MiB slabs. The pool
binds slabs before first touch and registration, and located objects use their
disk's slab. Values below 2 MiB reserve an aligned power-of-two footprint of at
least 4 KiB. A 512,000-byte value reserves 512 KiB and stays within a single hugepage.
Larger values retain 2 MiB rounding: a 5 MiB object occupies a 6 MiB footprint.
Direct-I/O disk reads round up to 4096 bytes; RDMA transfers and useful payload
lengths retain the exact logical value length.
A batch of 128 512,000-byte values uses 64 MiB before any size-class alignment
padding, instead of reserving 256 MiB. Slab overflow returns
`NO_SPACE` before payload I/O; the requester can split and retry through the
existing path. Invalid maps or geometry throw `Error::InvalidArgument` (`ValueError`
in Python); failed memory binding fails with `Error::Runtime` (`RuntimeError` in Python)
and releases the pool mapping.

This policy requires permitted memory binding and matching disk topology. It
does not discover physical disk locality automatically.

UCX policy is independent of the staging map and the number of disk execution
workers. The Rust and Python APIs copy each Agent's policy at construction, so
Agents in one process can have different settings. The Python and benchmark JSON
fields and the `UcxConfig` members use these names:

| UCX field | Default | Behavior |
| --- | --- | --- |
| `grouped` | `true` | Use one context per NIC when per-NIC selection or explicit groups provide them; `false` selects one context. |
| `progress_threads` | `true` | Enable one background progress thread per context, including a single-context fallback. `false` retains executor-driven progress. |
| `pin_progress` | `true` | Temporarily narrow each explicit group's constructor affinity to the group's NUMA CPUs, then restore the caller's mask. Background threads inherit that mask. Applies only to explicit-group construction. |
| `groups` | `[]` | Per-NIC scheduling: an explicit `UCX_NET_DEVICES` RDMA list or automatic discovery. An explicit group list (1-64 entries) overrides both. |

With grouping enabled and no explicit groups, UCX selects one context per NIC:
an explicit `UCX_NET_DEVICES` list of 1-64 unique RDMA `device:1` selectors
names them, otherwise automatic discovery selects every active accessible RDMA
port-1 device (also up to 64, respecting standard `UCX_TLS` and
`UCX_NET_DEVICES` restrictions; TCP-only transports use one context). Transfers
dispatch by the lowest cumulative useful payload-byte counter, with
first-context ties and accounting before posting. This path performs no
source-NUMA lookup or constructor affinity; `progress_threads` still controls
background progress. One NIC keeps single-context metadata. Duplicate NICs or
more than 64 reject construction with `Error::InvalidArgument` (`ValueError` in
Python). Other UCX selectors retain ordinary selection/discovery. Explicit
`ucx.groups` takes precedence; `grouped=false` disables both policies.
Composite peers require matching context counts; a single-context peer uses
child zero. The transport never mutates the environment.

Explicit groups must contain 1-64 entries, each with a nonnegative
`numa_node` and at least one `devices` entry (groups may differ in size); all
physical device names across groups must be unique. Names accept an optional `:1` suffix. The process CPU
mask must include usable CPUs on every selected node when pinning is enabled.
Invalid structure, types or geometry fail Agent construction with
`Error::InvalidArgument` (`ValueError` in Python); failed affinity setup fails with
`Error::Runtime` (`RuntimeError` in Python). Explicit maps are validated even when
`grouped=false`.
Pinning neither pins disk payload workers nor sets buffer memory policy.

Automatic discovery selects every eligible RDMA port and cannot identify the
intended peer fabric when a host has multiple RDMA fabrics. Use an explicit
`UCX_NET_DEVICES` list or explicit groups in that case.

Control notifications use child zero, which keeps the public Agent's canonical
NIXL name. Composite peer metadata is decoded before sending notifications.
Polling progresses every child context even when background progress threads
are disabled; stopping control polling disables that work. Peer removal clears
imported state in every context. Explicit groups select a context by source
memory's NUMA node; when several share that node, selection uses the fewest
useful bytes posted. Per-NIC contexts select by the fewest useful bytes posted
across every NIC.

Owner pipeline scheduling uses `AgentConfig::pipeline_group_bytes` and Python
or benchmark `pipeline_group_bytes`, copied per Agent. The default is 67108864
(64 MiB); valid values are 4096-byte multiples from 4096 through 67108864.
Invalid values reject construction with `Error::InvalidArgument` (`ValueError` in
Python).
Owner reads and writes group whole objects until their cumulative padded length
reaches the threshold; a final object may exceed that threshold. NUMA groups
still stay within a single staging slab. This changes scheduling and native
request count while retaining batch size, outstanding objects, exact payload
lengths, error reporting and slot lifetime. Larger groups trade later first-byte
delivery for fewer native posts and completion checks.

## Reads

`RemoteTransfer::read(requester, metadata, reads)` is the counterpart of `write`
and serves peer stores: an owner reads ranges of the requester's registered memory
(`RemoteRead{source, destination, length}`: `source` in the requester, `destination`
in the owner's registered staging) into local memory. It uses the same metadata
import and re-import rules, the same completion polling and the same guarantees as
`write` (`NIXL_READ` instead of `NIXL_WRITE`): it returns true once every byte
arrived, false on a backend mismatch, a metadata import failure or a failed read, and
no read is in flight on return. Caller regions are registered with UCX once, so the
same registration serves loads (written into) and stores (read from).

`RemoteTransfer` keeps the data path replaceable: metadata names its
`backend`, and a transfer refuses another backend's metadata.

The tests leave `UCX_TLS` unset, so UCX chooses the host's transports (shared memory,
TCP or RDMA). Forcing `UCX_TLS=tcp` can fail on hosts where TCP has no route to the
host's own address, as in a container restricted to a loopback route. If you set
`UCX_TLS` yourself on a GPU host, NIXL also requires a CUDA transport in the list
(`UCX_TLS=tcp,cuda_copy`), which a UCX built without CUDA ignores.

## Transfer metadata

An owner needs the requester's `{backend, metadata}`. In the default UCX path,
`metadata` is NIXL `get_local_md`. With configured context groups it is an opaque
versioned envelope containing every context's metadata; its backend remains
`UCX`. The native transport owns encoding, validation, context selection and
per-context registration/import retirement. Applications must preserve the bytes
unchanged and use the same version on their peers. Rust carries a `Vec<u8>`, Python carries `bytes`, and ETCD base64 is only the transport representation.
This peer metadata is separate from the Docker image or benchmark deployment ID.
It changes only with registrations, and an Agent registers
its memory exactly once: `register_memory(regions)` after construction (the list
may be empty), before any load. Regions stay registered until `close()`. Right
after that call the Agent exports its metadata once, covering staging and all
regions, and publishes it:

- **ETCD:** in its `<PF>/ssd_pooling/client-status/<NAME>` record as
  `"transfer": {"backend", "metadata": base64}`. Discovery passes peers'
  metadata to the peer pool.
- **Without ETCD:** in Rust `info().endpoint()` carries it; in Python the endpoint is
  `{"transfer": info()["transfer"]}`. The application passes that endpoint to the owners'
  `add_peer`/`update_peer`.

HELLO carries no transfer metadata; metadata travels through discovery or
`add_peer`/`update_peer`.

One Agent = one metadata, exported at `register_memory`. Agents that never call it
publish no metadata (`info()["transfer"]` is absent) and are not reachable: they
neither send nor answer peer messages, and their remote operations fail at once.
Agents that only serve (never load) call `register_memory` with an empty list.

Owners keep the metadata in their peer directory (`PeerPool`, an
`TransferDirectory`; `get_peers()` shows it) and take the latest announcement
as the truth. A restarted requester announces other metadata; the transfer
re-imports whenever the announced metadata differs from the imported one,
after the writes using the old one finished. Metadata that is missing or
outdated (an announcement still on its way) makes the writes fail rather than
being waited for.

## Stage timings

The load path's stage timings (owner staging-slot wait, local read and UCX write,
disk worker queue and payload, shared-owner-window wait, UCX metadata prepare and
payload) are the `nixl.ssd_pooling.stage.duration` metric; see [telemetry.md](telemetry.md).

## Build

`tools/build_nixl.sh [PREFIX]` builds the NIXL of this checkout with the POSIX and UCX plugins
against an installed UCX (`UCX_PATH`, default `/opt/nixl-install`; a UCX 1.20 built with `contrib/configure-release-mt` works) and installs the libraries
and headers into `PREFIX` (default `nixl-install/` at the repository root). Run tests
with `LD_LIBRARY_PATH` covering both `lib` and `lib/<multiarch>` (e.g. `lib/x86_64-linux-gnu`, `lib/aarch64-linux-gnu`) of that
prefix and of UCX. `cargo test -p ssd_pooling --test peer_transfer` writes and reads between UCX transfers in one
process.
