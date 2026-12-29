<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# NIXL Prometheus Telemetry exporter plug-in

This plug-in exports NIXL telemetry in Prometheus format on an HTTP endpoint that
Prometheus scrapes. It exposes the telemetry of **all** processes of a multi-process
NIXL run (e.g. tensor/data parallelism) behind a **single** endpoint, without any
DOCA/DTS dependency. Select it with `NIXL_TELEMETRY_EXPORTER=prometheus`;
`prometheus_mp`, the name it shipped under in v1.5.0, selects the same plug-in.

It replaces the former single-process `prometheus` exporter, which bound one port
per process, so only one rank's metrics were scraped. For aggregation through an
external service, use the DOCA/CollectX exporter (IPC to DTS) instead. General NIXL
telemetry background: [docs/telemetry.md](../../../../docs/telemetry.md).

## Dependencies

The prometheus-cpp library, built from the bundled subproject with only its
scrape-endpoint (pull) support. Nothing else needs installing.

## How it works

- **Every process writes its own metric state** to a per-process memory-mapped
  file in a shared directory (`NIXL_TELEMETRY_MULTIPROC_DIR`, by default one per
  user and port under `/dev/shm`). Updates are lock-free; there is no serialization.
- **Locked owner election, one per address.** On startup -- and, for a process
  that is not serving, again as it exports -- each process races for an `flock` on
  `nixl-owner.<address:port>.lock` in the shared directory. The one that wins
  ("owner") binds the scrape port and runs the HTTP endpoint plus a collector that,
  on each scrape, reads every live process's file and republishes them as one
  exposition. The processes that lose run in **writer-only** mode and never bind.
  The agents of one process share its endpoint: the process's first agent for a
  directory, address and stale TTL runs the election, and later agents join that
  endpoint instead of electing, so a process serves or writes as a whole.
  Losing is therefore benign -- every process gets a valid telemetry sink; no rank
  is dropped and no scary error is logged. The lock, not the bind, is what elects:
  two ranks binding concurrently cannot tell which of them got there first, so
  gating the bind on an exclusive lock is what makes exactly one process serve. The
  address is part of the lock file's *name*, so the file never needs contents, and
  ranks contend only with the ranks they would actually collide with. The kernel
  releases the lock when the holder dies, so a crash needs no cleanup; the lock file
  itself stays in the directory and is reused by the next run.
  That guarantee lasts as long as the lock is usable. If the lock file cannot be
  opened, is not a regular file owned by the run's user, or sits on a filesystem
  without `flock`, every process considers itself elected and falls back to the
  port bind deciding -- one owner still, unless the ranks also disagree on the
  port, in which case each binds its own. Every such process warns first, so the
  fallback is never silent.
- **Two misconfigurations are reported.**
  - The **owner cannot bind** -- no rank asking for the same address can be
    serving, so the port belongs to something outside the run (a foreign service, a
    rank pointed at a different `NIXL_TELEMETRY_MULTIPROC_DIR`, or a rank that asked
    for the same port on a different address). Nothing aggregates the directory on
    that address, so it is a warning. Every rank reports it, because the election
    is conceded on a failed bind: once the port frees, the next rank to win the
    election takes the address over.
  - The **directory is served on more than one address**, because the ranks
    disagree on `NIXL_TELEMETRY_PROMETHEUS_PORT` (or
    `NIXL_TELEMETRY_PROMETHEUS_LOCAL`). Each such rank wins its own election and
    serves what it was configured with, which is what the operator asked for, but
    every one of them exports *every* rank -- so a Prometheus that scrapes more
    than one sees the same series on each target. An owner detects this by trying the
    other lock files in the directory: one it can lock is a leftover from an earlier
    run, one it cannot is a live second owner.

  Ranks split across *directories* are only detected from the abandoned side. The
  directory that did elect an owner cannot tell that ranks it never saw went
  elsewhere: it aggregates a subset and looks healthy.
- **Per-agent series.** Each agent (host, name and `local_rank`) is exported as its
  own series (cumulative counters, last-operation gauges and duration histograms),
  never summed across processes. A successor under the same name takes over the
  series, its counters restarting from zero (see "Design scope & limitations").
- **Liveness is a lock, not a pid.** Each process `flock`s its store *before* the
  file has a name, keeps it locked for as long as it lives, and only then links it
  into the directory. So, as long as that `flock` succeeded, a reader that
  manages to take the lock knows the writer is gone for good -- no other process
  ever locks a store exclusively -- and a store it cannot lock belongs to a live
  writer ("Stale handling" covers a failed `flock`). The kernel releases the lock
  however the process died, so nothing needs cleaning up, and none of this needs
  pids, `/proc`, or a PID namespace shared with the writers. Creating the store
  nameless (`O_TMPFILE`) is what closes the last window: a reader can never find a
  store that is initialized but not yet locked. A filesystem without `O_TMPFILE`
  (NFS) gets a `.staging` name renamed into place instead, and a process killed
  inside that window leaks one staging file, which no reader ever looks at.

  The store descriptor is `O_CLOEXEC`, so a child that `exec`s does not hold its
  parent's store. A child that only `fork`s does inherit the lock, and keeps the
  parent's store looking live until it too exits -- correct, in that such a child
  can still write to it.
- **Stale handling.** A departing process leaves its store file behind, whether it
  exits cleanly or is killed: its last values are usually not scraped yet, and
  unlinking on exit would drop everything produced since the previous scrape. The
  owner keeps publishing them, unless a store of the same name outranks them (see
  "Metric labels"), until *both* the writer has released the store and its last
  update has aged past the TTL; only then are the series dropped and the
  file reaped. Both are evaluated during a scrape, so a live process is never
  dropped for being idle, and a dead one keeps being published until the first
  scrape after its TTL expires. Keep the TTL at or above the Prometheus scrape
  interval, or a rank that exits between two scrapes is reaped before its final
  values are ever read.

  Being kept while idle lasts as long as the store's lock is usable, the same
  qualifier the election carries. A writer whose `flock` failed (it warns) looks
  abandoned to every reader that *can* lock the store, so going quiet for longer
  than the TTL gets its series dropped and its file reaped while it still runs --
  after which it writes to an unlinked inode and never reappears. Where no process
  can lock at all, the readers' probes fail too and nothing is reaped, so departed
  ranks stay published indefinitely instead.

  Reaping needs a live owner scraping after the TTL, so a run leaves the stores of
  the processes that exited last on disk -- one per agent after a normal teardown,
  when every rank exits at about the same time. It is harmless: the next run reaps
  them on the first scrape after they go stale, which is its first scrape unless it
  started within the TTL, and until then publishes them like any other departed
  store.
- **The owner's death is survived, not fatal.** Within a process, agents come and
  go without a gap: the endpoint stays up until the process's last agent is
  destroyed, whichever agent created it. Between processes, the kernel releases
  the lock when the owner dies, so a writer re-running the election wins it, binds
  the port and starts aggregating -- reaping the dead owner's own store included.
  Writers re-elect from their export path, a few times a second at most, which
  makes the endpoint unreachable for that gap plus up to one scrape interval
  rather than for the rest of the run. Two consequences worth knowing: a process
  that exports nothing never re-elects, so a run that goes fully idle at the wrong
  moment stays down until any rank produces telemetry again; and when the port is
  held from outside the run, the re-election backs off to every few seconds
  instead of hammering a bind that cannot succeed. Alert on the scrape target's
  `up` metric rather than on absent series -- a gap looks to Prometheus like the
  target going down, not like the ranks going idle.

## Configuration

```bash
export NIXL_TELEMETRY_ENABLE="y"
export NIXL_TELEMETRY_EXPORTER="prometheus" # or "prometheus_mp"; both load libtelemetry_exporter_prometheus_mp.so
```

That is enough: the processes of a run that use the same
`NIXL_TELEMETRY_PROMETHEUS_PORT` are exported behind that port.

`NIXL_TELEMETRY_MULTIPROC_DIR`, the directory those processes share, is optional.
Unset or empty, it defaults to `/dev/shm/nixl-telemetry-<euid>-<port>`, named after
the process's effective uid and its `NIXL_TELEMETRY_PROMETHEUS_PORT`. When `/dev/shm`
is not a writable directory, the system temp directory (`TMPDIR`, else `/tmp`) takes
its place, and only processes that resolve the same temp directory aggregate there:
ranks given different `TMPDIR`s, as some schedulers do per job, need an explicit
shared directory. The exporter logs the path it chose at INFO. Processes that share
a port therefore aggregate, and processes given different ports keep separate
endpoints, with no rank configuration. The name knows nothing about runs, though:
unrelated jobs of one user on one host that use the same port share the directory
too, publish each other's series behind one endpoint, and when the job serving it
ends, the other takes the port over. Give concurrent jobs different ports to keep
them apart. An explicit directory always wins:

```bash
export NIXL_TELEMETRY_MULTIPROC_DIR="/run/nixl_metrics" # the same for every rank to aggregate
```

The default only reaches processes that run as the same user and see the same
`/dev/shm` (or, on the fallback, the same temp directory). The processes of one
container always do. Separate containers do only
if they share `/dev/shm`: those of a Kubernetes pod normally do, unless one of them
mounts its own. Containers that share a network namespace (one pod, or a host
network) but not a `/dev/shm` get a directory each, even on one port: the first
owner to bind exports only its own container's processes, and the ranks of the
other containers warn that the port is held by a process outside their run.
Nothing crashes, but nothing aggregates them either; give them an explicit
`NIXL_TELEMETRY_MULTIPROC_DIR` on a local volume they all mount.

The default directory outlives the run. It keeps the owner lock files and the
stores of the processes that exited last, one per agent after a normal teardown,
since reaping needs a live owner scraping after the TTL (see "Stale handling"); the
next run on the same port reaps them on the first scrape after they go stale. On a
host shared with other users, `/dev/shm` is world-writable and the default name is
predictable, so another user can take `/dev/shm/nixl-telemetry-<your euid>-<port>`
first. If what they put there leaves this process unable to create its directory or
its store, the process warns and runs without telemetry instead of failing agent
construction. If it is a directory this process can write to, the exporter warns
that another uid owns it but uses it, and that user can remove your store files.
Either way, set an explicit private `NIXL_TELEMETRY_MULTIPROC_DIR` on such hosts.

Configuration errors here are **fatal, unlike a bind collision**: an explicitly set
`NIXL_TELEMETRY_MULTIPROC_DIR` that cannot be created, and a
`NIXL_TELEMETRY_HISTOGRAM_BUCKETS_US` list longer than 32 bounds, throw out of the
`nixlAgent` constructor rather than leaving the rank running without telemetry.

This mirrors Dynamo's `PROMETHEUS_MULTIPROC_DIR` convention (a shared folder that
every related process writes into, one leader exports): all ranks that should be
aggregated together must use the **same** directory. Unlike Dynamo -- which
auto-creates a temp dir in the parent and lets child engine processes inherit it --
NIXL is a library loaded independently in each rank, so there is no parent to
propagate the path. The default is therefore built from what the ranks of a run
already share, their user and their port, rather than created per process.

Recommended, following Dynamo's model: a shared **local** folder, one per pod /
process-family, treated as ephemeral (e.g. a per-pod Kubernetes `emptyDir`, or a
temp dir cleaned between runs). It must be a local filesystem -- **not** a network
filesystem (NFS/CIFS), where mmap `MAP_SHARED` cross-process visibility is not
guaranteed (the same restriction Dynamo's multiprocess dir has). tmpfs (e.g. a
Memory-medium `emptyDir` or `/dev/shm`) works and avoids any disk writeback, but is
optional -- a plain local dir is fine, since updates hit the page cache and the
per-process store files are ~one page each.

Use a **private** directory (mode `0700`, owned by the run's user) rather than a
world-writable location like `/tmp`. On a shared host a world-writable directory
lets another user pre-plant paths the owner would truncate or unlink. The plugin
already hardens the files themselves (opened with `O_NOFOLLOW`, created `0600`,
and skipped at scrape time when the file's owner is not the reader's effective
uid -- warned about once per file, since such a file is never reaped -- so a
co-tenant cannot inject series). The same check guards the election: a
`nixl-owner.<address:port>.lock` that is not a regular file owned by the run's user is ignored
rather than contended for, so a co-tenant holding a planted lock cannot demote
every rank to writer-only and leave the run unscrapeable.
A missing directory is created `0700`; an existing one is left as it is, with a
warning when it is group- or world-writable.

All aggregated ranks must also share a **time namespace**: staleness compares a
host-wide `CLOCK_MONOTONIC`, so the ranks have to agree on it. No PID namespace
requirement -- liveness is the store's lock, which the kernel resolves regardless
of which namespace the writer's pid lives in. The pid is then only part of the file
name and, for duplicate live agent names, a label -- never something a reader
interprets. Across PID namespaces, `pid` and `agent_instance` may not tell duplicate
names apart: two such agents can have the same pid and instance number, and then
their series collide.

### Optional configuration

```bash
# Scrape port (default 9090) and bind scope.
# The port also names the default NIXL_TELEMETRY_MULTIPROC_DIR.
export NIXL_TELEMETRY_PROMETHEUS_PORT="<port_num>"
export NIXL_TELEMETRY_PROMETHEUS_LOCAL="y" # bind 127.0.0.1 instead of 0.0.0.0

# Optional local_rank label: names the env var that holds the rank (default LOCAL_RANK).
# If that env var is unset, no local_rank label is emitted (agent_name tells the ranks apart).
export NIXL_TELEMETRY_RANK_ENV="LOCAL_RANK"

# Seconds after a dead process's last update before its store is considered stale
# and reaped (default 30). A live process is always published regardless of age.
export NIXL_TELEMETRY_MP_STALE_TTL="30"

# Histogram bucket upper bounds in microseconds -- shared with the DOCA exporter.
# Strictly increasing and positive (fractional sub-microsecond bounds such as
# "0.25,0.5,1,2.5,5,10" are supported); an invalid list fails agent construction
# rather than falling back to the defaults. This exporter keeps its buckets in the
# fixed-layout store, so at most 32 bounds are accepted; a longer list fails agent
# construction rather than being silently truncated.
export NIXL_TELEMETRY_HISTOGRAM_BUCKETS_US="10,100,1000"

# Comma-separated glob allowlist matched against the base event names (unset exports
# everything). A name selects every series for that event (counter, gauge, and the
# transfer-time histogram where applicable). Unmatched tokens are ignored with a
# warning; deactivated metrics are skipped before staging.
export NIXL_TELEMETRY_ENABLED_METRICS="agent_tx_bytes,agent_rx_bytes,agent_err_*"

# Where to look for plug-in .so files (the same variable serves backend plug-ins).
export NIXL_PLUGIN_DIR="path/to/dir/with/.so/files"
```

## Metric labels

Every series is labeled by:

- `hostname` -- host where the agent runs.
- `agent_name` -- the agent name given at initialization.
- `local_rank` -- **optional**, present only when a rank env var (see
  `NIXL_TELEMETRY_RANK_ENV`) is set. This is the local/per-GPU (TP) rank, distinct
  from Dynamo's data-parallel `dp_rank`.
- `status` -- only on `agent_errors_total`, bounded by the fixed `AGENT_ERR_*` set.

One process with one agent therefore carries only `hostname` and `agent_name`
(plus `local_rank` when set), the labels of the former single-process exporter, and
so do several processes whose agents have unique names. On each scrape the collector groups the stores by
`hostname`, `agent_name` and `local_rank`, and for each group publishes:

- **One live writer:** that writer's store. Departed stores of the same name are
  not published, and are still reaped once stale.
- **No live writer:** the most recently updated departed store.
- **Two or more live writers:** every live store, with two more labels to keep them
  apart, and a warning, once per owner, naming the first such name. Peers look
  agents up by name, so this is a misconfiguration.
  - `pid` -- the producing process id. It is deliberately **not** named `instance`
    (a reserved Prometheus target label).
  - `agent_instance` -- a per-process counter distinguishing agents created in the
    same process, which share `pid`.

  A series that started without `pid` and `agent_instance` gains them when the
  duplicate appears, and drops them again once only one live writer is left. The
  base series then resumes at the survivor's cumulative total, so a
  `sum without (pid, agent_instance)` over a window spanning both changes counts
  the survivor's increments in between twice.

What is published depends only on the directory's contents, so an owner failover
publishes the same series.

## Metrics & events

| Event Name | Counter | Gauge | Histogram |
| ---------- | ------- | ----- | --------- |
| `agent_memory_registered` | Yes | Yes | No |
| `agent_memory_deregistered` | Yes | Yes | No |
| `agent_tx_bytes` | Yes | Yes | No |
| `agent_rx_bytes` | Yes | Yes | No |
| `agent_tx_requests_num` | Yes | No | No |
| `agent_rx_requests_num` | Yes | No | No |
| `agent_xfer_time` | Yes | Yes | Yes |
| `agent_xfer_post_time` | Yes | Yes | Yes |
| `agent_trace_phases_dropped` | Yes | No | No |
| `agent_telemetry_events_dropped` | Yes | No | No |
| Error event types (`agent_err_*`) | Yes | No | No |

The names, types and semantics come from the descriptor shared with the DOCA exporter.

- **Counter**: Instance lifetime count of the related value. Summed over the separate events' values. Counter metrics have suffix '_total'
- Error events are exposed as one labeled counter: `agent_errors_total{status="..."}`. The `status` label is bounded by the fixed `AGENT_ERR_*` event set.
- `agent_telemetry_events_dropped_total` is the cumulative count of telemetry events dropped at the producer-side staging queue (when the queue is full and an event cannot be enqueued for export). It does not count BUFFER cyclic-ring loss.
- `agent_trace_phases_dropped_total` is the cumulative count of backend trace phases that could not be recorded because the trace backend failed, reported per flush outside the staging queue.
- **Gauge**: Shows the value per the last event (transaction) and can grow or decrease as each event updates it. The byte gauges follow the `agent_<subject>_last_<unit>` convention (the `_last` qualifier precedes the unit, keeping it distinct from the cumulative `_total` counter of the same base name): `agent_tx_last_bytes` / `agent_rx_last_bytes` carry the byte size of the latest TX/RX request, while `agent_tx_bytes_total` / `agent_rx_bytes_total` carry the running total. The memory gauges follow the same convention -- `agent_memory_registered_last_bytes` / `agent_memory_deregistered_last_bytes` -- and report the byte size of the last (de)registration, distinct from the cumulative `agent_memory_registered_total` / `agent_memory_deregistered_total` counters. The transfer-time events likewise publish both a cumulative `_total` counter and a last-operation gauge (`agent_xfer_time` / `agent_xfer_post_time`), stored internally in nanoseconds and exported as fractional microseconds.
- **Histogram**: Counts the number of observations per pre-defined bins. Please see [Prometheus histograms documentation](https://prometheus.io/docs/practices/histograms/) for more details. The transfer-time events additionally publish latency-distribution histograms `agent_xfer_time_us` and `agent_xfer_post_time_us` (fractional microseconds from nanosecond measurements), exposed as the usual `_bucket{le="..."}` / `_sum` / `_count` series per agent alongside the existing counter and gauge. Bucket boundaries default to a microsecond range covering ~10us..~10s and can be overridden with `NIXL_TELEMETRY_HISTOGRAM_BUCKETS_US` (including fractional sub-microsecond bounds; see "Optional configuration").

## Design scope & limitations

This exporter is **purpose-built for NIXL's telemetry model, not a generic
Prometheus multiprocess store** (in particular it is not compatible with, and does
not reuse, Python `prometheus_client`'s multiprocess format):

- The metric set is fixed at compile time; slots are positional, so metric names
  are never stored in the files. Histogram bucket bounds are the one exception --
  they are stored per file, because each process resolves them from its own
  environment. Ranks configured with different bounds therefore contribute series
  with different `le` sets to the same family; give every rank the same
  `NIXL_TELEMETRY_HISTOGRAM_BUCKETS_US`.
- Per-process label values (`hostname`, `agent_name`, `pid`, `local_rank`) are
  captured once at startup and never change. Events carry only a numeric value --
  there are **no per-observation labels**.
- Consequently the store **cannot represent a metric with a dynamic /
  high-cardinality label** whose value varies per observation. No NIXL metric has
  such a label today; if one is ever added, this exporter would need a different
  (keyed) store.
- **A restart under the same name continues its series.** A rank restarted, or an
  agent re-created in its process, under the same agent name (and `local_rank`)
  takes over its predecessor's series, with its counters starting again from
  zero. Prometheus detects that as a counter reset only if the next scrape reads
  a lower value; a successor that has already passed its predecessor's last
  scraped value is undercounted by that value. Whatever the predecessor recorded
  after the last scrape is lost either way. The former single-process exporter
  behaved the same on every restart. Without a successor, a departed
  process's final values stay published until the stale TTL expires (see "Stale
  handling"); a successor under its name ends that early. If a scrape cannot read
  the successor's store (`EMFILE`, `ENOMEM`) while its predecessor is still inside
  the TTL, that scrape publishes the predecessor's values on the shared series.
  Names that change on every restart (a UUID per worker, say) start new series
  instead. The exposition only ever contains the live processes plus, per agent, at
  most one departed store still inside the stale TTL, so scrape size stays
  bounded -- but the TSDB accumulates one series set per name seen
  within the retention window, so a crash-looping deployment with such names grows
  cardinality at the restart rate. Aggregate `agent_name` away
  (`sum without (agent_name) (...)`) for stable per-host or, with `local_rank`,
  per-rank views. Where no process can lock its store, every store reads as held,
  so a restart under the same name is warned about and labeled as a duplicate live
  name: both stores stay published, with `pid` and `agent_instance`, since nothing
  is reaped in that mode either.
