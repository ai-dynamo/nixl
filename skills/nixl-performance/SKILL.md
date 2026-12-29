---
name: nixl-performance
description: >-
  Diagnose slow but running NIXL transfers, or health-check a running job, from
  NIXL telemetry. Contents: scripts/scrape.sh polls named NIXL Prometheus
  exporters over HTTP into a capture file; scripts/nixl_telemetry.py summarizes
  a capture (rates, per-request times, stalls, drops); reference guides
  attribute the cause (fabric, CPU/NUMA, UCX settings, posting, startup) and
  give operator commands for telemetry setup, nixlbench probes, ib_write_bw
  baselines and host facts. Not for install or hang/fail (nixl-install).
license: Apache-2.0
metadata:
  author: NVIDIA NIXL Team <aglick@nvidia.com>
  version: "0.1.0"
  tags:
    - nixl
    - performance
    - telemetry
    - troubleshooting
  license-source: https://github.com/ai-dynamo/nixl/blob/main/LICENSE
---

# NIXL Performance

## Purpose

Help an AI agent maintain and diagnose **slow but running** NIXL transfers from
Prometheus telemetry and host facts. Use for **incident diagnosis** and
**periodic maintenance**. Always **look at the data first**; only then choose
routes from what the evidence shows. Do not own setup, load, init, or path
failures.

## Prerequisites

Access to the target hosts or user-provided telemetry captures. Prefer a
Prometheus text dump with NIXL telemetry enabled; do not guess rates from logs
alone. This skill assumes the deployed NIXL matches the repository revision
that ships the skill (same commit or release); metric names, labels, and
nixlbench flags are read against that matched tree.

## When to use

- Regular health check on a working NIXL path (baseline rates, posting cost,
  registration time, env leftovers).
- Incident: transfers complete (or keep running) but GB/s or latency looks wrong.
- Comparing NIXL/nixlbench to line rate or perftest at matched depth.

## When not to use

Hand off to **nixl-install** (its **transfer-path** route) when NIXL is missing,
fails to load or create a backend; transfers never start, hang before first
byte, error out, skip, or take an unexpected path (wrong backend, TCP
fallback, protocol mismatch, GID/RoCE setup). If there is path failure *and*
slowness, finish the install/path route first, then return here.

## Minimum evidence

| Input | Why |
|---|---|
| Prometheus text dump with NIXL telemetry | Rate and timing series |
| Transfer size and batch (or SGL shape) | Compare to fabric refs |
| Which side is initiator | Byte counters are initiator-only for one-sided ops |
| Optional: `UCX_*` / `NIXL_*` env; `UCX_PROTO_INFO=y` | Leftover knobs and selected protocols |
| Optional: host facts (CPU, NUMA, THP) | Confirm contention / startup patterns |

## Metrics

- **post time**: `postXferReq` entry until the backend returns (CPU cost of posting).
- **transfer time**: `postXferReq` until completion is seen.
- **post_share** = post / transfer.
- **in flight** ≈ requests/s × transfer time (nixlbench defaults to 1 request
  per thread, set by `--pipeline_depth`).
- Byte counters are initiator-side for one-sided ops; READ counts as RX. Rates
  use TX+RX.
- Telemetry truncates transfer and post times to whole µs, so `avg_xfer_us`
  underreports the actual duration by up to 1 µs and post times under 1 µs
  report as ≈ 0. When post time is near 0, flat post time does not clear the
  sender; confirm with nonvoluntary context switches.

## Instructions

Spine: inspect → collect if needed → route from data → report. Works for a
firefight and for scheduled maintenance. Select routes **only after**
inspect/collect.

### 1. Inspect what you already have

- Prometheus / scrape dumps; prior `nixl_telemetry.py` summaries
- Process env (`UCX_*`, `NIXL_*`), workload size/batch/threads
- Any host samples (ctxt switches, numa_maps, THP, topo)

Triage:

- Zero bytes, hang before first TX, or an error that **ends** the run → **stop**;
  use nixl-install transfer-path.
- Bytes moved, then a late error: note it and hand the error to nixl-install,
  but still analyse the healthy part here.
- Non-zero bytes, no errors → continue (incident or maintenance).

### 2. Collect if evidence is insufficient

If you cannot compare initiator GB/s, `avg_xfer_us` and `avg_post_us` for the
size under review, collect until the minimum evidence is met
([collection](references/shared/collection.md)). Invoke the helpers below with
the agent's `run_script` (or equivalent shell) from the skill root.

Example:

```bash
CAP=/tmp/nixl-<run>.prom   # new empty path per run; scrape.sh refuses a non-empty file
scripts/scrape.sh "$CAP" 0.5 init=127.0.0.1:19090 tgt=<target-ip>:19091 &
SCRAPE_PID=$!
# ... run the workload ...
kill "$SCRAPE_PID"
python3 scripts/nixl_telemetry.py "$CAP"    # every active agent, headed `## <label>/<agent_name>`
python3 scripts/nixl_telemetry.py "$CAP" --agent <initiator agent_name>   # nixlbench: initiator
```

If nothing is running, do the static checks first (`UCX_*`/`NIXL_*` env, UCX
version / SGL, NUMA placement, THP), then run the nixlbench probe in collection §4.

For maintenance with no incident, still capture a short steady run so routes are
chosen from numbers.

### 3. Select route(s) from what the data shows

More than one is fine; order by strongest signal.

| Evidence in the data | Route |
|---|---|
| Medians vs fabric / perftest refs; temporary GB/s drops with flat post time | [rate-vs-fabric](references/solutions/rate-vs-fabric.md) |
| All sizes scaled down + higher post; small-only slow; NUMA mismatch | [host-contention](references/solutions/host-contention.md) |
| High `post_share`, leftover `UCX_*`, many descriptors, multi-thread one agent | [settings-posting](references/solutions/settings-posting.md) |
| Large `seen_s`→`registered_s` or registration→first TX (not peer-wait) | [startup-delay](references/solutions/startup-delay.md) |

### 4. Shared workflow

1. Re-check medians against [measured-evidence](references/shared/measured-evidence.md)
   (or the user's matched-depth perftest).
2. Confirm the pattern with one targeted host/env fact if telemetry is ambiguous.
3. Propose the smallest change for user approval (or record "healthy" on a
   maintenance pass). Do not change host/config without confirmation.
4. Re-measure the same size/batch when a fix was applied.

### 5. Report

Fill [report-template](references/shared/report-template.md). Note incident or
maintenance; cite pattern id (or "healthy / baseline"), median GB/s, xfer/post
times, and the confirming fact.

## Scripts

| Script | Inputs and output |
|---|---|
| `scripts/scrape.sh` | Interval and `label=host:port` exporters; writes timestamped Prometheus scrapes to a new/empty capture file (prefer `/tmp/nixl-<run>.prom`). |
| `scripts/nixl_telemetry.py` | Capture file plus optional `--agent`, `--block`; prints initiator medians (GB/s, xfer/post times, drops, `zero_progress_windows`). Run without `--agent` to list agents, then `--agent <initiator agent_name>` (nixlbench names it `initiator`; match is exact). |

## Examples

Worked captures live in [examples](references/shared/examples.md): fabric
contention (rate halves then recovers), sender vs receiver CPU starvation, and
leftover `UCX_ZCOPY_THRESH=inf`.

## Limitations

- Owns rate/latency of executing transfers only; hang/fail/path/setup → nixl-install.
- Absolute GB/s tables in measured-evidence are from a 100 Gb/s testbed; scale to the fabric under test.
- `BENCHMARK.md` and `skill.oms.sig` are produced by NVSkills CI after evaluation; do not hand-edit them.

## Troubleshooting

| Symptom | Cause | Solution |
|---|---|---|
| Zero bytes / protocol error / hang before first TX | Transfer-path or setup failure | Stop; use nixl-install transfer-path |
| Thin or missing telemetry | Exporter not enabled or scrape too short | Follow [collection](references/shared/collection.md); raise `NIXL_TELEMETRY_BUFFER_SIZE` |
| “Slower than perftest” at small messages | Queue-depth mismatch (latency-bound) | Compare at matched depth; see rate-vs-fabric |
| High `post_share` with one descriptor | Leftover UCX copy setting | Diff env; unset leftovers; confirm `UCX_PROTO_INFO` |
| Non-empty `zero_progress_windows` | No completions for ≥ 2 scrapes mid-run: idle app, stalled initiator, or fabric hang. The exporter answering scrapes does not show the app thread was running, and one transfer in the window's time bucket is just the request in flight when progress stopped | Check errors and whether the app should have been sending; then initiator process state and nonvoluntary context switches for that window vs NIC retransmit/timeout counters and `dmesg`; a stall with errors → nixl-install |

## Layout

```
SKILL.md
skill-card.md
scripts/nixl_telemetry.py, scripts/scrape.sh
evals/
references/
  solutions/   # scope, patterns, checks, fixes per route
  shared/      # collection, measured evidence, examples, report template
```
