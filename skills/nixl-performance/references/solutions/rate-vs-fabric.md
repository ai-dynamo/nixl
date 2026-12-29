# Solution: rate vs fabric reference

## Scope

- **Use** when initiator medians for the size under review must be judged against
  fabric / perftest refs: bulk near line rate, latency-bound small messages,
  temporary drops with flat post time, or "slower than perftest".
- **Not** for a user label alone without medians. High `post_share` or leftover env →
  [settings-posting](settings-posting.md); small-only or all-sizes slowdown with
  CPU/NUMA signals → [host-contention](host-contention.md).
- **Check:** non-zero bytes, no run-ending error; summarize initiator medians; compare.

## Patterns (keep ids stable with field captures)

| Id | Name | Telemetry signature | Action |
|---|---|---|---|
| 2 | Healthy fabric-bound | Bulk GB/s ≥ ~90% of raw `ib_write_bw` on the same NIC/GID | Done; report as expected |
| 3 | Latency-bound workload | `in_flight_est` ≈ 1 per thread, post ≈ 0, transfer ≈ one RTT (small) or wire time + RTT; `ib_write_bw --tx-depth=1` gives the same per-op time. Explains "nixlbench slower than perftest/ucx_perftest" (depth 1 vs 32/128) | Not a NIXL defect; put more in flight (batch, pipeline, threads) |
| 4 | Fabric contention | Temporary drop in GB/s; `avg_xfer_us` rises; `avg_post_us` flat; recovers | Find competing traffic (switch/job); not NIXL CPU |

## Checks

1. Run `scripts/nixl_telemetry.py /tmp/nixl-<run>.prom` to list agents, then rerun with
   `--agent <initiator agent_name>` (`initiator` in nixlbench).
2. Compare medians to [measured-evidence](../shared/measured-evidence.md) for the
   same size/batch (100 Gb/s table unless the user supplies another fabric).
3. For "slower than perftest": match **queue depth / outstanding ops**, message
   size, and HCA (nixl#1021, #1598).
4. Windows where GB/s falls below ~70% of the run median with flat post time
   (`drops_below_70pct`) → pattern 4. If post time is sub-µs it reads ≈ 0 either
   way; confirm the sender with nonvoluntary context switches. In a size sweep,
   the slower small-size phase also lands in this list; judge each size alone.

## Fix / next

- Pattern 2–3: document expected behavior; no NIXL change.
- Pattern 4: isolate link contention; re-measure after the window.
- If post time rose or only one size class is wrong → switch to
  [host-contention](host-contention.md) or [settings-posting](settings-posting.md).

## Example

See [examples](../shared/examples.md) §1 (bandwidth halves, then recovers).
