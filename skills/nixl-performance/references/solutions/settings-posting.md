# Solution: settings and posting cost

## Scope

- **Use** when transfers run but posting or settings cost performance: high
  `post_share`, leftover `UCX_*` forcing copy, many descriptors per request, or
  several threads on one agent.
- **Not** for knobs that cause hang, fail, zero bytes or wrong path (e.g.
  `UCX_IB_GPU_DIRECT_RDMA=no`, forced TCP, backend creation failure) → nixl-install.
- **Check:** `post_share = avg_post_us / avg_xfer_us`; env diff vs clean run;
  descriptors per request and threads per agent.

## Patterns

| Id | Name | Signature | Action |
|---|---|---|---|
| 8 | Leftover UCX / NIXL knobs | Rate down or unstable; env has e.g. `UCX_ZCOPY_THRESH=inf`; `UCX_PROTO_INFO` shows copy | Unset leftovers; confirm zero-copy range in proto table |
| 9 | Descriptor posting loop | Post ≈ descriptors × ~0.2 µs (UCX < 1.22 or `NIXL_UCX_SGL_ENABLE=n`; no `sgl` in `UCX_PROTO_INFO`); measure with `nixl_telemetry.py --block <descriptor bytes>` (`post_us_per_descriptor`). With one request in flight posting overlaps the wire, so SGL (UCX ≥ 1.22) collapses post time but does **not** raise GB/s; it matters only when CPU is contended (patterns 5/7/10) | Merge contiguous descriptors; upgrade UCX to free CPU |
| 10 | Thread contention (agent lock) | requests/s grows far less than thread count (2 thr 1.6×, 4 thr 2.8×); post and transfer rise with threads (nixl#813) | One agent per thread, or batch instead of threads |

## Checks

1. `post_share` and `in_flight_est` from the initiator summary.
2. Env diff vs a clean run; prefer removing unknowns over stacking new `UCX_*`.
3. Descriptor count / batch from the workload or nixlbench flags; UCX version and
   SGL support ([collection](../shared/collection.md) §2).

## Fix / next

Revert leftover env; merge descriptors; restructure threads. Re-measure.
Numbers: [measured-evidence](../shared/measured-evidence.md).

## Example

See [examples](../shared/examples.md) §3 (leftover `UCX_ZCOPY_THRESH=inf`).
