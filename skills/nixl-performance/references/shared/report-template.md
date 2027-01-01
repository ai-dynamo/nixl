# Performance report template

Fill after inspect → collect-if-needed → route-from-data. One primary pattern per
report (or “healthy / baseline” on a clean maintenance pass).

## Summary

- **Mode:** incident | maintenance
- **Route:** rate-vs-fabric | host-contention | settings-posting | startup-delay | (none — healthy)
- **Pattern id / name:**
- **Verdict:** expected / healthy | fix applied | needs host/fabric change | hand off to nixl-install
- **One-line cause (or baseline note):**

## Workload

- Size / batch (or SGL shape):
- Backend / fabric (if known):
- Initiator agent id:

## Telemetry (initiator medians unless noted)

| Metric | Value |
|---|---|
| GBps_median | |
| avg_xfer_us_median | |
| avg_post_us_median | |
| post_share_median | |
| errors (if any) | |

If zero bytes or a run-ending error: report handoff to nixl-install instead of a pattern. A late error after healthy transfer: hand it off and still report the healthy part.

## Fabric / baseline comparison

- Reference used (table row or perftest at matched depth):
- Delta:

## Confirming fact

- Host or env check (ctxt switches, numa_maps, UCX env, THP, etc.):

## Action taken

- Change:
- Re-measure result:

## References

- Capture file / scrape window:
- Script: `scripts/nixl_telemetry.py`
