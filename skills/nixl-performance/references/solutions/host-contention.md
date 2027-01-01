# Solution: host contention and placement

## Scope

- **Use** when data points at sender/receiver CPU scheduling or NUMA / GPU–NIC
  placement while transfers still complete: all sizes slow with higher post
  (sender), small-only slow with bulk intact (receiver), or far-node placement.
- **Not** for path/setup failures (wrong GID, no GPUDirect, backend missing) →
  nixl-install; flat-post temporary drops → [rate-vs-fabric](rate-vs-fabric.md);
  leftover knobs or descriptor loops → [settings-posting](settings-posting.md).
- **Check:** small vs bulk under the same load; post vs baseline; host facts below.

## Patterns

| Id | Name | Telemetry signature | Confirm | Action |
|---|---|---|---|---|
| 5 | Sender CPU starved | All sizes slow by similar factor; `avg_post_us` up | Sender nonvoluntary ctxt switches / CPU share | Pin/isolate sender CPUs; reduce colocated load |
| 6 | Receiver CPU starved | Small-only slowdown (~+2 µs, 4 KiB −27%); post flat; bulk unchanged; target counters quiet. Likely because nixlbench sends a notification per request that the target must process | Target CPU share / run queue | Free target CPUs |
| 7 | NUMA placement | Sender memory/CPU on a node far from the NIC: small ~+1 µs (+25% time, −18% GB/s) with flat post at batch 1; per-descriptor post about doubles when batching; bulk unchanged unless the link is faster than the socket interconnect | `numa_maps` vs NIC `numa_node` | Pin process and memory to the NIC's node |

Thread contention on one agent is pattern 10 in [settings-posting](settings-posting.md).

## Checks

1. Same capture at a small size (e.g. 4 KiB) and a bulk size (e.g. 1 MiB).
2. Pattern 5 vs 6: post time and whether bulk rate moves.
3. Host facts from [collection](../shared/collection.md) §5.
4. Topology that **blocks** GPU RDMA entirely is install/transfer-path — keep only
   cases where transfers still run slowly.

## Fix / next

Apply the smallest placement or CPU isolation change; re-run the same sizes.
If post share is huge with clean CPU → [settings-posting](settings-posting.md).

## Example

See [examples](../shared/examples.md) §2 (slow sender vs slow receiver).
