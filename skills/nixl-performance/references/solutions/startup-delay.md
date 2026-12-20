# Solution: startup and registration delay

## Scope

- **Use** when time-to-first-transfer is dominated by memory registration: large
  `seen_s` → `registered_s` or `registered_s` → first TX, growing with buffer size.
  Target GPU-memory (VRAM) registration takes 0.2-0.7 s regardless of size
  ([measured-evidence](../shared/measured-evidence.md)); that is normal, not this pattern.
- **Not** when the initiator never sends bytes, errors, or the peer never appears →
  nixl-install. Waiting for a peer is not slow startup; measure from the peer's
  `seen_s`. Steady-state GB/s problems → other routes.
- **Check:** separate peer-wait from registration; THP / AnonHugePages and size.

## Patterns

| Id | Name | Signature | Action |
|---|---|---|---|
| 11 | Slow registration (THP / pages) | Registration gap grows with buffer size: ~0.5 s/GiB with 4 KiB pages vs ~0.1 s/GiB with glibc THP (`GLIBC_TUNABLES=glibc.malloc.hugetlb=1`) or hugetlbfs | Enable THP / huge pages where safe; register once; avoid register-during-transfer |

## Checks

1. Lifecycle fields from telemetry: `seen_s`, `registered_s`, `first_tx_s` (first
   TX or RX). They count from the first scrape, not process start. Events
   already past at the first scrape read ~0; later events read their offset
   from that scrape, but the time before it is never measured, so a late
   capture cannot rule out a delay. Start the scraper before the workload, or
   use application log timestamps.
2. `AnonHugePages` / `Rss` in smaps_rollup; THP sysfs ([collection](../shared/collection.md) §5).

## Fix / next

Prefer huge pages for large registrations; reuse registrations; do not register
on a second thread while transferring — registration holds the agent lock and
stalls transfers (nixl#2861). Re-time `seen_s` → first TX after the change.
Table: [measured-evidence](../shared/measured-evidence.md) §Startup and registration.
