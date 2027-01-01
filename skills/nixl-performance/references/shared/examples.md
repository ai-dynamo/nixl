# Worked examples (real captures, 100 Gb/s testbed)

Hang/fail / zero-byte examples belong in nixl-install transfer-path, not here.

## 1. "Bandwidth halves for a while, then recovers"

`nixl_telemetry.py /tmp/nixl-<run>.prom --agent initiator` (nixlbench's initiator agent name; 1 MiB, batch 1):

```
GBps_median = 10.508
avg_xfer_us_median = 94.832
avg_post_us_median = 0.004
errors = {}
drops_below_70pct = [{'from_s': 21.4, 'to_s': 51.1, 'GBps_median': 5.382, 'avg_xfer_us_median': 186.78, 'avg_post_us_median': 0.005}]
```

Diagnosis: pattern 4, fabric contention. For 30 s, transfer time doubles while
post time stays at 0.005 µs and no errors appear, and the rate recovers on its
own. Flat post time points away from a starved sender (pattern 5), but at
sub-microsecond post times telemetry reads near zero either way. Confirm the
sender CPU with nonvoluntary context switches, as in section 2.
Action: find the other traffic on the link for that window.

## 2. Slow sender or slow receiver? (4 KiB, batch 1; healthy ~0.83 GB/s, 4.18 µs, post 0.002 µs)

| Capture | GBps_median | avg_xfer_us_median | avg_post_us_median | Also at 1 MiB |
|---|---|---|---|---|
| A | 0.437 | 8.82 | 0.579 | 5.47 GB/s (halved) |
| B | 0.613 | 5.99 | 0.002 | 10.94 GB/s (unchanged) |

- A is pattern 5, sender CPU starved: every size slows by the same factor, and
  post time rises from 0.002 to 0.58 µs. Confirm with sender nonvoluntary
  context switches.
- B is pattern 6, receiver CPU starved: only small transfers slow; post stays
  flat; bulk untouched. Check the target host’s CPU share.

## 3. Leftover UCX setting (1 MiB, batch 1)

| | GBps_median | avg_xfer_us_median | avg_post_us_median | post_share_median |
|---|---|---|---|---|
| Clean run | 10.52 | 94.6 | 0.002 | 0.00 |
| Suspect run | 10.30 | 96.8 | 57.1 | 0.59 |

Bandwidth is only 2% lower, yet 59% of every request is spent posting with one
descriptor per request. That is not a descriptor loop (pattern 9 needs many
descriptors); UCX is copying on the CPU instead of zero-copy. Env diff showed
`UCX_ZCOPY_THRESH=inf` (pattern 8). Action: remove it; confirm zero-copy range
in the `UCX_PROTO_INFO=y` table.
