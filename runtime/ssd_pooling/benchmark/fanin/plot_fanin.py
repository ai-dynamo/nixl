#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bar plot of a fan-in sweep: reader ingress GB/s over the number of owners N.

    plot_fanin.py DIR OUT.png [--nic-gbps 191.0] [--one-nic-gbps 47.76] [--ssd-gbps 27.6]
                  [--title TEXT]

``DIR`` is the output directory of ``run_fanin.sh`` (``nN-repR.json`` files, see
fanin_report.py). Bars: mean ``gbps`` (fixed-window prorated estimator) per N, error bars =
min..max of the repetitions. Optional lines: ``--nic-gbps`` (solid red: the measured ingress
ceiling of the reader's NICs, e.g. the sum of concurrent ``ib_write_bw`` pairs / 8),
``--one-nic-gbps`` (dotted red: one NIC) and ``--ssd-gbps`` (dashed green: the aggregate SSD
bandwidth of N owners = N x this value, e.g. from fio). Needs matplotlib (not in the data path).
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fanin_report  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--nic-gbps", type=float, help="ingress ceiling of all reader NICs, GB/s"
    )
    parser.add_argument(
        "--one-nic-gbps", type=float, help="ingress ceiling of one NIC, GB/s"
    )
    parser.add_argument(
        "--ssd-gbps", type=float, help="SSD bandwidth of one owner, GB/s"
    )
    parser.add_argument(
        "--title", default="NIXL SSD Pooling fan-in: 1 reader, N owners"
    )
    args = parser.parse_args()
    runs = fanin_report.load_runs(args.directory)
    if not runs:
        print(f"no nN-repR.json runs in {args.directory}", file=sys.stderr)
        return 1
    ns = sorted(runs)
    series = {n: [r["gbps"] for r in runs[n] if r.get("gbps") is not None] for n in ns}
    ns = [n for n in ns if series[n]]
    mean = [statistics.mean(series[n]) for n in ns]
    low = [m - min(series[n]) for m, n in zip(mean, ns)]
    high = [max(series[n]) - m for m, n in zip(mean, ns)]
    left, right = min(ns) - 0.5, max(ns) + 0.5
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.bar(
        ns,
        mean,
        0.6,
        yerr=[low, high],
        capsize=5,
        color="#4c78a8",
        zorder=3,
        label="reader ingress (mean, min..max of the repetitions)",
    )
    for n, m in zip(ns, mean):
        ax.text(n + 0.32, m, f"{m:.1f}", ha="left", va="center", fontsize=10, zorder=4)
    top = max(mean)
    if args.nic_gbps:
        ax.hlines(
            args.nic_gbps,
            left,
            right,
            colors="#d62728",
            linewidth=2.5,
            zorder=5,
            label=f"reader NICs, ib_write_bw {args.nic_gbps:.1f}",
        )
        top = max(top, args.nic_gbps)
    if args.one_nic_gbps:
        ax.hlines(
            args.one_nic_gbps,
            left,
            right,
            colors="#d62728",
            linestyles="dotted",
            zorder=5,
            label=f"one NIC, ib_write_bw {args.one_nic_gbps:.2f}",
        )
        top = max(top, args.one_nic_gbps)
    if args.ssd_gbps:
        ax.plot(
            ns,
            [n * args.ssd_gbps for n in ns],
            "--o",
            color="#2ca02c",
            linewidth=2,
            zorder=5,
            label=f"aggregate owner SSD (N x {args.ssd_gbps:g})",
        )
        top = max(top, args.ssd_gbps * max(ns))
    ax.set_xlim(left, right + 0.4)
    ax.set_ylim(0, top * 1.05)
    ax.set_xticks(ns)
    ax.set_xlabel("N owners")
    ax.set_ylabel("GB/s (1e9 B/s)")
    ax.set_title(args.title)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
