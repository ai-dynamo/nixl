#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarise the JSON lines of ``fanin_bw read`` (one file per run: ``nN-repR.json``).

    fanin_report.py DIR [--check]

``DIR`` holds ``nN-repR.json`` (N owners, repetition R) or ``DIR/runs/``. Prints a markdown table
per N: the throughput of every repetition (``gbps``, the fixed-window prorated estimator), mean,
min, max, the completion-span value, batch latencies, failures, verify mismatches and the
fewest verified objects of any owner. With ``--check`` the exit code is 1 when a run has failed
objects, verify mismatches, an owner whose payload was never verified, or no throughput
(``gbps`` null: too few batches in the window); this is the pass/fail of the orchestrator.
Stdlib only (no venv needed on the control host).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

RUN_FILE = re.compile(r"^n(\d+)-rep(\d+)\.json$")

Runs = Dict[int, List[Dict[str, Any]]]


def load_runs(directory: Path) -> Runs:
    """The runs of ``directory`` (or ``directory/runs``) by owner count, ordered by repetition."""
    if (directory / "runs").is_dir():
        directory = directory / "runs"
    found: List[Tuple[int, int, Dict[str, Any]]] = []
    for path in sorted(directory.glob("n*-rep*.json")):
        match = RUN_FILE.match(path.name)
        if not match:
            continue
        text = path.read_text().strip()
        if text:  # an empty file: the run produced no JSON line
            found.append((int(match.group(1)), int(match.group(2)), json.loads(text)))
    runs: Runs = {}
    for n, _rep, run in sorted(found, key=lambda t: (t[0], t[1])):
        runs.setdefault(n, []).append(run)
    return runs


def problems(run: Dict[str, Any]) -> List[str]:
    """Why a run does not count as passed (empty: fine)."""
    found = []
    if run.get("gbps") is None:
        found.append("no throughput (too few batches in the window)")
    failed = int(run.get("failed_objects", 0)) + int(
        run.get("failed_outside_window", 0)
    )
    if failed:
        found.append(f"{failed} failed objects")
    if int(run.get("verify_mismatches", 0)):
        found.append(f"{run['verify_mismatches']} verify mismatches")
    unverified = [o for o, v in run.get("verified_per_owner", {}).items() if not v]
    if unverified:
        found.append(f"owners never verified: {unverified}")
    return found


def table(runs: Runs) -> str:
    """The markdown summary."""
    rows = [
        "| N | gbps per rep | mean | min | max | completion-span mean | p50 / p99 ms | "
        "failed (+outside) | mismatches | verified per owner (min) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n in sorted(runs):
        rs = runs[n]
        g = [r["gbps"] for r in rs if r.get("gbps") is not None]
        spans = [
            r["gbps_completion_span"]
            for r in rs
            if r.get("gbps_completion_span") is not None
        ]
        lat = [r["batch_latency_ms"] for r in rs]
        verified = [min(r["verified_per_owner"].values(), default=0) for r in rs]
        rows.append(
            f"| {n} | {', '.join(f'{v:.2f}' for v in g)} | "
            f"{statistics.mean(g) if g else float('nan'):.2f} | "
            f"{min(g) if g else float('nan'):.2f} | {max(g) if g else float('nan'):.2f} | "
            f"{statistics.mean(spans) if spans else float('nan'):.2f} | "
            f"{statistics.mean(x['p50'] for x in lat):.0f} / "
            f"{statistics.mean(x['p99'] for x in lat):.0f} | "
            f"{sum(r['failed_objects'] for r in rs)} (+{sum(r['failed_outside_window'] for r in rs)})"
            f" | {sum(r['verify_mismatches'] for r in rs)} | {min(verified)} |"
        )
    return "\n".join(rows) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true", help="exit 1 on any failed run")
    args = parser.parse_args()
    runs = load_runs(args.directory)
    if not runs:
        print(f"no nN-repR.json runs in {args.directory}", file=sys.stderr)
        return 1
    print(table(runs), end="")
    bad = [
        f"n={n} rep={i + 1}: {p}"
        for n, rs in sorted(runs.items())
        for i, r in enumerate(rs)
        for p in problems(r)
    ]
    for line in bad:
        print(f"FAILED {line}", file=sys.stderr)
    return 1 if bad and args.check else 0


if __name__ == "__main__":
    sys.exit(main())
