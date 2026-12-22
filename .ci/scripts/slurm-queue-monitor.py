#!/usr/bin/env python3
"""Report the oldest pending Slurm allocation per unreported late Jenkins build."""

import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple


class Allocation(NamedTuple):
    wait: int
    build: str
    partition: str
    reason: str
    position: int


def scan(reported: set[str], limit: int) -> tuple[str, list[str]]:
    user = os.environ["SLURM_HEAD_USER"]
    labels = os.environ["ALLOCATION_LABELS"]
    # Optional framework label before the build number, then the shared library's suffix.
    name = re.compile(rf"([A-Za-z0-9_.-]+?)(?:-(?:{labels}))?-([0-9]+)-[0-9a-f]{{8}}")
    output = subprocess.check_output(
        [
            "ssh",
            "-i",
            os.environ["SSH_KEY_FILE"],
            "-oStrictHostKeyChecking=no",
            "-oUserKnownHostsFile=/dev/null",
            "-oBatchMode=yes",
            "-oConnectTimeout=30",
            "-oLogLevel=ERROR",
            f"{user}@{os.environ['SLURM_HEAD_NODE']}",
            "date +%s && env SLURM_TIME_FORMAT=%s squeue --noheader "
            "--states=PENDING --sort=-p,i --format='%u|%P|%V|%r|%j'",
        ],
        text=True,
    )
    clock, *jobs = output.splitlines()
    now = int(clock)
    pending: Counter[str] = Counter()
    oldest: dict[str, Allocation] = {}
    allocations = 0
    for line in jobs:
        # A job name is free text: skip a line that is not a full job record.
        if line.count("|") < 4:
            continue
        owner, partitions, submitted, reason, job = line.split("|", 4)
        # Count all users in priority order. Report rank in the first partition.
        parts = partitions.split(",")
        pending.update(parts)
        if owner != user:
            continue
        match = name.fullmatch(job)
        if not match:
            print(f"Skipping non-CI job {job!r}", file=sys.stderr)
            continue
        if not submitted.isdecimal() or int(submitted) <= 0:
            raise ValueError(f"Unexpected submit time {submitted!r} for {job}")
        allocations += 1
        build = "/".join(match.groups())
        wait = now - int(submitted)
        if build in reported or wait < limit:
            continue
        if build not in oldest or wait > oldest[build].wait:
            oldest[build] = Allocation(wait, build, parts[0], reason, pending[parts[0]])

    print(
        f"Pending jobs: {len(jobs)}, CI allocations: {allocations}, "
        f"new builds pending for {limit} seconds or more: {len(oldest)}",
        file=sys.stderr,
    )
    rows = sorted(oldest.values(), reverse=True)
    table = "".join(
        "\t".join(map(str, (*row, pending[row.partition]))) + "\n" for row in rows
    )
    return table, [row.build for row in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="print only, write no files"
    )
    args = parser.parse_args()
    threshold = os.environ["QUEUE_ALERT_AFTER"]
    if not threshold.isdecimal():
        parser.error("QUEUE_ALERT_AFTER must be a number of seconds")
    state = Path(os.environ["STATE_FILE"])
    if not args.dry_run:
        state.parent.mkdir(parents=True, exist_ok=True)
        state.touch()
    history = state.read_text().splitlines() if state.exists() else []
    table, builds = scan(set(history), int(threshold))
    print(table, end="")
    if not args.dry_run:
        Path("queue-alert.tsv").write_text(table)
        history.extend(builds)
        # Jenkins commits this state only after a successful production mail.
        Path("queue-alert.state").write_text("".join(f"{b}\n" for b in history[-1000:]))
