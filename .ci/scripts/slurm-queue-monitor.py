#!/usr/bin/env python3
"""Report the oldest pending Slurm allocation per unreported late Jenkins build.

Also list the CI allocations, pending or running, for the orphan check.
"""

import argparse
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import NamedTuple

QUEUE = (
    "env SLURM_TIME_FORMAT=%s squeue --noheader --states=PENDING,CONFIGURING,RUNNING "
    "--sort=-p,i --format='%i|%T|%u|%P|%V|%r|%j'"
)


class Job(NamedTuple):
    id: str
    state: str
    owner: str
    partitions: str
    submitted: str
    reason: str
    name: str


class Allocation(NamedTuple):
    wait: int
    build: str
    partition: str
    reason: str
    position: int


def parse_queue(lines: list[str]) -> list[Job]:
    # A job name is free text: skip a line that is not a full job record.
    return [Job(*line.split("|", 6)) for line in lines if line.count("|") >= 6]


def jenkins_build(job: Job) -> tuple[str, str] | None:
    labels = os.environ["ALLOCATION_LABELS"]
    # Optional framework label before the build number, then the shared library's suffix.
    match = re.fullmatch(
        rf"([A-Za-z0-9_.-]+?)(?:-(?:{labels}))?-([0-9]+)-[0-9a-f]{{8}}", job.name
    )
    if not match:
        print(f"Skipping non-CI job {job.name!r}", file=sys.stderr)
        return None
    if not job.submitted.isdecimal() or int(job.submitted) <= 0:
        raise ValueError(f"Unexpected submit time {job.submitted!r} for {job.name}")
    return match[1], match[2]


def allocation_row(cluster: str, job: Job, build: tuple[str, str]) -> str:
    return "\t".join((cluster, job.id, job.state, job.submitted, *build)) + "\n"


def scctl_allocations() -> str:
    """The CI allocations on the scctl clusters; needs SCCTL_USER and SCCTL_PASSWORD."""
    scctl = ["scctl", "--raw-errors"]
    subprocess.run([*scctl, "login"], check=True, stdout=sys.stderr)
    exists = subprocess.run(
        [*scctl, "client", "exists"], stdout=subprocess.PIPE, text=True
    )
    if exists.stdout.strip() == "client does not exist":
        subprocess.run([*scctl, "client", "create"], check=True, stdout=sys.stderr)
    output = subprocess.check_output(
        [*scctl, "client", "connect", "--", f"{QUEUE} --me"], text=True
    )
    return "".join(
        allocation_row("scctl", job, build)
        for job in parse_queue(output.splitlines())
        if (build := jenkins_build(job))
    )


def scan(reported: set[str], limit: int) -> tuple[str, list[str], str]:
    user = os.environ["SLURM_HEAD_USER"]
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
            f"date +%s && {QUEUE}",
        ],
        text=True,
    )
    clock, *lines = output.splitlines()
    now = int(clock)
    pending: Counter[str] = Counter()
    oldest: dict[str, Allocation] = {}
    allocations = ""
    for job in parse_queue(lines):
        waiting = job.state == "PENDING"
        # Count all users in priority order. Report rank in the first partition.
        parts = job.partitions.split(",")
        if waiting:
            pending.update(parts)
        if job.owner != user:
            continue
        name = jenkins_build(job)
        if not name:
            continue
        allocations += allocation_row("dlcluster", job, name)
        if not waiting:
            continue
        build = "/".join(name)
        wait = now - int(job.submitted)
        if build in reported or wait < limit:
            continue
        if build not in oldest or wait > oldest[build].wait:
            oldest[build] = Allocation(
                wait, build, parts[0], job.reason, pending[parts[0]]
            )

    print(
        f"CI allocations: {allocations.count(chr(10))}, "
        f"new builds pending for {limit} seconds or more: {len(oldest)}",
        file=sys.stderr,
    )
    rows = sorted(oldest.values(), reverse=True)
    table = "".join(
        "\t".join(map(str, (*row, pending[row.partition]))) + "\n" for row in rows
    )
    return table, [row.build for row in rows], allocations


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="print only, write no files"
    )
    parser.add_argument(
        "--scctl",
        action="store_true",
        help="only print the CI allocations on the scctl clusters",
    )
    args = parser.parse_args()
    if args.scctl:
        print(scctl_allocations(), end="")
        sys.exit()
    threshold = os.environ["QUEUE_ALERT_AFTER"]
    if not threshold.isdecimal():
        parser.error("QUEUE_ALERT_AFTER must be a number of seconds")
    state = Path(os.environ["STATE_FILE"])
    if not args.dry_run:
        state.parent.mkdir(parents=True, exist_ok=True)
        state.touch()
    history = state.read_text().splitlines() if state.exists() else []
    table, builds, dlcluster = scan(set(history), int(threshold))
    print(table, end="")
    if not args.dry_run:
        Path("queue-alert.tsv").write_text(table)
        Path("allocations.tsv").write_text(dlcluster)
        history.extend(builds)
        # Jenkins commits this state only after a successful production mail.
        Path("queue-alert.state").write_text("".join(f"{b}\n" for b in history[-1000:]))
