# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""run_two_host.sh in dry-run mode for two fake hosts: validates the generated commands."""

from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "run_two_host.sh")

REQUIRED_FLAGS = [
    "--gpus all",
    "--shm-size=10gb",
    "--network=host",
    "--device=/dev/infiniband",
    "--ulimit memlock=-1:-1",
    "--cap-add=IPC_LOCK",
    "--cap-add=NET_ADMIN",
    "--security-opt seccomp=unconfined",
]


def dry_run(*args: str, **env: str) -> subprocess.CompletedProcess[str]:
    full = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(
            ("PERF_", "HOST_", "OTEL_", "NIXL_SSD_POOLING_TRACE_DETAIL")
        )
    }
    full.update(env)
    with tempfile.TemporaryDirectory() as out:
        full.setdefault("PERF_OUT", out)
        full.setdefault("PERF_IMAGE", "reg.example/default:1")
        full["PERF_DRY_RUN"] = "1"
        return subprocess.run(
            ["bash", SCRIPT, *args],
            env=full,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=120,
        )


class DryRun(unittest.TestCase):
    def test_telemetry_is_forwarded_only_when_set(self) -> None:
        quiet = dry_run(HOST_A="fake-a", HOST_B="fake-b")
        self.assertEqual(quiet.returncode, 0, quiet.stderr)
        self.assertNotIn("OTEL_", quiet.stderr)
        self.assertNotIn("NIXL_SSD_POOLING_TRACE_DETAIL", quiet.stderr)
        traced = dry_run(
            HOST_A="fake-a",
            HOST_B="fake-b",
            OTEL_EXPORTER_OTLP_ENDPOINT="http://collector:4318",
            OTEL_RESOURCE_ATTRIBUTES="team=nixl_ssd_pooling",
            NIXL_SSD_POOLING_TRACE_DETAIL="chunk",
        )
        self.assertEqual(traced.returncode, 0, traced.stderr)
        for host in ("fake-a", "fake-b"):
            line = next(
                ln
                for ln in traced.stderr.splitlines()
                if ln.startswith(f"[dry-run] {host}: docker exec")
                and "node.py" in ln
                and "OTEL_EXPORTER_OTLP_ENDPOINT" in ln
            )
            for setting in (
                "OTEL_EXPORTER_OTLP_ENDPOINT=http://collector:4318",
                "OTEL_RESOURCE_ATTRIBUTES=team=nixl_ssd_pooling",
                "NIXL_SSD_POOLING_TRACE_DETAIL=chunk",
            ):
                self.assertIn(setting, line)

    def test_two_fake_hosts(self) -> None:
        r = dry_run(HOST_A="fake-a", HOST_B="fake-b", PERF_RUN_ID="42")
        self.assertEqual(r.returncode, 0, r.stderr)
        runs = [ln for ln in r.stderr.splitlines() if ln.startswith("docker run on ")]
        self.assertEqual(len(runs), 2, runs)
        for host, side, line in (("fake-a", "a", runs[0]), ("fake-b", "b", runs[1])):
            self.assertTrue(
                line.startswith(f"docker run on {host}: docker run -d "), line
            )
            for flag in REQUIRED_FLAGS + [
                f"--name nixl_ssd_pooling-perf-42-{side}",
                "--label nixl_ssd_pooling-perf=1",
                "--label nixl_ssd_pooling-perf.run=42",
                "--init",
                "-v /mnt/nvme0:/mnt/nvme0 -v /mnt/nvme1:/mnt/nvme1 -v /mnt/nvme2:/mnt/nvme2",
                "-v /tmp/nixl_ssd_pooling-perf-42:/tmp/nixl_ssd_pooling-perf-42",
                "--entrypoint sleep",
                " infinity",
            ]:
                self.assertIn(flag, line)
        err = r.stderr
        # every step is addressed to the right host over ssh
        for host in ("fake-a", "fake-b"):
            self.assertIn("via: ssh -o BatchMode=yes", err)
            self.assertIn(f"[dry-run] {host}: docker version", err)
            self.assertIn("tar -C /tmp/nixl_ssd_pooling-perf-42 -xf -'", err)
        self.assertIn(
            "[dry-run] fake-a: docker exec -i nixl_ssd_pooling-perf-42-a bash -c",
            err,
        )
        self.assertIn(
            "[dry-run] fake-b: docker exec -i nixl_ssd_pooling-perf-42-b bash -c",
            err,
        )
        # the serve starts on A (detached), the requester modes run on B against A
        serve = [ln for ln in err.splitlines() if "node.py bench --mode serve" in ln]
        self.assertEqual(len(serve), 1)
        self.assertTrue(serve[0].startswith("[dry-run] fake-a:"))
        self.assertIn("--detach", serve[0])
        for mode in ("local", "remote", "mixed"):
            lines = [
                ln for ln in err.splitlines() if f"node.py bench --mode {mode} " in ln
            ]
            self.assertEqual(len(lines), 1, mode)
            self.assertTrue(lines[0].startswith("[dry-run] fake-b:"), mode)
        self.assertIn("node.py bench-stop --tag serve", err)
        # staged payload paths of the moved files
        self.assertIn("/bench_load.py", err)
        # stale cleanup, then the exit cleanup (containers + payload)
        self.assertIn("--filter label=nixl_ssd_pooling-perf=1", err)
        self.assertIn("docker rm -f nixl_ssd_pooling-perf-42-a", err)
        self.assertIn("docker rm -f nixl_ssd_pooling-perf-42-b", err)
        self.assertRegex(err, r"fake-a: rm -rf /tmp/nixl_ssd_pooling-perf-42\b")
        self.assertNotIn("Traceback", err)

    def test_custom_prefix_and_args(self) -> None:
        r = dry_run(
            HOST_A="x",
            HOST_B="y",
            PERF_PREFIX="my-bench-prefix",
            PERF_STORAGE="/data1",
            PERF_DOCKER_RUN_ARGS="--network=host --gpus all",
            PERF_IMAGE="reg.example/img:1",
            PERF_RUN_ID="9",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        line = next(
            ln for ln in r.stderr.splitlines() if ln.startswith("docker run on x:")
        )
        self.assertIn("--name my-bench-prefix-9-a", line)
        self.assertIn("--label my-bench-prefix=1", line)
        self.assertIn("-v /data1:/data1", line)
        self.assertNotIn("/mnt/nvme0", line)
        self.assertNotIn("--shm-size", line)  # exactly the user's arguments (+ --init)
        self.assertIn("--init", line)
        self.assertTrue(re.search(r"reg\.example/img:1 infinity$", line), line)

    def test_requires_hosts_and_valid_prefix(self) -> None:
        r = dry_run(HOST_A="x")
        self.assertEqual(r.returncode, 1)
        self.assertIn("HOST_B", r.stderr)
        r = dry_run(HOST_A="x", HOST_B="y", PERF_PREFIX="abc")
        self.assertEqual(r.returncode, 1)
        self.assertIn("prefix", r.stderr)

    def test_local_mode_runs_both_roles_on_this_host_without_baselines(self) -> None:
        r = dry_run("--local")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("A(owner)=localhost B(requester)=localhost exec=direct", r.stdout)
        self.assertNotIn("ssh -o", r.stderr)  # no ssh, no docker
        self.assertNotIn("docker run", r.stderr)
        for baseline in (" discover ", " fio ", " ib "):
            self.assertNotIn("node.py" + baseline, r.stderr)
        self.assertIn("--ctrl 127.0.0.1", r.stderr)
        self.assertIn("--no-direct-io", r.stderr)
        self.assertIn("--object-size 1MiB", r.stderr)
        self.assertIn("--http-port 18080", r.stderr)  # owner
        self.assertIn("--http-port 18081", r.stderr)  # requester: another port
        self.assertIn("--peer-url http://127.0.0.1:18080", r.stderr)

    def test_local_mode_can_be_tuned_and_forwards_ucx_tls(self) -> None:
        r = dry_run(
            "--local",
            PERF_OBJECTS="4",
            PERF_UCX_TLS="tcp,shm,cuda_copy",
            PERF_BENCH_ARGS="--seed 7",
            PERF_DIRECT_IO="1",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--objects 4", r.stderr)
        self.assertIn("UCX_TLS=tcp", r.stderr)  # (the commas are shell-quoted)
        self.assertIn("cuda_copy", r.stderr)
        self.assertIn("-- --seed 7", r.stderr)
        self.assertNotIn("--no-direct-io", r.stderr)

    def test_unknown_argument_is_rejected(self) -> None:
        r = dry_run("--bogus", HOST_A="x", HOST_B="y")
        self.assertEqual(r.returncode, 2)
        self.assertIn("unknown argument", r.stderr)


if __name__ == "__main__":
    unittest.main()
