# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests of benchmark/common/remote.sh: dry-run command generation and a local direct run."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
REMOTE = os.path.join(HERE, "..", "remote.sh")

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


def run_bash(script: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
    full = dict(os.environ)
    full.update(env)
    return subprocess.run(
        ["bash", "-c", f"set -euo pipefail\n. {REMOTE}\n{script}"],
        env=full,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
        timeout=60,
    )


class DryRun(unittest.TestCase):
    ENV = {
        "RM_PREFIX": "nixl_ssd_pooling-rm-test",
        "RM_WORKDIR": "/tmp/nixl_ssd_pooling-rm-test-7",
        "RM_RUN_ID": "7",
        "RM_IMAGE": "example.org/img:tag",
        "RM_DRY_RUN": "1",
        "RM_LABELS": "nixl_ssd_pooling-rm-test.job=12",
    }

    def test_docker_run_command(self) -> None:
        r = run_bash(
            "rm_init\nRM_MOUNTS=(-v /s1:/s1 -v /s2:/s2)\n"
            "rm_start_container fake-host a\n",
            self.ENV,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        line = next(
            ln
            for ln in r.stderr.splitlines()
            if ln.startswith("docker run on fake-host:")
        )
        for flag in REQUIRED_FLAGS + [
            "docker run -d --name nixl_ssd_pooling-rm-test-7-a",
            "--label nixl_ssd_pooling-rm-test=1",
            "--label nixl_ssd_pooling-rm-test.run=7",
            "--label nixl_ssd_pooling-rm-test.job=12",
            "--init",
            "-v /s1:/s1 -v /s2:/s2",
            "-v /tmp/nixl_ssd_pooling-rm-test-7:/tmp/nixl_ssd_pooling-rm-test-7",
            "--entrypoint sleep example.org/img:tag infinity",
        ]:
            self.assertIn(flag, line)
        self.assertIn("via: ssh -o BatchMode=yes", r.stderr)

    def test_custom_run_args_keep_init(self) -> None:
        env = dict(self.ENV, RM_DOCKER_RUN_ARGS="--network=host")
        r = run_bash("rm_init\nrm_start_container h b\n", env)
        line = next(
            ln for ln in r.stderr.splitlines() if ln.startswith("docker run on")
        )
        self.assertIn("--init", line)
        self.assertIn("--network=host", line)
        self.assertNotIn("--gpus", line)

    def test_stale_and_stage(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            r = run_bash(
                f"rm_init\nrm_remove_stale h1\n: > {d}/f; rm_mktar {d} {d}.tar\n"
                f"rm_stage h1 {d}.tar\nrm_teardown\n",
                self.ENV,
            )
            os.unlink(d + ".tar")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("--filter label=nixl_ssd_pooling-rm-test=1", r.stderr)
        self.assertIn("--filter name=^/nixl_ssd_pooling-rm-test-", r.stderr)
        self.assertIn("/tmp/nixl_ssd_pooling-rm-test-*", r.stderr)
        self.assertIn("tar -C /tmp/nixl_ssd_pooling-rm-test-7 -xf -", r.stderr)
        self.assertIn("rm -rf /tmp/nixl_ssd_pooling-rm-test-7", r.stderr)

    def test_validation(self) -> None:
        for override in (
            {"RM_PREFIX": "short"},
            {"RM_PREFIX": "bad prefix!"},
            {"RM_WORKDIR": "/tmp/other-dir"},
            {"RM_EXEC": "kubernetes"},
            {"RM_IMAGE": ""},
        ):
            r = run_bash("rm_init", dict(self.ENV, **override))
            self.assertEqual(r.returncode, 1, override)
            self.assertTrue(r.stderr.strip(), override)


class LocalDirect(unittest.TestCase):
    def test_stage_run_cleanup(self) -> None:
        prefix = f"nixl_ssd_pooling-rmtest{os.getpid()}"
        workdir = f"/tmp/{prefix}-run1"
        stale = f"/tmp/{prefix}-old"
        env = {
            "RM_PREFIX": prefix,
            "RM_WORKDIR": workdir,
            "RM_RUN_ID": "run1",
            "RM_EXEC": "direct",
        }
        os.makedirs(stale, exist_ok=True)
        with tempfile.TemporaryDirectory() as d:
            with open(d + "/hello.txt", "w") as f:
                f.write("payload\n")
            script = (
                "rm_init\nrm_install_trap\n"
                "rm_remove_stale localhost\n"
                f"rm_mktar {d} {d}.tar\nrm_stage localhost {d}.tar\n"
                f'rm_in localhost x "cd {workdir} && cat hello.txt && ls -d out"\n'
                f"test -d {workdir}\n"
                "exit 3\n"
            )
            r = run_bash(script, env)
            os.unlink(d + ".tar")
        self.assertEqual(r.returncode, 3, r.stderr)  # the exit code survives the trap
        self.assertIn("payload", r.stdout)
        self.assertFalse(os.path.exists(stale), "stale dir not removed")
        self.assertFalse(os.path.exists(workdir), "work dir not removed by the trap")


if __name__ == "__main__":
    unittest.main()
