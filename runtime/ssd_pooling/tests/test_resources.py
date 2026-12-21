# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Closing an Agent that registered memory releases its fds and threads (UCX contexts)."""

import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPT = textwrap.dedent(
    """
    import ctypes, os, sys
    from pathlib import Path
    from nixl.ssd_pooling import Agent

    P = ctypes.create_string_buffer(8192)

    def cycle():
        a = Agent({"name": "r"})
        a.register_memory([(ctypes.addressof(P), 4096, 0)])
        a.close("CLEAN")

    def counts():
        return len(os.listdir("/proc/self/fd")), len(os.listdir("/proc/self/task"))

    for _ in range(2):
        cycle()
    fds, threads = counts()
    for _ in range(5):
        cycle()
    Path(sys.argv[1]).write_text(" ".join(map(str, (fds, threads, *counts()))))
    """
)


@unittest.skipUnless(sys.platform == "linux", "needs /proc")
class ResourceRelease(unittest.TestCase):
    def test_close_after_register_memory_releases_fds_and_threads(self) -> None:
        # A subprocess keeps the measurement free of other tests' state.
        # Keep the measurement out of the native library's log streams.
        with tempfile.TemporaryDirectory() as directory:
            measurement = Path(directory) / "counts"
            out = subprocess.run(
                [sys.executable, "-c", SCRIPT, str(measurement)],
                capture_output=True,
                text=True,
                timeout=120,
            )
            self.assertEqual(out.returncode, 0, out.stderr)
            fds0, thr0, fds1, thr1 = map(int, measurement.read_text().split())
        self.assertLessEqual(fds1, fds0 + 4, f"fd leak: {fds0} -> {fds1}")
        self.assertLessEqual(thr1, thr0 + 1, f"thread leak: {thr0} -> {thr1}")


if __name__ == "__main__":
    unittest.main()
