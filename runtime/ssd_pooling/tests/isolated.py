# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Marks tests that need a process of their own."""

import os
import unittest

# Several Agents with disks in one process crash NIXL's POSIX backend, so these tests run
# one module (or test) per process from tools/run_py_each.sh (python_build_runner.py), not in a discovery run.
isolated_only = unittest.skipUnless(
    os.environ.get("NIXL_SSD_POOLING_ISOLATED_TESTS"),
    "needs its own process: run one per process by tools/run_py_each.sh (python_build_runner.py)",
)
