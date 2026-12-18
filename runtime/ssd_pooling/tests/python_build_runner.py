# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run Python test modules against the installed `nixl.ssd_pooling`.

Usage: python_build_runner.py <test module>...
Skipped tests fail the run: the build under test must provide what they need.
"""

import os
import sys
import unittest
from pathlib import Path


def main() -> int:
    modules = sys.argv[1:]
    os.environ["NIXL_SSD_POOLING_ISOLATED_TESTS"] = "1"
    sys.path[:0] = [str(Path(__file__).parent)]
    suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
