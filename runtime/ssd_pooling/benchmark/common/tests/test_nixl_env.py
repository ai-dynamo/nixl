# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nixl_env: which NIXL the benchmark processes load, on fake site-packages / NIXL trees."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nixl_env  # noqa: E402


def make_site(root: Path, variants: tuple[str, ...] = ("cu13",)) -> Path:
    """site-packages with the nixl package and one library directory per CUDA variant."""
    site = root / "site-packages"
    (site / "nixl").mkdir(parents=True)
    (site / "nixl" / "__init__.py").write_text("")
    for variant in variants:
        libs = site / f".nixl_{variant}.mesonpy.libs"
        (libs / "plugins").mkdir(parents=True)
        (libs / "libnixl.so").write_text("")
    return site


class NixlEnvTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.image = self.root / "nixl-install"
        (self.image / "lib" / "x86_64-linux-gnu" / "plugins").mkdir(parents=True)
        self.image_env = {
            "LD_LIBRARY_PATH": f"{self.image}/lib/x86_64-linux-gnu:{self.image}/lib:/usr/local/nvidia/lib",
            "NIXL_PLUGIN_DIR": f"{self.image}/lib/x86_64-linux-gnu/plugins",
        }

    def env(self, source: str, site: Path | None) -> dict[str, str]:
        sys_path = [str(site)] if site else []
        with mock.patch.object(sys, "path", sys_path):
            with mock.patch.dict(os.environ, {}, clear=True):
                return nixl_env.bench_env(
                    {**self.image_env, "NIXL_SOURCE": source},
                    str(self.image),
                    "x86_64-linux-gnu",
                )

    def test_pip_wheel_replaces_the_image_build(self) -> None:
        site = make_site(self.root)
        env = self.env("pip", site)
        libs = str(site / ".nixl_cu13.mesonpy.libs")
        parts = env["LD_LIBRARY_PATH"].split(":")
        self.assertEqual(parts[0], libs)
        self.assertFalse(any(p.startswith(str(self.image)) for p in parts))
        self.assertIn("/usr/local/nvidia/lib", parts)  # unrelated entries stay
        self.assertNotIn("NIXL_PLUGIN_DIR", env)

    def test_newest_cuda_variant_wins(self) -> None:
        site = make_site(self.root, ("cu12", "cu13"))
        env = self.env("pip", site)
        self.assertEqual(
            env["LD_LIBRARY_PATH"].split(":")[0], str(site / ".nixl_cu13.mesonpy.libs")
        )

    def test_pip_without_the_wheel_is_an_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "no nixl wheel"):
            self.env("pip", None)

    def test_auto_falls_back_to_the_image_without_the_wheel(self) -> None:
        env = self.env("auto", None)
        self.assertTrue(
            env["LD_LIBRARY_PATH"].startswith(f"{self.image}/lib/x86_64-linux-gnu")
        )
        self.assertEqual(env["NIXL_PLUGIN_DIR"], self.image_env["NIXL_PLUGIN_DIR"])

    def test_auto_uses_the_wheel_when_installed(self) -> None:
        site = make_site(self.root)
        env = self.env("auto", site)
        self.assertEqual(
            env["LD_LIBRARY_PATH"].split(":")[0], str(site / ".nixl_cu13.mesonpy.libs")
        )

    def test_image_ignores_an_installed_wheel(self) -> None:
        env = self.env("image", make_site(self.root))
        self.assertTrue(
            env["LD_LIBRARY_PATH"].startswith(f"{self.image}/lib/x86_64-linux-gnu")
        )

    def test_unknown_source_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.env("both", None)


if __name__ == "__main__":
    unittest.main()
