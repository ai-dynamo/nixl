# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The import-time check that the process loaded the libnixl.so the extension was linked with."""

from __future__ import annotations

import importlib
import os
import struct
import tempfile
import unittest
from unittest import mock

import nixl

_BACKEND = getattr(nixl, "_pkg").__name__
# The module of the installed backend package (the one the import runs).
_nixl_check = importlib.import_module(f"{_BACKEND}.ssd_pooling._nixl_check")


def elf_with_build_id(build_id: bytes) -> bytes:
    """A minimal little-endian ELF64 file with one PT_NOTE segment holding a GNU build id."""
    note = struct.pack("<III", 4, len(build_id), 3) + b"GNU\0" + build_id
    note += b"\0" * (-len(build_id) % 4)
    phoff = 64
    note_offset = phoff + 56
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", header, 32, phoff)  # e_phoff
    struct.pack_into("<H", header, 54, 56)  # e_phentsize
    struct.pack_into("<H", header, 56, 1)  # e_phnum
    phdr = struct.pack("<IIQQQQQQ", 4, 4, note_offset, 0, 0, len(note), len(note), 4)
    return bytes(header) + phdr + note


class ElfBuildIdTest(unittest.TestCase):
    def write(self, content: bytes) -> str:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = os.path.join(directory.name, "lib.so")
        with open(path, "wb") as f:
            f.write(content)
        return path

    def test_reads_the_gnu_build_id(self) -> None:
        build_id = bytes(range(20))
        path = self.write(elf_with_build_id(build_id))
        self.assertEqual(_nixl_check.elf_build_id(path), build_id.hex())

    def test_files_without_a_build_id_give_none(self) -> None:
        self.assertIsNone(_nixl_check.elf_build_id(self.write(b"not an elf file" * 8)))
        self.assertIsNone(_nixl_check.elf_build_id(self.write(b"")))
        self.assertIsNone(_nixl_check.elf_build_id("/nonexistent/libnixl.so"))

    def test_finds_libnixl_among_the_mappings(self) -> None:
        maps = self.write(
            b"7f00-7f01 r-xp 00000000 08:01 1 /x/libnixl_common.so\n"
            b"7f02-7f03 r-xp 00000000 08:01 2 /x/.nixl_cu13.mesonpy.libs/libnixl.so\n"
            b"7f04-7f05 r-xp 00000000 08:01 3 /y/libnixl_build.so\n"
        )
        self.assertEqual(
            _nixl_check.loaded_libnixl(maps), "/x/.nixl_cu13.mesonpy.libs/libnixl.so"
        )
        self.assertIsNone(_nixl_check.loaded_libnixl("/nonexistent/maps"))


class VerifyNixlTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.lib = os.path.join(directory.name, "libnixl.so")
        with open(self.lib, "wb") as f:
            f.write(elf_with_build_id(b"\x01" * 20))
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(_nixl_check.ALLOW_MISMATCH_ENV, None)

    def test_same_build_passes(self) -> None:
        self.assertIsNone(_nixl_check.verify_nixl("01" * 20, lambda: self.lib))

    def test_different_build_is_an_import_error_naming_the_library(self) -> None:
        with self.assertRaises(ImportError) as raised:
            _nixl_check.verify_nixl("02" * 20, lambda: self.lib)
        self.assertIn(self.lib, str(raised.exception))
        self.assertIn(_nixl_check.ALLOW_MISMATCH_ENV, str(raised.exception))

    def test_override_turns_the_error_into_a_warning_text(self) -> None:
        os.environ[_nixl_check.ALLOW_MISMATCH_ENV] = "1"
        message = _nixl_check.verify_nixl("02" * 20, lambda: self.lib)
        self.assertIsNotNone(message)
        self.assertIn("different NIXL builds", message or "")

    def test_nothing_to_compare_passes(self) -> None:
        self.assertIsNone(_nixl_check.verify_nixl(None, lambda: self.lib))
        self.assertIsNone(_nixl_check.verify_nixl("", lambda: self.lib))
        self.assertIsNone(_nixl_check.verify_nixl("02" * 20, lambda: None))
        self.assertIsNone(
            _nixl_check.verify_nixl("02" * 20, lambda: "/nonexistent/libnixl.so")
        )


class LinkedExtensionTest(unittest.TestCase):
    def test_the_installed_package_matches_its_libnixl(self) -> None:
        """Importing the package ran the check; the recorded id is the one of the loaded library."""
        from nixl import ssd_pooling  # noqa: F401

        native = importlib.import_module(f"{_BACKEND}.ssd_pooling._native")
        expected = native.nixl_build_id()
        path = _nixl_check.loaded_libnixl()
        self.assertIsNotNone(path)
        if expected is not None:
            self.assertEqual(_nixl_check.elf_build_id(path or ""), expected)


if __name__ == "__main__":
    unittest.main()
