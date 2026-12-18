# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check at import that the process uses the libnixl.so this package was linked against.

The native module records the GNU build id of the libnixl.so it was linked with
(``_native.nixl_build_id()``). A runpath does not decide which libnixl.so a process loads:
``LD_LIBRARY_PATH``, a libnixl.so that is already loaded (another NIXL install imported first)
or a differing install win over it. This module reads the build id of the libnixl.so that is
mapped into the process and refuses to continue if it differs.

The module has no package-relative imports: tools/add_ssd_pooling.py imports it by path.
"""

from __future__ import annotations

import os
import struct
from collections.abc import Iterator
from typing import Callable

#: Set to a non-empty value to only warn about a mismatch.
ALLOW_MISMATCH_ENV = "NIXL_SSD_POOLING_ALLOW_NIXL_MISMATCH"

_PT_NOTE = 4
_NT_GNU_BUILD_ID = 3


def _notes(data: bytes) -> Iterator[tuple[bytes, int, bytes]]:
    """(name, type, descriptor) of the notes in one note segment."""
    pos = 0
    while pos + 12 <= len(data):
        name_size, desc_size, note_type = struct.unpack_from("<III", data, pos)
        pos += 12
        name = data[pos : pos + name_size].rstrip(b"\0")
        pos += (name_size + 3) & ~3
        desc = data[pos : pos + desc_size]
        pos += (desc_size + 3) & ~3
        yield name, note_type, desc


def elf_build_id(path: str | os.PathLike[str]) -> str | None:
    """The GNU build id (hex) of a little-endian 64-bit ELF file, or None."""
    try:
        with open(path, "rb") as f:
            header = f.read(64)
            if (
                len(header) < 64
                or header[:4] != b"\x7fELF"
                or header[4:6] != b"\x02\x01"
            ):
                return None
            phoff, phentsize, phnum = (
                struct.unpack_from("<Q", header, 32)[0],
                struct.unpack_from("<H", header, 54)[0],
                struct.unpack_from("<H", header, 56)[0],
            )
            for index in range(phnum):
                f.seek(phoff + index * phentsize)
                entry = f.read(56)
                p_type, _flags, p_offset, _vaddr, _paddr, p_filesz = struct.unpack_from(
                    "<IIQQQQ", entry
                )
                if p_type != _PT_NOTE:
                    continue
                f.seek(p_offset)
                for name, note_type, desc in _notes(f.read(p_filesz)):
                    if name == b"GNU" and note_type == _NT_GNU_BUILD_ID:
                        return desc.hex()
    except (OSError, struct.error):
        return None
    return None


def loaded_libnixl(maps: str = "/proc/self/maps") -> str | None:
    """Path of the libnixl.so mapped into this process, or None (not found or not Linux)."""
    try:
        with open(maps, encoding="utf-8", errors="replace") as f:
            for line in f:
                fields = line.split(None, 5)
                if len(fields) < 6:
                    continue
                path = fields[5].rstrip("\n")
                name = os.path.basename(path)
                if name == "libnixl.so" or name.startswith("libnixl.so."):
                    return path
    except OSError:
        return None
    return None


def verify_nixl(
    expected: str | None,
    loaded: Callable[[], str | None] = loaded_libnixl,
) -> str | None:
    """Raise ImportError if the loaded libnixl.so is not the one linked against.

    Returns a warning text instead if ``NIXL_SSD_POOLING_ALLOW_NIXL_MISMATCH`` is set, and None
    if the libraries match or the check cannot be made (no build id recorded, libnixl.so not
    found or without a build id).
    """
    if not expected:
        return None
    path = loaded()
    if path is None:
        return None
    actual = elf_build_id(path)
    if actual is None or actual == expected:
        return None
    message = (
        f"nixl.ssd_pooling was linked against a libnixl.so with build id {expected}, but this "
        f"process loaded {path} (build id {actual}). The two come from different NIXL builds: "
        "check LD_LIBRARY_PATH, and that no other NIXL was imported first."
    )
    if os.environ.get(ALLOW_MISMATCH_ENV):
        return message
    raise ImportError(f"{message} Set {ALLOW_MISMATCH_ENV}=1 to continue anyway.")
