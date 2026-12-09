# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The real-service fixture accepts wheel and in-tree NIXL libraries."""

from types import SimpleNamespace

import pytest

from . import two_node
from ._nixl_runtime import _has_nixl_library


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/opt/lib/libnixl_capi.so", True),
        ("/opt/lib/libnixl_capi.so.1.5", True),
        ("/opt/local build/libnixl.so", True),
        ("/opt/lib/libnixl.so.1", True),
        ("/opt/lib/libnixl.so.1.5.0 (deleted)", True),
        ("/opt/libnixl.so/libunrelated.so", False),
        ("/opt/lib/notlibnixl_capi.so", False),
        ("/opt/lib/libnixl_capi.so.backup", False),
        ("/opt/lib/libnixl_build.so", False),
        ("[anon:libnixl.so]", False),
    ],
)
def test_nixl_mapping_requires_a_native_library_basename(path, expected):
    maps = (
        "00001000-00002000 rw-p 00000000 00:00 0\n"
        f"00003000-00004000 r-xp 00000000 08:01 42 {path}\n"
    )
    assert _has_nixl_library(maps) is expected


def test_two_node_accepts_in_tree_nixl(tmp_path, monkeypatch):
    maps = tmp_path / "maps"
    maps.write_text(
        "00001000-00002000 r-xp 00000000 08:01 42 /opt/lib/libnixl.so.1.5\n"
        "00002000-00003000 r-xp 00000000 08:01 43 /opt/lib/libucp.so.0\n"
    )
    monkeypatch.setattr(two_node, "Path", lambda _: maps)
    child = SimpleNamespace(pid=42, poll=lambda: None, returncode=None)
    socket = SimpleNamespace(is_socket=lambda: True)

    two_node.verify_client(child, socket)
