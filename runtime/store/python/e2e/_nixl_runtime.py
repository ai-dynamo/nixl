# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that a Store service loaded native NIXL."""

import re
from pathlib import Path

_NIXL_LIBRARY = re.compile(r"libnixl(?:_capi)?\.so(?:\.[0-9]+)*")


def _has_nixl_library(mappings: str) -> bool:
    for line in mappings.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            name = Path(fields[5].removesuffix(" (deleted)")).name
            if _NIXL_LIBRARY.fullmatch(name):
                return True
    return False
