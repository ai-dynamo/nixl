# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read build-manifest.json from stdin and print the two LLM build wheel names."""

import argparse
import json
import re
import sys
from typing import Any


def select_wheels(
    manifest: Any, arch: str, python_tag: str, manylinux_tag: str
) -> list[str]:
    if not isinstance(manifest, dict) or manifest.get("schema_version") not in (1, 2):
        raise ValueError("unsupported build manifest schema (expected 1 or 2)")
    if manifest.get("complete") is not True:
        raise ValueError("build manifest is incomplete")
    wheels = manifest.get("wheels")
    if not isinstance(wheels, list):
        raise ValueError("build manifest must contain a wheels list")

    # Full filename matches also exclude paths, whitespace and URL metacharacters.
    version = r"[A-Za-z0-9._+]+"
    tag = re.escape(python_tag)
    platform = re.escape(f"manylinux_{manylinux_tag}_{arch}")
    patterns = {
        "meta": rf"nixl-{version}-py3-none-any\.whl",
        "binary": rf"nixl_cu13-{version}-{tag}-{tag}-{platform}\.whl",
    }
    selected = []
    for kind, pattern in patterns.items():
        matches = [
            wheel["name"]
            for wheel in wheels
            if isinstance(wheel, dict)
            and wheel.get("kind") == kind
            and isinstance(wheel.get("name"), str)
            and re.fullmatch(pattern, wheel["name"])
        ]
        if len(matches) != 1:
            raise ValueError(
                f"expected exactly one {kind} wheel for "
                f"cu13/{python_tag}/manylinux_{manylinux_tag}_{arch}; "
                f"found {len(matches)}"
            )
        selected.extend(matches)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", required=True)
    parser.add_argument("--python-tag", required=True)
    parser.add_argument("--manylinux-tag", required=True)
    args = parser.parse_args()
    try:
        wheels = select_wheels(
            json.load(sys.stdin), args.arch, args.python_tag, args.manylinux_tag
        )
    except ValueError as exc:
        parser.exit(1, f"Invalid build-manifest.json: {exc}\n")
    print("\n".join(wheels))


if __name__ == "__main__":
    main()
