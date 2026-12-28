# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execute the complete public guide against an actual Store deployment."""

import re
from pathlib import Path


def test_public_guide_example_real_store(real_store, monkeypatch):
    monkeypatch.setenv("NIXL_STORE_SOCKET", real_store)
    guide = Path(__file__).resolve().parents[2] / "docs/python-bindings.md"
    examples = re.findall(r"```python\n(.*?)```", guide.read_text(), flags=re.DOTALL)
    assert examples, "the public guide must contain an executable example"
    for example in examples:
        exec(compile(example, str(guide), "exec"), {})
