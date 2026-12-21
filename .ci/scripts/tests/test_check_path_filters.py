# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the --components mode of check_path_filters.py."""

import io
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import check_path_filters as cpf  # noqa: E402

CONFIG = str(SCRIPTS.parent / "path-filters.yaml")


@pytest.fixture(scope="module")
def compiled():
    return cpf.load_components(CONFIG)


def test_docs_only(compiled):
    assert cpf.component_set(["docs/nixl.md"], compiled) == ["docs"]


def test_code_collapses_to_all(compiled):
    assert cpf.component_set(["docs/a.md", "src/core/x.cpp"], compiled) == ["all"]


def test_unmatched_is_all(compiled):
    assert cpf.component_set(["brand_new_top_dir/x"], compiled) == ["all"]


def test_ci_and_docs_union(compiled):
    paths = [".github/workflows/x.yml", "docs/a.md"]
    assert cpf.component_set(paths, compiled) == ["ci", "docs"]


def test_readme_root_is_all(compiled):
    assert cpf.component_set(["README.md"], compiled) == ["all"]


def test_rename_from_docs_into_code_is_all(compiled):
    assert cpf.component_set(["docs/a.md", "src/a.md"], compiled) == ["all"]


def test_path_with_spaces_and_unicode(compiled):
    assert cpf.component_set(["docs/my file é.md"], compiled) == ["docs"]


def test_cli_stdin(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("docs/a.md\n\n"))
    assert cpf.main(["--config", CONFIG, "--components"]) == 0
    assert json.loads(capsys.readouterr().out) == ["docs"]


def test_cli_args(capsys):
    assert cpf.main(["--config", CONFIG, "--components", "docs/a.md", "src/x.cpp"]) == 0
    assert json.loads(capsys.readouterr().out) == ["all"]


def test_cli_bad_config_exit_2(tmp_path, capsys):
    bad = tmp_path / "bad.yaml"
    bad.write_text("nope: 1\n")
    assert cpf.main(["--config", str(bad), "--components", "docs/a.md"]) == 2


def test_empty_list_is_all(compiled):
    assert cpf.component_set([], compiled) == ["all"]


def test_cli_blank_only_stdin_is_all(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("   \n\n"))
    assert cpf.main(["--config", CONFIG, "--components"]) == 0
    assert json.loads(capsys.readouterr().out) == ["all"]


def test_cli_stdin_keeps_surrounding_spaces(monkeypatch, capsys):
    # " docs/a.txt" is a different (unmatched) path from "docs/a.txt".
    monkeypatch.setattr(sys, "stdin", io.StringIO(" docs/a.txt\n"))
    assert cpf.main(["--config", CONFIG, "--components"]) == 0
    assert json.loads(capsys.readouterr().out) == ["all"]
