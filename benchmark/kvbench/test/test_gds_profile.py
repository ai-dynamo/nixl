# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import json
import os
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

KVBENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KVBENCH))

from main import cli  # noqa: E402


@pytest.fixture
def model_args():
    return [
        "--model",
        str(KVBENCH / "examples/model_llama_3_1_8b.yaml"),
        "--model_config",
        str(KVBENCH / "examples/block-tp1-pp1.yaml"),
        "--isl",
        "16",
        "--num_requests",
        "1",
    ]


@pytest.fixture
def benchmark_child(tmp_path, monkeypatch):
    """Exercise real subprocess dispatch without requiring a GPU in CPU CI."""
    capture = tmp_path / "args"
    child = tmp_path / "nixlbench"
    child.write_text(
        "#!/bin/sh\n"
        'printf "%s\\n" "$@" > "$NIXL_TEST_ARGS"\n'
        'case "$NIXL_TEST_RESULT" in\n'
        '  signal) kill -TERM "$$" ;;\n'
        '  *) exit "$NIXL_TEST_RESULT" ;;\n'
        "esac\n"
    )
    child.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("NIXL_TEST_ARGS", str(capture))
    monkeypatch.setenv("NIXL_TEST_RESULT", "0")
    return capture


@pytest.mark.parametrize("backend", ["GDS", "GDS_MT"])
@pytest.mark.parametrize(
    "source,destination,operation,segment",
    [
        ("gpu", None, "WRITE", "VRAM"),
        ("file", None, "READ", "DRAM"),
        ("file", "memory", "READ", "DRAM"),
        ("file", "gpu", "READ", "VRAM"),
    ],
)
@pytest.mark.parametrize("explicit_conflict", [False, True])
def test_gds_plan_and_profile(
    model_args,
    benchmark_child,
    backend,
    source,
    destination,
    operation,
    segment,
    explicit_conflict,
):
    args = model_args + ["--backend", backend, "--source", source]
    if destination is not None:
        args += ["--destination", destination]
    if explicit_conflict:
        args += [
            "--initiator_seg_type",
            "DRAM" if segment == "VRAM" else "VRAM",
            "--target_seg_type",
            "FILE",
            "--op_type",
            "READ" if operation == "WRITE" else "WRITE",
        ]

    runner = CliRunner()
    plan = runner.invoke(cli, ["plan", *args, "--format", "json"])
    assert plan.exit_code == 0, plan.output
    params = json.loads(plan.output)[0]
    assert params["op_type"] == operation
    assert params["initiator_seg_type"] == segment
    assert params["target_seg_type"] == "DRAM"
    assert params["max_block_size"] == 1048576
    assert params["max_batch_size"] == 1

    profile = runner.invoke(cli, ["profile", *args])
    assert profile.exit_code == 0, profile.output
    argv = benchmark_child.read_text().splitlines()
    dispatched = dict(zip(argv[::2], argv[1::2]))
    assert dispatched["--backend"] == backend
    assert dispatched.get("--initiator_seg_type", "DRAM") == segment
    # Default WRITE/DRAM values may be omitted. FILE is native-derived, not
    # accepted by nixlbench's target memory-type parser.
    assert dispatched.get("--target_seg_type", "DRAM") == params["target_seg_type"]
    assert dispatched.get("--op_type", "WRITE") == params["op_type"]
    assert int(dispatched["--max_block_size"]) == params["max_block_size"]

    text = runner.invoke(cli, ["plan", *args])
    assert text.exit_code == 0, text.output
    assert ("--initiator_seg_type VRAM" in text.output) == (segment == "VRAM")
    assert "--target_seg_type FILE" not in text.output


@pytest.mark.parametrize("command", ["plan", "profile"])
@pytest.mark.parametrize("backend", ["GDS", "GDS_MT"])
@pytest.mark.parametrize(
    "options,error",
    [
        (["--source", "memory"], "Invalid source for GDS/GDS_MT: memory"),
        (
            ["--source", "file", "--destination", "file"],
            "Invalid destination for GDS/GDS_MT: file",
        ),
    ],
)
def test_gds_invalid_endpoint(
    model_args, benchmark_child, command, backend, options, error
):
    result = CliRunner().invoke(
        cli, [command, *model_args, "--backend", backend, *options]
    )
    assert result.exit_code != 0
    diagnostic = result.output + str(result.exception)
    assert error in diagnostic
    assert not benchmark_child.exists()


@pytest.mark.parametrize("child_status,expected", [("0", 0), ("7", 7), ("signal", 143)])
def test_profile_child_status(
    model_args, benchmark_child, monkeypatch, child_status, expected
):
    monkeypatch.setenv("NIXL_TEST_RESULT", child_status)
    result = CliRunner().invoke(
        cli, ["profile", *model_args, "--backend", "GDS", "--source", "gpu"]
    )
    assert benchmark_child.exists()
    assert result.exit_code == expected, result.output


def test_profile_missing_executable(model_args, tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    result = CliRunner().invoke(
        cli, ["profile", *model_args, "--backend", "GDS", "--source", "gpu"]
    )
    assert result.exit_code != 0
    assert isinstance(result.exception, FileNotFoundError)


def test_ucx_plan_preserves_memory_mapping(model_args):
    result = CliRunner().invoke(
        cli,
        [
            "plan",
            *model_args,
            "--backend",
            "UCX",
            "--source",
            "gpu",
            "--destination",
            "memory",
            "--format",
            "json",
        ],
    )
    assert result.exit_code == 0, result.output
    params = json.loads(result.output)[0]
    assert params["initiator_seg_type"] == "VRAM"
    assert params["target_seg_type"] == "DRAM"


@pytest.mark.parametrize(
    "options,capacity",
    [
        ([], 1 << 20),
        (["--num_threads", "3"], 3 << 20),
        (["--scheme", "tp", "--tp", "8"], 8 << 20),
        (["--scheme", "tp", "--tp", "8", "--num_threads", "3"], 24 << 20),
        (["--num_threads", "3", "--total_buffer_size", str(6 << 20)], 6 << 20),
    ],
)
def test_buffer_holds_a_batch_per_device_and_thread(
    model_args, benchmark_child, options, capacity
):
    args = model_args + ["--backend", "UCX", "--source", "memory"] + options
    runner = CliRunner()
    plan = runner.invoke(cli, ["plan", *args, "--format", "json"])
    assert plan.exit_code == 0, plan.output
    params = json.loads(plan.output)[0]
    assert params["total_buffer_size"] == capacity

    profile = runner.invoke(cli, ["profile", *args])
    assert profile.exit_code == 0, profile.output
    argv = benchmark_child.read_text().splitlines()
    assert int(argv[argv.index("--total_buffer_size") + 1]) == capacity


@pytest.mark.parametrize("capacity", [1 << 20, (3 << 20) + 1])
def test_invalid_buffer_stops_before_profile(model_args, benchmark_child, capacity):
    result = CliRunner().invoke(
        cli,
        [
            "profile",
            *model_args,
            "--backend",
            "POSIX",
            "--num_threads",
            "3",
            "--total_buffer_size",
            str(capacity),
        ],
    )
    assert isinstance(result.exception, ValueError)
    assert "--total_buffer_size" in str(result.exception)
    assert not benchmark_child.exists()


@pytest.mark.parametrize("mode,capacity", [("SG", 1 << 20), ("MG", 4 << 20)])
def test_storage_buffer_uses_active_devices(model_args, mode, capacity):
    result = CliRunner().invoke(
        cli,
        [
            "plan",
            *model_args,
            "--format",
            "json",
            "--backend",
            "GDS",
            "--source",
            "gpu",
            "--destination",
            "file",
            "--mode",
            mode,
            "--num_initiator_dev",
            "4",
        ],
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)[0]["total_buffer_size"] == capacity


def test_many_to_one_requires_space_for_separate_receiver_regions(model_args):
    args = [
        "plan",
        *model_args,
        "--format",
        "json",
        "--backend",
        "UCX",
        "--source",
        "memory",
        "--scheme",
        "manytoone",
        "--mode",
        "MG",
        "--num_initiator_dev",
        "4",
    ]
    runner = CliRunner()
    for extra in ([], ["--total_buffer_size", str(4 << 20)]):
        result = runner.invoke(cli, args + extra)
        assert result.exit_code != 0
        assert str(16 << 20) in result.output

    result = runner.invoke(cli, args + ["--total_buffer_size", str(16 << 20)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)[0]["total_buffer_size"] == 16 << 20


def test_storage_has_no_many_to_one_receiver(model_args):
    args = [
        "plan",
        *model_args,
        "--format",
        "json",
        "--backend",
        "POSIX",
        "--source",
        "memory",
        "--destination",
        "file",
        "--mode",
        "MG",
        "--num_initiator_dev",
        "4",
        "--scheme",
        "manytoone",
    ]
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)[0]["total_buffer_size"] == 4 << 20
