# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the matrix's download step against a local wheel repository."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
META = "nixl-1.6.0-py3-none-any.whl"


def binary(arch, python="cp312", manylinux="2_28", cuda="cu13"):
    return f"nixl_{cuda}-1.6.0-{python}-{python}-manylinux_{manylinux}_{arch}.whl"


@pytest.fixture
def wheel_repo(tmp_path):
    # Build #551 published package version 1.6.0 under release/1.7.0/551.
    folder = tmp_path / "release/1.7.0/551"
    folder.mkdir(parents=True)
    wheels = [{"name": META, "kind": "meta"}]
    wheels.extend(
        {"name": name, "kind": "binary"}
        for arch in ("x86_64", "aarch64")
        for name in (
            binary(arch),
            binary(arch, python="cp311"),
            binary(arch, manylinux="2_34"),
            binary(arch, cuda="cu12"),
        )
    )
    manifest = {"schema_version": 2, "complete": True, "wheels": wheels}
    (folder / "build-manifest.json").write_text(json.dumps(manifest))
    for wheel in wheels:
        (folder / wheel["name"]).write_text(wheel["name"])
    return folder, manifest


def run_download(tmp_path, arch):
    config = yaml.safe_load(
        (ROOT / ".ci/jenkins/lib/build-llm-container-matrix.yaml").read_text()
    )
    step = next(s["run"] for s in config["steps"] if s["name"] == "Download Wheels")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    # Replace only the container boundary: execute the real selector with host
    # Python. curl reads real files from file://, including missing-file failures.
    podman = bin_dir / "podman"
    podman.write_text(
        '#!/bin/bash\nset -eu\nwhile [[ "$1" != python3 ]]; do shift; done\n'
        'shift\nexec "$TEST_PYTHON" "$@"\n'
    )
    podman.chmod(0o755)
    return subprocess.run(
        ["bash", "-c", step],
        cwd=ROOT,
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "TEST_PYTHON": sys.executable,
            "WORKSPACE": str(ROOT),
            "WHEELS_ARTIFACTORY_URL": tmp_path.as_uri(),
            "WHEELS_DIR": str(tmp_path / "downloaded"),
            "NIXL_VERSION": "1.7.0",
            "WHEEL_BUILD_ID": "551",
            "PYTHON_TAG": "cp312",
            "MANYLINUX_TAG": "2_28",
            "CI_PYTHON_IMAGE": config["env"].get("CI_PYTHON_IMAGE", ""),
            "arch": arch,
            "ARTIFACTORY_USERNAME": "test",
            "ARTIFACTORY_PASSWORD": "test",
        },
        capture_output=True,
        text=True,
        timeout=20,
    )


@pytest.mark.parametrize("arch", ["x86_64", "aarch64"])
@pytest.mark.parametrize("schema", [1, 2])
def test_release_directory_version_differs_from_wheel_version(
    tmp_path, wheel_repo, arch, schema
):
    folder, manifest = wheel_repo
    manifest["schema_version"] = schema
    (folder / "build-manifest.json").write_text(json.dumps(manifest))
    result = run_download(tmp_path, arch)
    assert result.returncode == 0, result.stdout + result.stderr
    files = list((tmp_path / "downloaded" / arch).iterdir())
    assert {p.name for p in files} == {META, binary(arch)}
    assert all(p.read_text() == p.name for p in files)


@pytest.mark.parametrize(
    "problem, error",
    [
        ("absent", "build-manifest.json"),
        ("invalid_json", "Invalid build-manifest.json"),
        ("incomplete", "incomplete"),
        ("schema", "unsupported build manifest schema"),
        ("missing_meta", "exactly one meta wheel"),
        ("missing_binary", "exactly one binary wheel"),
        ("duplicate_meta", "found 2"),
        ("duplicate_binary", "found 2"),
        ("unsafe_name", "exactly one binary wheel"),
    ],
)
def test_bad_manifest_stops_before_wheel_download(tmp_path, wheel_repo, problem, error):
    folder, manifest = wheel_repo
    wheels = manifest["wheels"]
    selected = next(w for w in wheels if w["name"] == binary("x86_64"))
    if problem == "incomplete":
        manifest["complete"] = False
    elif problem == "schema":
        manifest["schema_version"] = 999
    elif problem == "missing_meta":
        wheels.remove(wheels[0])
    elif problem == "missing_binary":
        wheels.remove(selected)
    elif problem == "duplicate_meta":
        wheels.append({"name": META.replace("1.6.0", "1.7.0"), "kind": "meta"})
    elif problem == "duplicate_binary":
        wheels.append(
            {"name": selected["name"].replace("1.6.0", "1.7.0"), "kind": "binary"}
        )
    elif problem == "unsafe_name":
        selected["name"] = "../" + selected["name"]
    manifest_path = folder / "build-manifest.json"
    manifest_path.write_text(json.dumps(manifest))
    if problem == "absent":
        manifest_path.unlink()
    elif problem == "invalid_json":
        manifest_path.write_text("not JSON")

    result = run_download(tmp_path, "x86_64")
    assert result.returncode != 0
    assert error in result.stderr
    assert not list((tmp_path / "downloaded/x86_64").iterdir())


def test_missing_wheel_fails_download(tmp_path, wheel_repo):
    folder, _ = wheel_repo
    (folder / binary("x86_64")).unlink()
    result = run_download(tmp_path, "x86_64")
    assert result.returncode != 0
    assert binary("x86_64") in result.stderr
