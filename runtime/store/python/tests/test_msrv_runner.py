# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Execute runner setup against isolated interpreters before expensive builds."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest


def _executable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!{sys.executable}\n{body}")
    path.chmod(0o700)


@pytest.mark.parametrize("version", [(3, 12), (3, 11), (3, 13)])
def test_msrv_runner_checks_dedicated_python_and_preserves_existing_venv(
    tmp_path, version
):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    source = Path(__file__).resolve().parents[2] / "scripts/test-python-msrv.sh"
    runner = repo / "scripts/test-python-msrv.sh"
    shutil.copyfile(source, runner)
    target = repo / "target"
    selected = target / "python312-build-venv/bin/python"
    pip_used, build_used, legacy_used = [
        repo / name for name in ("pip", "build", "legacy")
    ]
    legacy = repo / ".venv/bin/python"
    _executable(
        legacy,
        f"from pathlib import Path\nPath({str(legacy_used)!r}).touch()\nraise SystemExit(91)\n",
    )
    legacy_bytes = legacy.read_bytes()
    _executable(
        selected,
        f"""import sys
import sysconfig
from pathlib import Path
if sys.argv[1] == "-c":
    sys.prefix = str(Path(sys.argv[0]).parents[1])
    sys.version_info = {version!r}
    code = sys.argv[2]
    sys.argv = sys.argv[2:]
    exec(code)
elif sys.argv[1].endswith("verify_wheel.py"):
    pass
else:
    assert sys.argv[1:3] == ["-m", "pip"], sys.argv
    Path({str(pip_used)!r}).touch()
""",
    )
    commands = repo / "commands"
    _executable(commands / "rustc", "pass\n")
    _executable(
        commands / "cargo",
        f"""import os, sys
from pathlib import Path
if sys.argv[1] == "build":
    assert os.environ.get("PYO3_PYTHON") == {str(selected)!r}
    Path({str(build_used)!r}).touch()
    raise SystemExit(75)
assert sys.argv[1:] == ["--version"], sys.argv
""",
    )
    result = subprocess.run(
        ["bash", str(runner)],
        env=dict(
            os.environ,
            PATH=f"{commands}:{os.environ['PATH']}",
            CARGO_TARGET_DIR=str(target),
        ),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert not legacy_used.exists(), result.stderr
    assert legacy.read_bytes() == legacy_bytes
    if version == (3, 12):
        assert result.returncode == 75, result.stderr
        assert pip_used.exists() and build_used.exists()
    else:
        assert result.returncode != 0
        assert not pip_used.exists() and not build_used.exists()


@pytest.mark.parametrize(
    ("runner", "venv_dir"),
    [
        ("test-python-msrv.sh", "target/python312-build-venv"),
        ("test-python-e2e.sh", ".venv"),
    ],
)
def test_runner_recovers_cached_python_without_venv_config(tmp_path, runner, venv_dir):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    shutil.copyfile(
        Path(__file__).resolve().parents[2] / "scripts" / runner, scripts / runner
    )
    venv = tmp_path / venv_dir
    python = venv / "bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    stale = venv / "stale-tool"
    stale.touch()

    commands = tmp_path / "commands"
    _executable(commands / "cargo", "pass")
    _executable(commands / "rustc", "pass")
    # Use the real venv creator, then stop before installing packages or building Rust.
    _executable(
        commands / "python3.12",
        """import subprocess, sys
assert sys.argv[1:3] == ["-m", "venv"]
subprocess.run([sys.executable, *sys.argv[1:], "--without-pip"], check=True)
sys.exit(75)
""",
    )
    result = subprocess.run(
        ["bash", str(scripts / runner)],
        env=dict(
            os.environ,
            PATH=f"{commands}:{os.environ['PATH']}",
            CARGO_TARGET_DIR=str(tmp_path / "target"),
        ),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 75, result.stderr
    assert not stale.exists()
    prefix = subprocess.check_output(
        [python, "-c", "import sys; print(sys.prefix)"], text=True
    )
    assert Path(prefix.strip()) == venv


@pytest.fixture
def wheel_runner(tmp_path):
    """Keep runner logic real; replace compilation, installation and ELF tools."""
    repo = tmp_path / "repo"
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    source = Path(__file__).resolve().parents[2] / "scripts"
    for name in (
        "test-python-msrv.sh",
        "test-python-bindings.sh",
        "test-python-e2e.sh",
    ):
        shutil.copyfile(source / name, scripts / name)
    helper = repo / "python/verify_wheel.py"
    helper.parent.mkdir()
    shutil.copyfile(source.parent / "python/verify_wheel.py", helper)
    shutil.copyfile(
        source.parent / "python/typecheck_cases.py",
        helper.with_name("typecheck_cases.py"),
    )
    target = repo / "target with spaces"
    tools = repo / "commands"
    tools.mkdir()
    current = repo / "current.whl"
    stale = target / "wheels/nixl_store-9.9.9-cp312-cp312-linux_x86_64.whl"
    stale.parent.mkdir(parents=True)
    for wheel, marker in ((current, b"current build"), (stale, b"old build")):
        with zipfile.ZipFile(wheel, "w") as archive:
            for name in ("py.typed", "_native.pyi", "__init__.pyi"):
                archive.writestr(f"nixl_store/{name}", "")
            archive.writestr(
                "nixl_store/_native.cpython-312-x86_64-linux-gnu.so", marker
            )
    os.utime(stale, (4102444800, 4102444800))
    cache = target / "cached-build"
    cache.write_bytes(b"keep compilation cache")
    (repo / ".gitignore").write_text(
        "/commands/\n/tool-shim\n/current.whl\n/installed.jsonl\n/built.jsonl\n"
        "/invocations.jsonl\n/tmp/\n/target with spaces/\n"
    )
    source_file = repo / "source.py"
    source_file.write_text("original source\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Runner test",
            "-c",
            "user.email=runner@example.invalid",
            "commit",
            "-qm",
            "Test source",
        ],
        cwd=repo,
        check=True,
    )
    installed = repo / "installed.jsonl"
    built = repo / "built.jsonl"
    invocations = repo / "invocations.jsonl"
    shim = repo / "tool-shim"
    _executable(
        shim,
        r"""import hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

name, args = Path(sys.argv[0]).name, sys.argv[1:]
if name in ("cargo", "maturin", "mypy") or args[:2] in (["-m", "pytest"], ["-m", "venv"]):
    invocation = {
        "tool": name,
        "args": args,
        "python": os.environ.get("PYO3_PYTHON"),
        "peer": os.environ.get("NSCONNECTOR_TEST_PEER"),
        "e2e": os.environ.get("NIXL_STORE_E2E_BIN_DIR"),
        "e2e_logs": os.environ.get("NIXL_STORE_E2E_LOG_DIR"),
    }
    with open(os.environ["WHEEL_TEST_INVOCATIONS"], "a") as stream:
        stream.write(json.dumps(invocation) + "\n")
if name in ("python", "python3.12", "python3.13", "alternate-python3.12"):
    if args[:2] == ["-m", "venv"]:
        python = Path(args[-1]) / "bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(os.environ["WHEEL_TEST_SHIM"])
        if any(part.endswith("-peer-build-venvs") for part in python.parts):
            for tool in ("maturin", "mypy"):
                (python.parent / tool).symlink_to(os.environ["WHEEL_TEST_SHIM"])
    elif args[:2] == ["-m", "pip"]:
        assert os.environ["PIP_REQUIRE_VIRTUALENV"] == "1"
        if "--no-index" in args:
            wheel = Path(args[-1]).resolve()
            with open(os.environ["WHEEL_TEST_INSTALLED"], "a") as stream:
                stream.write(json.dumps({"wheel": str(wheel), "sha256": hashlib.sha256(wheel.read_bytes()).hexdigest()}) + "\n")
    elif args[:2] == ["-m", "pytest"]:
        pass
    elif args and args[0] == "-":
        source = sys.stdin.read()
        if "import nixl_store._native as native" in source:
            import types
            package = types.ModuleType("nixl_store")
            native = types.ModuleType("nixl_store._native")
            native.__file__ = ("/outside/_native.so" if os.environ.get("WHEEL_TEST_BAD_IMPORT")
                               else str(Path(sys.prefix) / "_native.so"))
            package._native = native
            sys.modules.update({"nixl_store": package, "nixl_store._native": native})
            exec(source)
        else:
            raise SystemExit(subprocess.run([sys.executable, *args], input=source, text=True).returncode)
    elif args and args[0] == "-c" and "sys.base_prefix" in args[1]:
        sys.prefix = str(Path(sys.argv[0]).parents[1])
        exec(args[1])
    elif args and args[0] == "-c" and "sys.version_info" in args[1]:
        import sysconfig
        version = (3, 13) if name == "python3.13" or "python313-peer-build-venvs" in Path(sys.argv[0]).parts else (3, 12)
        sys.version_info = version
        sys.argv = args[1:]
        exec(args[1])
    elif args and (args[0] == "-c" or args[0].endswith(".py")):
        raise SystemExit(subprocess.run([sys.executable, *args]).returncode)
    else:
        raise AssertionError(args)
elif name == "maturin":
    assert args[0] == "build" and "--out" in args, args
    mutation = os.environ.get("WHEEL_TEST_SOURCE_CHANGE")
    if mutation:
        source = Path(os.environ["WHEEL_TEST_SOURCE"])
        if mutation == "head":
            subprocess.run([os.environ["WHEEL_TEST_GIT"], "-c", "user.name=Runner test",
                            "-c", "user.email=runner@example.invalid", "commit", "--allow-empty",
                            "-qm", "Concurrent commit"], check=True)
        else:
            changed = source if mutation == "tracked" else source.with_name("untracked.py")
            changed.write_text("changed during build\n")
    interpreter = args[args.index("--interpreter") + 1]
    python_tag = subprocess.check_output(
        [interpreter, "-c", "import sys; print('cp%d%d' % sys.version_info[:2])"],
        text=True,
    ).strip()
    compatibility = args[args.index("--compatibility") + 1]
    output = Path(args[args.index("--out") + 1])
    output.mkdir(parents=True, exist_ok=True)
    for index in range(int(os.environ.get("WHEEL_TEST_COUNT", "1"))):
        wheel = output / f"nixl_store-0.{index}.0-{python_tag}-{python_tag}-{compatibility}_x86_64.whl"
        shutil.copyfile(os.environ["WHEEL_TEST_CURRENT"], wheel)
        with open(os.environ["WHEEL_TEST_BUILT"], "a") as stream:
            stream.write(json.dumps(str(wheel.resolve())) + "\n")
elif name == "cargo":
    assert args[0] in ("--version", "build", "test", "check", "fmt", "clippy"), args
    if args[0] == "fmt" and os.environ.get("WHEEL_TEST_LATE_SOURCE"):
        Path(os.environ["WHEEL_TEST_SOURCE"]).write_text("changed after tests\n")
    if args[0] == "fmt" and os.environ.get("WHEEL_TEST_TAMPER"):
        wheel = Path(json.loads(Path(os.environ["WHEEL_TEST_BUILT"]).read_text().splitlines()[-1]))
        with wheel.open("ab") as stream:
            stream.write(b"changed after tests")
elif name == "mypy":
    assert "--strict" in args and "--python-executable" in args, args
elif name == "rustc":
    assert args == ["--version"], args
elif name == "ruff":
    assert args[0] in ("check", "format"), args
elif name == "readelf":
    assert args[0] in ("-d", "-p"), args
    print("NODELETE" if args[0] == "-d" else "rustc version 1.95.0")
elif name == "ldd":
    print("linux-vdso.so.1")
else:
    raise AssertionError((name, args))
""",
    )
    for name in (
        "cargo",
        "rustc",
        "readelf",
        "ldd",
        "python3.12",
        "python3.13",
        "alternate-python3.12",
    ):
        (tools / name).symlink_to(shim)
    build_bin = target / "python312-build-venv/bin"
    build_bin.mkdir(parents=True)
    for name in ("python", "maturin", "ruff", "mypy"):
        (build_bin / name).symlink_to(shim)
    env = dict(
        os.environ,
        PATH=f"{tools}:{os.environ['PATH']}",
        CARGO_TARGET_DIR=str(target),
        TMPDIR=str(repo / "tmp"),
        WHEEL_TEST_SHIM=str(shim),
        WHEEL_TEST_SOURCE=str(source_file),
        WHEEL_TEST_GIT=shutil.which("git"),
        WHEEL_TEST_INSTALLED=str(installed),
        WHEEL_TEST_BUILT=str(built),
        WHEEL_TEST_CURRENT=str(current),
        WHEEL_TEST_INVOCATIONS=str(invocations),
    )
    env.pop("NSCONNECTOR_TEST_PEER", None)
    env.pop("NIXL_STORE_E2E_BIN_DIR", None)
    env.pop("NIXL_STORE_E2E_LOG_DIR", None)
    env.pop("NIXL_STORE_TEST_PYTHON", None)
    env.pop("NIXL_STORE_WHEEL_COMPATIBILITY", None)

    def run(
        runner="bindings",
        *,
        suite=None,
        runner_args=(),
        run_dir=None,
        cwd=None,
        **updates,
    ):
        return subprocess.run(
            [
                "bash",
                str(scripts / f"test-python-{runner}.sh"),
                *runner_args,
                *([] if suite is None else [f"--suite={suite}"]),
                *([] if run_dir is None else [str(run_dir)]),
            ],
            cwd=cwd,
            env=dict(env, **updates),
            capture_output=True,
            text=True,
            timeout=20,
        )

    return SimpleNamespace(
        run=run,
        repo=repo,
        source=source_file,
        target=target,
        current=current,
        stale=stale,
        installed=installed,
        invocations=invocations,
        cache=cache,
    )


@pytest.mark.parametrize(
    "suite, directories, packages",
    [
        ("peer", ("tests",), ("nixl-store-nsconnector-test-peer",)),
        ("e2e", ("e2e",), ("nixl-store-manager", "nixl-store-nsclient")),
        (
            None,
            ("tests", "e2e"),
            (
                "nixl-store-nsconnector-test-peer",
                "nixl-store-manager",
                "nixl-store-nsclient",
            ),
        ),
    ],
)
def test_runner_selects_build_targets_and_clean_wheel_suites(
    wheel_runner, suite, directories, packages
):
    result = wheel_runner.run("bindings" if suite is None else "msrv", suite=suite)
    assert result.returncode == 0, result.stdout + result.stderr
    invocations = [
        json.loads(line) for line in wheel_runner.invocations.read_text().splitlines()
    ]
    build_args = [
        entry["args"]
        for entry in invocations
        if entry["tool"] == "cargo" and entry["args"][0] == "build"
    ]
    assert build_args == [
        ["build", "--locked", *(arg for package in packages for arg in ("-p", package))]
    ]
    (pytest_call,) = [
        entry for entry in invocations if entry["args"][:2] == ["-m", "pytest"]
    ]
    assert pytest_call["args"] == [
        "-m",
        "pytest",
        *(str(wheel_runner.repo / "python" / name) for name in directories),
        "--import-mode=importlib",
        "-q",
    ]
    debug = wheel_runner.target / "debug"
    assert pytest_call["peer"] == (
        str(debug / "nixl-store-nsconnector-test-peer")
        if "tests" in directories
        else None
    )
    assert pytest_call["e2e"] == (str(debug) if "e2e" in directories else None)
    native_checks = [
        entry["args"][0]
        for entry in invocations
        if entry["tool"] == "cargo" and entry["args"][0] in ("test", "check")
    ]
    assert native_checks == (["test", "check"] if suite is None else [])
    assert any(entry["tool"] == "mypy" for entry in invocations) == (suite != "e2e")
    (installed,) = [
        json.loads(line) for line in wheel_runner.installed.read_text().splitlines()
    ]
    run = Path(installed["wheel"]).parent.parent
    assert run.parent.name == (
        "python-bindings" if suite is None else f"python-msrv-{suite}"
    )
    assert (run / "tested-wheel.json").is_file()
    assert (run / "final-wheel.json").is_file() == (suite is None)
    expected_log_dir = {
        None: wheel_runner.repo / "target/verification/msrv-e2e-runtime",
        "e2e": run / "e2e-runtime",
    }.get(suite)
    assert pytest_call["e2e_logs"] == (
        str(expected_log_dir) if expected_log_dir else None
    )


@pytest.mark.parametrize(
    "tool, tag", [("alternate-python3.12", 312), ("python3.13", 313)]
)
def test_peer_runner_uses_selected_python_and_manylinux_policy(wheel_runner, tool, tag):
    result = wheel_runner.run(
        "msrv",
        suite="peer",
        NIXL_STORE_TEST_PYTHON=tool,
        NIXL_STORE_WHEEL_COMPATIBILITY="manylinux_2_28",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    invocations = [
        json.loads(line) for line in wheel_runner.invocations.read_text().splitlines()
    ]
    venv_calls = [call for call in invocations if call["args"][:2] == ["-m", "venv"]]
    assert [call["tool"] for call in venv_calls] == [tool, tool]
    build_dir = Path(venv_calls[0]["args"][-1])
    selected_python = str(wheel_runner.repo / "commands" / tool)
    assert build_dir.parent == wheel_runner.target / f"python{tag}-peer-build-venvs"
    (build,) = [call for call in invocations if call["tool"] == "maturin"]
    assert build["args"][3:7] == [
        "--compatibility",
        "manylinux_2_28",
        "--interpreter",
        selected_python,
    ]
    assert build["python"] == selected_python
    (installed,) = [
        json.loads(line) for line in wheel_runner.installed.read_text().splitlines()
    ]
    wheel = Path(installed["wheel"])
    assert wheel.name.endswith(f"-cp{tag}-cp{tag}-manylinux_2_28_x86_64.whl")
    (mypy,) = [call["args"] for call in invocations if call["tool"] == "mypy"]
    install_dir = Path(venv_calls[1]["args"][2])
    assert mypy[mypy.index("--python-version") + 1] == f"3.{tag - 300}"
    assert mypy[mypy.index("--python-executable") + 1] == str(
        install_dir / "bin/python"
    )
    assert mypy[-1] == str(install_dir / "typecheck_cases.py")


@pytest.mark.parametrize("selector", ["./venv/bin/python", "python"])
def test_peer_runner_resolves_caller_relative_python(wheel_runner, tmp_path, selector):
    caller = tmp_path / "caller"
    python = caller / "venv/bin/python"
    python.parent.parent.mkdir(parents=True)
    tools = wheel_runner.repo / "commands"
    real_bin = tmp_path / "bin"
    real_bin.mkdir()
    (real_bin / "python").symlink_to(tools / "python3.12")
    python.parent.symlink_to(real_bin, target_is_directory=True)
    result = wheel_runner.run(
        "msrv",
        suite="peer",
        cwd=caller,
        PATH=f"venv/bin:{tools}:{os.environ['PATH']}",
        NIXL_STORE_TEST_PYTHON=selector,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    invocations = [
        json.loads(line) for line in wheel_runner.invocations.read_text().splitlines()
    ]
    (build,) = [call for call in invocations if call["tool"] == "maturin"]
    assert build["args"][build["args"].index("--interpreter") + 1] == str(python)
    assert build["python"] == str(python)


def test_acceptance_can_omit_duplicate_workspace_checks(wheel_runner):
    result = wheel_runner.run(runner_args=("--skip-workspace-checks",))
    assert result.returncode == 0, result.stdout + result.stderr
    invocations = [
        json.loads(line) for line in wheel_runner.invocations.read_text().splitlines()
    ]
    cargo_calls = [entry["args"] for entry in invocations if entry["tool"] == "cargo"]
    assert not any(args[0] == "fmt" for args in cargo_calls)
    assert [args for args in cargo_calls if args[0] == "test"] == [
        [
            "test",
            "--locked",
            "--features",
            "nixl-store-python-bindings/python",
            "-p",
            "nixl-store-python-bindings",
        ],
    ]
    assert [args for args in cargo_calls if args[0] == "check"] == [
        [
            "check",
            "--locked",
            "-p",
            "nixl-store-python-bindings",
            "--no-default-features",
        ],
    ]
    assert any(args[0] == "clippy" and "python" in args for args in cargo_calls)
    assert any(entry["tool"] == "mypy" for entry in invocations)
    (pytest_call,) = [
        entry for entry in invocations if entry["args"][:2] == ["-m", "pytest"]
    ]
    assert pytest_call["args"][2:4] == [
        str(wheel_runner.repo / "python" / directory) for directory in ("tests", "e2e")
    ]
    assert (
        wheel_runner.target / "verification/python-bindings/final-wheel.json"
    ).is_file()


def test_msrv_e2e_honors_explicit_log_directory(wheel_runner):
    logs = wheel_runner.target / "custom service logs"
    result = wheel_runner.run("msrv", suite="e2e", NIXL_STORE_E2E_LOG_DIR=str(logs))
    assert result.returncode == 0, result.stdout + result.stderr
    invocations = [
        json.loads(line) for line in wheel_runner.invocations.read_text().splitlines()
    ]
    (pytest_call,) = [
        entry for entry in invocations if entry["args"][:2] == ["-m", "pytest"]
    ]
    assert pytest_call["e2e_logs"] == str(logs)


def test_msrv_rejects_an_unknown_suite(wheel_runner):
    result = wheel_runner.run("msrv", suite="unknown")
    assert result.returncode == 2, result.stdout + result.stderr
    assert "Usage:" in result.stderr
    assert not wheel_runner.invocations.exists()


@pytest.mark.parametrize("runner", ["msrv", "bindings"])
def test_runner_tests_current_wheel_and_preserves_newer_leftover(wheel_runner, runner):
    # Some filesystems clamp the timestamp requested by the fixture.
    stale_mtime = wheel_runner.stale.stat().st_mtime_ns
    result = wheel_runner.run(runner)
    assert result.returncode == 0, result.stdout + result.stderr
    installed = json.loads(wheel_runner.installed.read_text().splitlines()[0])
    expected_hash = hashlib.sha256(wheel_runner.current.read_bytes()).hexdigest()
    assert installed["sha256"] == expected_hash
    wheel = Path(installed["wheel"])
    assert wheel != wheel_runner.stale and wheel.is_file()
    run = wheel.parent.parent
    tested = json.loads((run / "tested-wheel.json").read_text())
    assert tested["wheel"] == str(wheel) and tested["sha256"] == expected_hash
    if runner == "bindings":
        latest = wheel_runner.target / "verification/python-bindings/final-wheel.json"
        for report in (latest, run / "final-wheel.json"):
            data = json.loads(report.read_text())
            assert data["wheel"] == str(wheel) and data["sha256"] == expected_hash
    assert wheel_runner.stale.is_file()
    assert wheel_runner.stale.stat().st_mtime_ns == stale_mtime
    assert stale_mtime > wheel.stat().st_mtime_ns
    assert wheel_runner.cache.read_bytes() == b"keep compilation cache"


def test_acceptance_retains_distinct_wheels_and_reports_across_runs(wheel_runner):
    for _ in range(2):
        result = wheel_runner.run()
        assert result.returncode == 0, result.stdout + result.stderr
    wheels = [
        Path(json.loads(line)["wheel"])
        for line in wheel_runner.installed.read_text().splitlines()
    ]
    assert len(wheels) == 2 and wheels[0] != wheels[1]
    for wheel in wheels:
        report = json.loads((wheel.parent.parent / "final-wheel.json").read_text())
        assert report["wheel"] == str(wheel)
        assert wheel.read_bytes() == wheel_runner.current.read_bytes()


@pytest.mark.parametrize("count", ["0", "2"])
def test_msrv_rejects_missing_or_multiple_wheels_before_install(wheel_runner, count):
    result = wheel_runner.run("msrv", WHEEL_TEST_COUNT=count)
    assert result.returncode != 0
    assert not wheel_runner.installed.exists()
    assert wheel_runner.stale.is_file()


def test_acceptance_rejects_wheel_changed_after_install_and_tests(wheel_runner):
    result = wheel_runner.run(WHEEL_TEST_TAMPER="1")
    assert result.returncode != 0
    assert "wheel" in result.stderr.lower()
    assert wheel_runner.installed.exists()
    latest = wheel_runner.target / "verification/python-bindings/final-wheel.json"
    assert not latest.exists()


@pytest.mark.parametrize("mutation", ["tracked", "untracked", "head"])
def test_runner_rejects_source_changed_during_build(wheel_runner, mutation):
    result = wheel_runner.run(WHEEL_TEST_SOURCE_CHANGE=mutation)
    assert result.returncode != 0, result.stdout + result.stderr
    assert "source" in result.stderr.lower()
    assert not (
        wheel_runner.target / "verification/python-bindings/final-wheel.json"
    ).exists()


def test_acceptance_rejects_source_changed_after_tests(wheel_runner):
    result = wheel_runner.run(WHEEL_TEST_LATE_SOURCE="1")
    assert result.returncode != 0, result.stdout + result.stderr
    assert "source" in result.stderr.lower()
    assert not (
        wheel_runner.target / "verification/python-bindings/final-wheel.json"
    ).exists()


@pytest.mark.parametrize("untracked", [False, True])
def test_runner_records_dirty_source_and_detects_distinct_inputs(
    wheel_runner, untracked
):
    source = (
        wheel_runner.source.with_name("new.py") if untracked else wheel_runner.source
    )
    identities = []
    for contents in ("first local change\n", "second local change\n"):
        source.write_text(contents)
        settings = {"TMPDIR": str(wheel_runner.repo.parent)} if untracked else {}
        result = wheel_runner.run(**settings)
        assert result.returncode == 0, result.stdout + result.stderr
        report = json.loads(
            (
                wheel_runner.target / "verification/python-bindings/final-wheel.json"
            ).read_text()
        )
        assert report["source"]["dirty"] is True
        identities.append(report["source"]["sha256"])
    assert identities[0] != identities[1]


@pytest.mark.parametrize("optimize", ["1", "2"])
@pytest.mark.parametrize("fault", ["WHEEL_TEST_TAMPER", "WHEEL_TEST_BAD_IMPORT"])
def test_acceptance_checks_cannot_be_optimized_away(wheel_runner, optimize, fault):
    result = wheel_runner.run(PYTHONOPTIMIZE=optimize, **{fault: "1"})
    assert result.returncode != 0, result.stdout + result.stderr
    assert not (
        wheel_runner.target / "verification/python-bindings/final-wheel.json"
    ).exists()


@pytest.mark.parametrize("inside_repo", [False, True])
def test_msrv_resolves_explicit_artifact_directory_from_caller(
    wheel_runner, tmp_path, inside_repo
):
    caller = wheel_runner.repo if inside_repo else tmp_path / "caller"
    run = caller / "relative run"
    run.mkdir(parents=True)
    result = wheel_runner.run("msrv", run_dir="relative run", cwd=caller)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (run / "tested-wheel.json").is_file()


def test_failed_acceptance_preserves_previous_success_report(wheel_runner):
    first = wheel_runner.run()
    assert first.returncode == 0, first.stdout + first.stderr
    latest = wheel_runner.target / "verification/python-bindings/final-wheel.json"
    previous = latest.read_bytes()
    failed = wheel_runner.run(WHEEL_TEST_LATE_SOURCE="1", PYTHONOPTIMIZE="1")
    assert failed.returncode != 0, failed.stdout + failed.stderr
    assert "source" in failed.stderr.lower()
    assert latest.read_bytes() == previous


@pytest.mark.parametrize("stage", ["build", "acceptance"])
def test_ancestor_tmpdir_does_not_hide_untracked_source_changes(wheel_runner, stage):
    source = wheel_runner.repo / "untracked.py"
    source.write_text("original untracked source\n")
    mutation = (
        {"WHEEL_TEST_SOURCE_CHANGE": "tracked"}
        if stage == "build"
        else {"WHEEL_TEST_LATE_SOURCE": "1"}
    )
    result = wheel_runner.run(
        TMPDIR=str(wheel_runner.repo.parent), WHEEL_TEST_SOURCE=str(source), **mutation
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "source" in result.stderr.lower()
    assert not (
        wheel_runner.target / "verification/python-bindings/final-wheel.json"
    ).exists()
