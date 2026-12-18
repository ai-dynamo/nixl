# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rust log records: routing (log_target), the Rust-side level gate (log_level), the cached
Python levels (reset_log_levels) and the config validation.

Every case that creates an Agent with memory runs in a subprocess: the logger is
process-global."""

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from typing import cast

from log_trigger import MESSAGE

from nixl.ssd_pooling import Agent, AgentConfig

SCRIPT = Path(__file__).with_name("log_trigger.py")


WARN: dict[str, object] = {"log_level": "warn"}


def run_script(
    overrides: dict[str, object] | list[dict[str, object]], configure: bool = True
) -> subprocess.CompletedProcess[str]:
    """The trigger in a fresh process: stdout is the Python route, stderr the Rust one."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    return subprocess.run(
        [sys.executable, str(SCRIPT), json.dumps(overrides)]
        + ([] if configure else ["noconfig"]),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )


class LoggingTest(unittest.TestCase):
    def assertSilent(self, out: subprocess.CompletedProcess[str]) -> None:
        # Other libraries (UCX) may write to stderr; SsdPooling's route must not. An exception
        # raised by a Python callback is not a log record: its traceback is always printed
        # (like sys.unraisablehook), independent of log_level / log_target.
        self.assertNotIn(MESSAGE, out.stdout)
        self.assertNotIn("PY ", out.stdout)
        self.assertNotIn(MESSAGE, out.stderr)
        self.assertNotIn("[ssd_pooling", out.stderr)
        self.assertNotIn("Logging error", out.stderr)
        self.assertIn("RuntimeError: lookup refused on purpose", out.stderr)

    def split(self, out: subprocess.CompletedProcess[str]) -> tuple[str, str]:
        """stdout before and after the script's ``mark`` step."""
        before, _, after = out.stdout.partition("MARK\n")
        return before, after

    def test_warning_reaches_python_logging(self) -> None:
        out = run_script(WARN)
        # Named after the Rust module path.
        self.assertIn("PY ssd_pooling.task.load " + MESSAGE, out.stdout)

    def test_python_logger_level_filters_and_reset_applies_it(self) -> None:
        out = run_script(
            [
                {"pylevel": "CRITICAL"},
                {"trigger": WARN},
                {"mark": True},
                {"pylevel": "WARNING"},
                {"trigger": WARN},
            ]
        )
        before, after = self.split(out)
        self.assertNotIn(MESSAGE, before)
        self.assertIn(MESSAGE, after)

    def test_default_is_off(self) -> None:
        out = run_script({})
        self.assertNotIn("PY ", out.stdout)

    def test_explicit_warn_logs(self) -> None:
        self.assertIn(MESSAGE, run_script(WARN).stdout)

    def test_default_in_a_fresh_process_is_silent(self) -> None:
        for configure in (True, False):
            out = run_script({}, configure)
            self.assertSilent(out)

    def test_python_mode_without_logging_config_prints_nothing(self) -> None:
        out = run_script(WARN, configure=False)
        self.assertSilent(out)

    def test_stderr_target_needs_a_level(self) -> None:
        out = run_script({"log_target": "stderr"})
        self.assertSilent(out)

    def test_log_level_error_drops_warnings_on_the_rust_side(self) -> None:
        out = run_script(
            [{"trigger": {"log_level": "error"}}, {"mark": True}, {"trigger": WARN}]
        )
        before, after = self.split(out)
        self.assertNotIn(MESSAGE, before)
        self.assertIn(MESSAGE, after)

    def test_stderr_target_bypasses_python_logging(self) -> None:
        out = run_script({"log_target": "stderr", "log_level": "warn"})
        self.assertNotIn(MESSAGE, out.stdout)
        self.assertRegex(
            out.stderr, r"\[ssd_pooling WARN ssd_pooling::task::load\] " + MESSAGE
        )

    def test_stderr_target_logs_nothing_to_python(self) -> None:
        out = run_script({"log_target": "stderr", "log_level": "warn"})
        self.assertNotIn("PY ", out.stdout)

    def test_python_target_is_the_default_in_a_fresh_process(self) -> None:
        out = run_script(WARN)
        self.assertIn("PY ssd_pooling.task.load " + MESSAGE, out.stdout)
        self.assertNotIn("[ssd_pooling WARN", out.stderr)

    def test_log_level_error_in_stderr_mode(self) -> None:
        out = run_script({"log_target": "stderr", "log_level": "error"})
        self.assertNotIn(MESSAGE, out.stderr)
        self.assertNotIn(MESSAGE, out.stdout)

    def test_mixed_agents_python_wins_and_most_verbose_level_applies(self) -> None:
        stderr_error = {"log_target": "stderr", "log_level": "error"}
        out = run_script(
            [
                {"hold": stderr_error},
                # The triggering Agent (python, warn) makes both settings win while it lives.
                {"trigger": WARN},
                {"mark": True},
                # Without it only the stderr/error Agent remains: nothing reaches Python.
                {"trigger": stderr_error},
            ]
        )
        before, after = self.split(out)
        self.assertIn(MESSAGE, before)
        self.assertNotIn("PY ", after)

    def test_off_agent_plus_warn_agent_warn_is_effective_then_off(self) -> None:
        out = run_script(
            [
                {"hold": {}},
                {"hold": WARN},
                {
                    "trigger": {}
                },  # a third, default (off) Agent: the warn one is effective
                {"mark": True},
                {"release": 1},
                {"trigger": {}},
            ]
        )
        before, after = self.split(out)
        self.assertIn(MESSAGE, before)
        self.assertNotIn("PY ", after)

    def test_close_then_drop_releases_once(self) -> None:
        # A double release would underflow the counters (a panic) on the second one.
        run_script([{"hold": {"log_level": "debug"}}, {"release": 0}, {"trigger": {}}])

    def test_bad_types_are_type_errors(self) -> None:
        for key in ("log_target", "log_level"):
            for bad in (1, True, None, b"warn", ["warn"]):
                with self.subTest(key=key, value=bad):
                    with self.assertRaisesRegex(TypeError, key):
                        Agent(cast(AgentConfig, {"name": "bad", key: bad}))

    def test_bad_strings_are_value_errors(self) -> None:
        for key, bad in (
            ("log_target", "off"),
            ("log_level", "Off"),
            ("log_target", "Python"),
            ("log_target", ""),
            ("log_level", "warning"),
            ("log_level", "WARN"),
        ):
            with self.subTest(key=key, value=bad):
                with self.assertRaisesRegex(ValueError, key):
                    Agent(cast(AgentConfig, {"name": "bad", key: bad}))


if __name__ == "__main__":
    unittest.main()
