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

"""Tier-0 pure-CPU unit tests for ``src/api/python/logging.py``."""

import importlib.util
import logging
import re
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_fast

ROOT = Path(__file__).resolve().parents[2]
LOGGING_SRC = ROOT / "src" / "api" / "python" / "logging.py"


def _load_nixl_logging():
    """Load ``src/api/python/logging.py`` directly without importing ``nixl._bindings``."""
    mod_name = "_nixl_logging_under_test"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, LOGGING_SRC)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def nixl_logging(monkeypatch):
    """Provide ``nixl.logging`` with clean env vars and restored global state."""
    mod = _load_nixl_logging()

    monkeypatch.delenv("NIXL_LOG_LEVEL", raising=False)
    monkeypatch.delenv("NIXL_DEBUG_LOGGING", raising=False)

    nixl_logger = logging.getLogger("nixl")
    saved_configured = mod._logging_configured
    saved_raise_exceptions = logging.raiseExceptions
    saved_level = nixl_logger.level
    saved_handlers = list(nixl_logger.handlers)
    saved_propagate = nixl_logger.propagate

    mod._logging_configured = False
    nixl_logger.handlers.clear()
    nixl_logger.setLevel(logging.NOTSET)
    nixl_logger.propagate = True

    try:
        yield mod
    finally:
        mod._logging_configured = saved_configured
        logging.raiseExceptions = saved_raise_exceptions
        nixl_logger.handlers.clear()
        for handler in saved_handlers:
            nixl_logger.addHandler(handler)
        nixl_logger.setLevel(saved_level)
        nixl_logger.propagate = saved_propagate


def test_logging_config_structure(nixl_logging):
    cfg = nixl_logging.LOGGING_CONFIG
    assert cfg["version"] == 1
    assert cfg["disable_existing_loggers"] is False
    assert "simpleFormatter" in cfg["formatters"]
    assert "consoleHandler" in cfg["handlers"]
    assert cfg["loggers"]["nixl"]["level"] == "INFO"
    assert cfg["loggers"]["nixl"]["propagate"] is False


def test_default_setup_configures_logger_and_handler(nixl_logging):
    nixl_logging.setup_logging()

    assert nixl_logging._logging_configured is True
    nixl_logger = logging.getLogger("nixl")
    assert nixl_logger.level == logging.INFO
    assert nixl_logger.propagate is False
    assert len(nixl_logger.handlers) == 1

    handler = nixl_logger.handlers[0]
    assert isinstance(handler, logging.StreamHandler)
    assert handler.stream is sys.stdout
    assert handler.formatter is not None
    assert handler.formatter._fmt == (
        "%(asctime)s NIXL %(levelname)-7s %(filename)s:%(lineno)d %(message)s"
    )
    assert handler.formatter.datefmt == "%Y-%m-%d %H:%M:%S"


def test_setup_logging_is_idempotent(nixl_logging, monkeypatch):
    nixl_logging.setup_logging()
    nixl_logger = logging.getLogger("nixl")
    initial_handlers = list(nixl_logger.handlers)
    assert len(initial_handlers) == 1
    assert nixl_logger.level == logging.INFO

    # Second call should be a no-op even if the environment changes.
    monkeypatch.setenv("NIXL_LOG_LEVEL", "ERROR")
    monkeypatch.setenv("NIXL_DEBUG_LOGGING", "true")
    nixl_logging.setup_logging()

    assert nixl_logger.handlers == initial_handlers
    assert nixl_logger.level == logging.INFO
    assert logging.raiseExceptions is False


@pytest.mark.parametrize(
    "input_name, expected_name",
    [
        ("_api", "nixl.api"),
        ("__internal", "nixl.internal"),
        ("test_nixl_bindings", "nixl.test_nixl_bindings"),
        ("sub.module", "nixl.sub.module"),
    ],
)
def test_get_logger_hierarchy_and_underscore_stripping(
    nixl_logging, input_name, expected_name
):
    logger = nixl_logging.get_logger(input_name)

    assert nixl_logging._logging_configured is True
    assert logger.name == expected_name
    assert logger.name.startswith("nixl.")
    if "." not in input_name:
        assert logger.parent is logging.getLogger("nixl")


@pytest.mark.parametrize(
    "env_value, expected_level",
    [
        ("TRACE", logging.DEBUG),
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARN", logging.WARNING),
        ("ERROR", logging.ERROR),
        ("FATAL", logging.CRITICAL),
        ("debug", logging.DEBUG),
        ("Warn", logging.WARNING),
        ("fatal", logging.CRITICAL),
    ],
)
def test_log_level_from_env(nixl_logging, monkeypatch, env_value, expected_level):
    monkeypatch.setenv("NIXL_LOG_LEVEL", env_value)
    nixl_logging.setup_logging()

    assert logging.getLogger("nixl").level == expected_level


@pytest.mark.parametrize("env_value", [None, ""])
def test_unset_or_empty_log_level_keeps_default(nixl_logging, monkeypatch, env_value):
    if env_value is not None:
        monkeypatch.setenv("NIXL_LOG_LEVEL", env_value)
    nixl_logging.setup_logging()

    assert logging.getLogger("nixl").level == logging.INFO


@pytest.mark.parametrize("bad_value", ["INVALID", "WARNING", "123", "VERBOSE"])
def test_invalid_log_level_warns_and_keeps_default(
    nixl_logging, monkeypatch, capsys, bad_value
):
    monkeypatch.setenv("NIXL_LOG_LEVEL", bad_value)
    nixl_logging.setup_logging()

    nixl_logger = logging.getLogger("nixl")
    assert nixl_logger.level == logging.INFO
    out = capsys.readouterr().out
    assert f"Invalid NIXL_LOG_LEVEL value '{bad_value}'" in out
    assert "Using configuration default." in out


def test_set_log_level_by_env_directly(nixl_logging, monkeypatch, caplog):
    custom = logging.getLogger("nixl_test_direct_level")
    custom.setLevel(logging.INFO)
    custom.propagate = True

    monkeypatch.setenv("NIXL_LOG_LEVEL", "ERROR")
    nixl_logging.set_log_level_by_env(custom)
    assert custom.level == logging.ERROR

    # Invalid value should leave the previous level intact and emit a warning.
    monkeypatch.setenv("NIXL_LOG_LEVEL", "NOT_A_LEVEL")
    with caplog.at_level(logging.WARNING, logger="nixl_test_direct_level"):
        nixl_logging.set_log_level_by_env(custom)
    assert custom.level == logging.ERROR
    assert any("Invalid NIXL_LOG_LEVEL value 'NOT_A_LEVEL'" in r.message for r in caplog.records)


def test_log_output_format_and_level_filtering(nixl_logging, monkeypatch, capsys):
    monkeypatch.setenv("NIXL_LOG_LEVEL", "INFO")
    logger = nixl_logging.get_logger("_api")
    capsys.readouterr()  # Drain the INFO message from set_log_level_by_env.

    logger.debug("hidden debug message")
    logger.info("visible info message")

    out = capsys.readouterr().out
    assert "hidden debug message" not in out
    pattern = (
        r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} NIXL INFO    "
        r"test_logging\.py:\d+ visible info message$"
    )
    assert re.search(pattern, out.strip()) is not None


def test_error_level_suppresses_info_and_warn(nixl_logging, monkeypatch, capsys):
    monkeypatch.setenv("NIXL_LOG_LEVEL", "ERROR")
    logger = nixl_logging.get_logger("_api")
    capsys.readouterr()

    logger.info("suppressed info")
    logger.warning("suppressed warning")
    logger.error("emitted error")

    out = capsys.readouterr().out
    assert "suppressed info" not in out
    assert "suppressed warning" not in out
    assert "NIXL ERROR" in out
    assert "emitted error" in out


@pytest.mark.parametrize(
    "env_value, expected",
    [
        ("true", True),
        ("TRUE", True),
        ("1", True),
        ("yes", True),
        ("Yes", True),
        ("false", False),
        ("0", False),
        ("no", False),
        ("", False),
        (None, False),
    ],
)
def test_nixl_debug_logging_sets_raise_exceptions(
    nixl_logging, monkeypatch, env_value, expected
):
    if env_value is not None:
        monkeypatch.setenv("NIXL_DEBUG_LOGGING", env_value)
    nixl_logging.setup_logging()

    assert logging.raiseExceptions is expected
