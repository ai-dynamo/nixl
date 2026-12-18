# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Make the Rust code log a warning without hardware (used by test_logging.py).

A metadata lookup callable that raises makes the load of an unknown key fail in the Rust
task, which logs "key lookup failed" (a WARN on target ``ssd_pooling::task::load``).

As a script: ``log_trigger.py '<AgentConfig overrides as JSON>' [noconfig]`` runs it with the
root logger writing to stdout (unless ``noconfig``: logging left unconfigured), so a test can tell
the Python route (stdout) from the stderr route. Logging is off unless ``log_level`` is given.
"""

import ctypes
import json
import logging
import sys
from time import sleep
from typing import cast

from nixl.ssd_pooling import Agent, AgentConfig, ObjectIdentity, reset_log_levels

POOL = ctypes.create_string_buffer(8192)
BASE = ctypes.addressof(POOL)
MESSAGE = "key lookup failed"


def lookup(ids: list[ObjectIdentity]) -> None:
    raise RuntimeError("lookup refused on purpose")


def trigger(overrides: dict[str, object] | None = None) -> None:
    """Create an Agent with ``overrides``, fail one lookup, close the Agent."""
    config = cast(
        AgentConfig,
        {"name": "log-trigger", "key_lookup_method": lookup, **(overrides or {})},
    )
    agent = Agent(config)
    try:
        agent.register_memory([(BASE, 4096, 0)])
        handle = agent.batch_load([{"key": b"missing", "buffer": (BASE, 4096, 0)}])
        for _ in range(5000):
            if agent.poll(handle) != "IN_PROG":
                break
            sleep(0.001)
        agent.release(handle)
    finally:
        agent.close("CLEAN")


def run_steps(steps: list[dict[str, object]]) -> None:
    """Scripted scenario: ``hold`` (open an Agent and keep it), ``release`` (close the held
    Agent with that index and drop it), ``trigger``, ``pylevel`` (set the "ssd_pooling" logger level
    and reset_log_levels), ``mark`` (print a MARK line on stdout)."""
    held: list[Agent | None] = []
    for step in steps:
        if "hold" in step:
            overrides = cast(dict[str, object], step["hold"])
            held.append(Agent(cast(AgentConfig, {"name": "held", **overrides})))
        elif "release" in step:
            agent = held[cast(int, step["release"])]
            held[cast(int, step["release"])] = None
            assert agent is not None
            agent.close("CLEAN")
            del agent
        elif "trigger" in step:
            trigger(cast(dict[str, object], step["trigger"]))
        elif "pylevel" in step:
            logging.getLogger("ssd_pooling").setLevel(cast(str, step["pylevel"]))
            reset_log_levels()
        elif "mark" in step:
            print("MARK", flush=True)
    for agent in held:
        if agent is not None:
            agent.close("CLEAN")


if __name__ == "__main__":
    if "noconfig" not in sys.argv[2:]:
        logging.basicConfig(
            stream=sys.stdout, level=logging.DEBUG, format="PY %(name)s %(message)s"
        )
    spec = json.loads(sys.argv[1]) if len(sys.argv) > 1 else None
    if isinstance(spec, list):
        run_steps(spec)
    else:
        trigger(spec)
