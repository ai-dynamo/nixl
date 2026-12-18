# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test subprocess owning one Agent with a disk, a metadata provider and a key-change callback.

Commands (one JSON object per line on stdin, one JSON answer per line on stdout):
store {key, value}, delete {keys, hints}, exists {keys, hints}, wait_peer {peer}, events {},
close {}.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
import time
from typing import Any, cast

from endpoint_json import endpoint_to_json

from nixl.ssd_pooling import (
    Agent,
    AgentConfig,
    KeyChangeEvent,
    ObjectDescriptor,
    TransferHandle,
)

BLOCK = 4096


def finish(agent: Agent, handle: TransferHandle) -> dict[str, Any]:
    deadline = time.monotonic() + 30
    while agent.poll(handle) == "IN_PROG":
        if time.monotonic() > deadline:
            raise TimeoutError("batch did not finish")
        time.sleep(0.001)
    result = agent.get_results(handle)
    agent.release(handle)
    return {
        "status": result["status"],
        "statuses": [item["status"] for _, item in result["objects"]],
        "owners": [item["owner"] for _, item in result["objects"]],
    }


def main() -> None:
    config = cast(AgentConfig, json.loads(sys.argv[1]))
    events: list[list[Any]] = []
    lock = threading.Lock()

    def callback(batch: list[KeyChangeEvent]) -> None:
        with lock:
            for event in batch:
                events.append([event["kind"], event["key"].decode(), event["sequence"]])

    config["key_change_callback"] = callback
    config["staging_slot_bytes"] = 2 * BLOCK
    config["numa_node"] = 0
    agent = Agent(config)
    buffer = ctypes.create_string_buffer(4 * BLOCK)
    address = ctypes.addressof(buffer)
    try:
        agent.register_memory([(address, len(buffer), 0)])
        info = agent.info()
        print(
            json.dumps(
                {
                    "pid": os.getpid(),
                    "endpoint": endpoint_to_json({"transfer": info["transfer"]}),
                }
            ),
            flush=True,
        )
        for line in sys.stdin:
            if line.strip() == "close":  # PeerProcessTestCase.stop_remote
                break
            command = json.loads(line)
            kind = command["cmd"]
            if kind == "close":
                break
            if kind == "store":
                value = command["value"].encode()
                ctypes.memmove(address, value, len(value))
                objects: list[ObjectDescriptor] = [
                    {"key": command["key"].encode(), "buffer": (address, 100, 0)}
                ]
                answer = finish(agent, agent.batch_store(objects))
            elif kind in ("delete", "exists"):
                objects = [
                    {"key": key.encode(), "location_hints": command.get("hints", [])}
                    for key in command["keys"]
                ]
                handle = (
                    agent.batch_delete(objects)
                    if kind == "delete"
                    else agent.batch_exists(objects)
                )
                answer = finish(agent, handle)
            elif kind == "wait_peer":
                deadline = time.monotonic() + 10
                while (peer := agent.get_peers().get(command["peer"])) is None or peer[
                    "state"
                ] != "connected":
                    if time.monotonic() > deadline:
                        raise TimeoutError("peer not connected")
                    time.sleep(0.01)
                answer = {"connected": True}
            elif kind == "events":
                time.sleep(command.get("settle", 0.3))
                with lock:
                    answer = {"events": list(events)}
            else:
                raise ValueError("unknown test command")
            print(json.dumps(answer), flush=True)
    finally:
        agent.close()


if __name__ == "__main__":
    main()
