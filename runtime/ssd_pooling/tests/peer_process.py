# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test subprocess owning exactly one local Agent; exchange JSON dictionaries."""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, cast

from endpoint_json import endpoint_from_json, endpoint_to_json, peers_to_json

from nixl.ssd_pooling import (
    Agent,
    AgentConfig,
    LocationHints,
    ObjectDescriptor,
    ObjectIdentity,
)


def main() -> None:
    if len(sys.argv) != 3:
        raise ValueError("usage: peer_process CONFIG_JSON PEERS_JSON")
    config = cast(AgentConfig, json.loads(sys.argv[1]))
    peers = {
        owner: endpoint_from_json(value)
        for owner, value in json.loads(sys.argv[2]).items()
    }
    if os.environ.get("NIXL_SSD_POOLING_TEST_CALLBACK"):

        def lookup(identities: list[ObjectIdentity]) -> LocationHints:
            return {identity: ["requester"] for identity in identities}

        config.pop("peer_discovery_method", None)
        config["key_lookup_method"] = lookup
    agent = Agent(config)
    try:
        agent.register_memory([])  # A pure owner: reachable, no caller memory.
        for owner, endpoint in peers.items():
            agent.add_peer(owner, endpoint)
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
        for command in sys.stdin:
            if command.strip() == "get_peers":
                print(json.dumps(peers_to_json(agent.get_peers())), flush=True)
            elif command.strip() == "close":
                break
            elif command.startswith("exists "):
                # JSON carries text keys; the API takes opaque bytes.
                raw = cast(list[dict[str, Any]], json.loads(command[7:]))
                objects = [
                    cast(ObjectDescriptor, item | {"key": str(item["key"]).encode()})
                    for item in raw
                ]
                handle = agent.batch_exists(objects)
                deadline = time.monotonic() + 5
                while agent.poll(handle) == "IN_PROG":
                    if time.monotonic() > deadline:
                        raise TimeoutError("exists did not finish")
                    time.sleep(0.001)
                result = agent.get_results(handle)
                agent.release(handle)
                print(
                    json.dumps(
                        {
                            "status": result["status"],
                            "statuses": [
                                item["status"] for _, item in result["objects"]
                            ],
                        }
                    ),
                    flush=True,
                )
            else:
                raise ValueError("unknown test command")
    finally:
        agent.close()


if __name__ == "__main__":
    main()
