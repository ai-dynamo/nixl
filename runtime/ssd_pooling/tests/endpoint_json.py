# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JSON form of peer endpoints for the test processes (the transfer metadata is bytes)."""

from __future__ import annotations

from typing import Any, cast

from nixl.ssd_pooling import Endpoint, PeerInfo


def endpoint_to_json(endpoint: Endpoint) -> dict[str, Any]:
    transfer = endpoint["transfer"]
    return {
        "transfer": {
            "backend": transfer["backend"],
            "metadata_hex": transfer["metadata"].hex(),
        }
    }


def endpoint_from_json(value: dict[str, Any]) -> Endpoint:
    transfer = value["transfer"]
    return {
        "transfer": {
            "backend": transfer["backend"],
            "metadata": bytes.fromhex(transfer["metadata_hex"]),
        }
    }


def peers_to_json(peers: dict[str, PeerInfo]) -> dict[str, Any]:
    return {
        owner: {"endpoint": endpoint_to_json(peer["endpoint"]), "state": peer["state"]}
        for owner, peer in peers.items()
    }


def peers_from_json(value: dict[str, Any]) -> dict[str, PeerInfo]:
    return cast(
        dict[str, PeerInfo],
        {
            owner: {
                "endpoint": endpoint_from_json(peer["endpoint"]),
                "state": peer["state"],
            }
            for owner, peer in value.items()
        },
    )
