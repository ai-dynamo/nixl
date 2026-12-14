# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real two-host Store fixtures for the Slurm job."""

import json
import os
import re
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import nixl_store as ns
import pytest

from ..e2e import cross_host


@dataclass
class CrossHostStore:
    layout: cross_host.Layout
    local: ns.Connector
    start_remote: Callable[[], cross_host.RemoteConnector]
    summary: dict | None = None


@pytest.fixture(scope="session")
def slurm_rendezvous():
    if "NIXL_STORE_E2E_NODES" not in os.environ:
        pytest.skip("cross-host tests require a two-host Slurm allocation")
    layout = cross_host.Layout.from_env()
    with cross_host.writer_peer(layout) as channel:
        yield layout, channel


@pytest.fixture
def cross_host_store(slurm_rendezvous, request):
    layout, channel = slurm_rendezvous
    cross_host.require(
        not channel.broken,
        "Reader rendezvous is closed after an earlier failure",
    )
    case = request.node.name
    namespace = f"{layout.run}/{case}".encode()
    logs = layout.logs / case
    logs.mkdir(parents=True, exist_ok=True)
    manager_log, writer_log = logs / "manager.log", logs / "writer-nsclient.log"
    with ExitStack() as services:
        work = services.enter_context(
            tempfile.TemporaryDirectory(prefix="nixl-e2e-", dir="/tmp"),
        )
        sock = Path(work) / "store.sock"
        manager = services.enter_context(
            cross_host.service(
                layout.binaries,
                "manager",
                ["--listen", f"{layout.writer_ip}:0"],
                manager_log,
            )
        )
        address = re.compile(rf"listen_addr=({re.escape(layout.writer_ip)}:[1-9]\d*)\b")
        endpoint = cross_host.wait_ready(
            manager,
            lambda: address.search(manager_log.read_text(errors="replace")),
            "Manager listener",
        ).group(1)
        local_nsclient = services.enter_context(
            cross_host.client(layout.binaries, endpoint, sock, writer_log)
        )
        cross_host.verify_client(local_nsclient, sock)
        writer_peer_id = cross_host.wait_for_peer_id(local_nsclient, writer_log)
        reader_peer_id = None
        started = False

        reader_log = logs / "reader-nsclient.log"

        def start_remote():
            nonlocal started, reader_peer_id
            cross_host.require(
                not started,
                "Host B has already been started for this test",
            )
            started = True
            reply = cross_host.request(
                channel,
                "start",
                log=reader_log,
                endpoint=endpoint,
                namespace=namespace.hex(),
            )
            peer_id = reply.get("peer_id")
            # The local service contexts stop any processes still running after B stops.
            services.callback(cross_host.request, channel, "stop", log=reader_log)
            cross_host.require(
                type(peer_id) is int and peer_id > 0,
                f"Invalid reader peer ID: {peer_id!r}",
            )
            reader_peer_id = peer_id
            return cross_host.RemoteConnector(channel)

        with ExitStack() as connectors:
            local = ns.Connector.connect(str(sock), namespace)
            connectors.callback(local.close)
            store = CrossHostStore(layout, local, start_remote)
            yield store

        cross_host.require(manager.poll() is None, "Manager exited before teardown")
        cross_host.require(
            local_nsclient.poll() is None,
            "Writer NSClient exited before teardown",
        )

    cross_host.check_writer_shutdown(
        manager.returncode,
        manager_log,
        local_nsclient.returncode,
        writer_log,
        writer_peer_id=writer_peer_id,
        reader_peer_id=reader_peer_id,
    )
    if store.summary is not None:
        (layout.logs / "summary.json").write_text(
            json.dumps(store.summary, indent=2) + "\n",
        )
        print(json.dumps(store.summary), flush=True)
