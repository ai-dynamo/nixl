# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch pytest on host A and serve its control requests on host B."""

import hashlib
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import traceback
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import nixl_store as ns

if TYPE_CHECKING or __package__:
    from ._cross_host_wire import Channel
    from ._nixl_runtime import _has_nixl_library
else:
    # Python -I omits the script directory. Expose just this test directory for the import.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from _cross_host_wire import Channel
        from _nixl_runtime import _has_nixl_library
    finally:
        sys.path.pop(0)

STARTUP_TIMEOUT = 30
RENDEZVOUS_TIMEOUT = 90
# B waits while A starts services, seeds data, and checks local teardown.
READER_IDLE_TIMEOUT = 270
SHUTDOWN_TIMEOUT = 15
READER_LOG_BYTES = 128 * 1024
MAX_GET_CAPACITY = 256 * 1024


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


@contextmanager
def service(binaries, name, args, log):
    env = dict(os.environ, RUST_LOG="debug", NO_COLOR="1", UCX_LOG_LEVEL="info")
    with log.open("w") as output:
        child = subprocess.Popen(
            [str(binaries / f"nixl-store-{name}"), *args],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            yield child
        finally:
            try:
                if child.poll() is None:
                    child.terminate()
                try:
                    child.wait(timeout=SHUTDOWN_TIMEOUT)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
                    raise
            finally:
                print(f"\n--- {log.name} (exit {child.returncode}) ---", flush=True)
                print(log.read_text(errors="replace"), end="", flush=True)


def wait_ready(child, probe, name):
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        require(
            child.poll() is None,
            f"{name} exited during startup ({child.returncode})",
        )
        result = probe()
        if result:
            return result
        time.sleep(0.05)
    raise TimeoutError(f"Timed out waiting for {name}")


def verify_client(child, sock):
    wait_ready(child, sock.is_socket, "NSClient socket")
    mappings = Path(f"/proc/{child.pid}/maps").read_text()
    require(_has_nixl_library(mappings), "real NIXL must be loaded")
    require(
        re.search(r"/libucp(?:-\w+)?\.so(?:\.\d+)*$", mappings, re.MULTILINE),
        "UCX is not loaded",
    )


def wait_for_peer_id(child, log):
    pattern = re.compile(r"registration completed .*\bpeer_id=(\d+)")
    registration = wait_ready(
        child,
        lambda: pattern.search(log.read_text(errors="replace")),
        "NSClient peer registration",
    )
    return int(registration.group(1))


def client(binaries, endpoint, sock, log):
    return service(
        binaries,
        "nsclient",
        ["--manager", endpoint, "--socket", str(sock), "--shutdown-grace", "5"],
        log,
    )


def connect(writer_ip, reader_ip, port):
    deadline = time.monotonic() + RENDEZVOUS_TIMEOUT
    while True:
        try:
            return socket.create_connection(
                (writer_ip, port), timeout=2, source_address=(reader_ip, 0)
            )
        except (ConnectionRefusedError, TimeoutError) as error:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Could not connect to writer at {writer_ip}:{port}",
                ) from error
            time.sleep(0.2)


@dataclass(frozen=True)
class Layout:
    hosts: tuple[str, str]
    node: str
    writer_ip: str
    reader_ip: str
    port: int
    run: str
    binaries: Path
    logs: Path

    @classmethod
    def from_env(cls):
        hosts = os.environ["NIXL_STORE_E2E_NODES"].split(",")
        node = os.environ["SLURMD_NODENAME"]
        require(
            len(hosts) == len(set(hosts)) == 2
            and all(re.fullmatch(r"[\w.-]+", host) for host in hosts),
            "NIXL_STORE_E2E_NODES must list two distinct Slurm hostnames",
        )
        require(
            node in hosts,
            f"Slurm node {node!r} is outside the test allocation {hosts!r}",
        )
        writer_ip, reader_ip = map(socket.gethostbyname, hosts)
        require(
            writer_ip != reader_ip,
            f"Slurm hostnames {hosts!r} resolve to the same address",
        )
        run_parts = (
            "python-cross-host",
            os.environ.get("CI_JOB_ID"),
            os.environ["SLURM_JOB_ID"],
        )
        run = "/".join(part for part in run_parts if part)
        seed = hashlib.sha256(run.encode()).digest()
        port = 49152 + int.from_bytes(seed[:2], "big") % 16384
        return cls(
            (hosts[0], hosts[1]),
            node,
            writer_ip,
            reader_ip,
            port,
            run,
            Path(os.environ["NIXL_STORE_E2E_BIN_DIR"]).resolve(),
            Path(os.environ["NIXL_STORE_E2E_LOG_DIR"]).resolve(),
        )


@contextmanager
def writer_peer(layout):
    with socket.create_server((layout.writer_ip, layout.port)) as listener:
        listener.settimeout(RENDEZVOUS_TIMEOUT)
        peer, address = listener.accept()
        with peer, peer.makefile("rb") as messages:
            require(
                address[0] == layout.reader_ip,
                f"Unexpected rendezvous peer: {address[0]}",
            )
            peer.settimeout(RENDEZVOUS_TIMEOUT)
            channel = Channel(peer, messages, layout.run)
            hello = channel.receive("ready")
            require(
                hello.get("node") == layout.hosts[1],
                f"Unexpected reader: {hello!r}",
            )
            yield channel
            if not channel.broken:
                channel.send("finish")
                channel.receive("finish")


def request(channel, step, log=None, **fields):
    channel.send(step, **fields)
    reply = channel.receive(step)
    if log is not None and "log" in reply:
        log.write_text(reply["log"])
    if "error_status" in reply:
        error = ns.StoreError(reply["error"])
        error.status = getattr(ns.Status, reply["error_status"])
        raise error
    if "error" in reply:
        raise RuntimeError(f"Reader failed during {step}:\n{reply['error']}")
    return reply


@dataclass(frozen=True)
class Readback:
    status: ns.Status
    destination_state: ns.DestinationState
    bytes_copied: int | None


class RemoteConnector:
    """Proxy for the Python Connector running on host B."""

    def __init__(self, channel):
        self.channel = channel

    def size_query(self, key):
        return request(self.channel, "size_query", key=key.hex())["size"]

    def get(self, key, dest):
        require(len(dest) <= MAX_GET_CAPACITY, "Reader destination is too large")
        reply = request(self.channel, "get", key=key.hex(), dest=dest.hex())
        data = bytes.fromhex(reply["dest"])
        require(
            len(data) == len(dest),
            "Reader returned a destination of a different length",
        )
        dest[:] = data
        return Readback(
            getattr(ns.Status, reply["status"]),
            getattr(ns.DestinationState, reply["destination_state"]),
            reply["bytes_copied"],
        )


@contextmanager
def reader_connector(layout, endpoint, namespace, log):
    require(
        re.fullmatch(rf"{re.escape(layout.writer_ip)}:[1-9]\d*", endpoint),
        f"Invalid Manager endpoint: {endpoint!r}",
    )
    with (
        tempfile.TemporaryDirectory(prefix="nixl-e2e-", dir="/tmp") as work,
        client(layout.binaries, endpoint, Path(work) / "store.sock", log) as local,
    ):
        sock = Path(work) / "store.sock"
        verify_client(local, sock)
        peer_id = wait_for_peer_id(local, log)
        store = ns.Connector.connect(str(sock), namespace)
        try:
            yield store, peer_id
            require(local.poll() is None, "Reader NSClient exited prematurely")
        finally:
            store.close()
    require(
        local.returncode == 0,
        f"Unexpected reader NSClient exit: {local.returncode}",
    )


def reader_log(log):
    if not log.exists():
        return ""
    with log.open("rb") as output:
        size = output.seek(0, os.SEEK_END)
        output.seek(max(0, size - READER_LOG_BYTES))
        if size > READER_LOG_BYTES:
            return "[earlier reader log omitted]\n" + output.read().decode(
                errors="replace",
            )
        return output.read().decode(errors="replace")


def enum_name(value: ns.Status | ns.DestinationState) -> str:
    # The native PyO3 enums expose Type.MEMBER as their string form.
    return str(value).rsplit(".", 1)[-1]


def reader_requests(layout, channel):
    channel.send("ready", node=layout.node)
    store = None
    with tempfile.TemporaryDirectory(prefix="nixl-e2e-", dir="/tmp") as work:
        log = Path(work) / "reader-nsclient.log"
        with ExitStack() as active:
            while True:
                message = channel.receive()
                step = message["step"]
                if step == "finish":
                    require(
                        store is None,
                        "Reader Connector still active at session end",
                    )
                    channel.send("finish")
                    return
                reply = {}
                try:
                    if step == "start":
                        require(store is None, "Reader already started")
                        log.unlink(missing_ok=True)
                        store, peer_id = active.enter_context(
                            reader_connector(
                                layout,
                                message["endpoint"],
                                bytes.fromhex(message["namespace"]),
                                log,
                            )
                        )
                        reply["peer_id"] = peer_id
                    elif step == "stop":
                        require(store is not None, "Reader is not running")
                        try:
                            active.close()
                        finally:
                            store = None
                    else:
                        require(store is not None, "Reader is not running")
                        key = bytes.fromhex(message["key"])
                        if step == "size_query":
                            reply["size"] = store.size_query(key)
                        elif step == "get":
                            require(
                                len(message["dest"]) <= 2 * MAX_GET_CAPACITY,
                                "Reader destination is too large",
                            )
                            dest = bytearray.fromhex(message["dest"])
                            result = store.get(key, dest)
                            reply.update(
                                status=enum_name(result.status),
                                destination_state=enum_name(result.destination_state),
                                bytes_copied=result.bytes_copied,
                                dest=dest.hex(),
                            )
                        else:
                            raise RuntimeError(f"Unknown reader command {step!r}")
                except ns.StoreError as error:
                    reply.update(error=str(error), error_status=enum_name(error.status))
                except Exception:
                    reply["error"] = traceback.format_exc()
                if step == "stop" or (step == "start" and "error" in reply):
                    reply["log"] = reader_log(log)
                channel.send(step, **reply)


def check_writer_shutdown(
    manager_exit,
    manager_log,
    writer_exit,
    writer_log,
    *,
    writer_peer_id,
    reader_peer_id,
):
    manager_output = manager_log.read_text(errors="replace")
    business_log = "nixl_store_manager::business: "
    cleanup_errors = (
        business_log + "business worker panicked",
        business_log + "business shutdown failed",
        business_log + "RPC shutdown after a business failure failed",
        "nixl_store_manager::rpc::tcp::transport: connection task failed during shutdown",
    )
    require(
        not any(message in manager_output for message in cleanup_errors),
        f"Manager cleanup failed; see {manager_log}",
    )

    # The business worker records the failure before SIGTERM can win in main.
    failure_message = "business service failed and stopped; restart the deployment"
    reason = next(
        (
            line.partition(" reason=")[2]
            for line in manager_output.splitlines()
            if business_log + failure_message in line
        ),
        None,
    )
    tcp_eof = "peer closed the TCP connection"
    peer_eof = "registered peer Some(PeerId({})) disconnected: " + tcp_eof
    reader_eof = peer_eof.format(reader_peer_id)
    reader_closed = reader_peer_id is not None and reason == reader_eof
    writer_closed = reason == peer_eof.format(writer_peer_id)
    require(
        (manager_exit == 0 and reason is None)
        or (manager_exit in (0, 1) and (reader_closed or writer_closed)),
        f"Unexpected Manager exit {manager_exit}; see {manager_log}",
    )

    if manager_exit == 0:
        transport_log = "nixl_store_manager::rpc::tcp::transport: "
        registrations = re.findall(
            rf"{transport_log}registration completed peer_id=(\d+) rpc_session=(\d+)",
            manager_output,
        )
        sessions = {
            session
            for peer, session in registrations
            if int(peer) in (writer_peer_id, reader_peer_id)
        }
        failures = re.findall(
            rf"(?m){transport_log}connection ended rpc_session=(\d+) error=(.+)$",
            manager_output,
        )
        for session, error in failures:
            require(
                session not in sessions or error == tcp_eof,
                f"Manager transport failed: {error}; see {manager_log}",
            )

    writer_output = writer_log.read_text(errors="replace")
    writer_failure = re.search(
        r"(?m)nixl_store_nsclient::rpc: connection failed .* "
        r"error=(.+) retry=false$",
        writer_output,
    )
    manager_closed = writer_failure is not None and writer_failure.group(1) == tcp_eof
    if writer_exit == 0:
        require(
            writer_failure is None or (reader_closed and manager_closed),
            f"Unexpected writer NSClient exit 0; see {writer_log}",
        )
        return
    manager_loss = (
        "NSClient stopped after a failure error=the Manager connection failed: "
        "Manager RPC worker stopped"
    )
    require(
        writer_exit == 1
        and reader_closed
        and manager_closed
        and any(line.endswith(manager_loss) for line in writer_output.splitlines()),
        f"Unexpected writer NSClient exit {writer_exit}; see {writer_log}",
    )


def main():
    layout = Layout.from_env()
    if layout.node == layout.hosts[0]:
        layout.logs.mkdir(parents=True, exist_ok=True)
        os.execv(
            sys.executable,
            [
                sys.executable,
                "-I",
                "-m",
                "pytest",
                "-s",
                f"--junitxml={layout.logs / 'pytest.xml'}",
                str(Path(__file__).resolve().parents[1] / "cross_host"),
            ],
        )
    with (
        connect(layout.writer_ip, layout.reader_ip, layout.port) as peer,
        peer.makefile("rb") as messages,
    ):
        peer.settimeout(READER_IDLE_TIMEOUT)
        reader_requests(layout, Channel(peer, messages, layout.run))


if __name__ == "__main__":
    main()
