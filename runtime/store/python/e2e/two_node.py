# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write on the first Slurm node and read on the second using the installed wheel."""

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import nixl_store as ns

if TYPE_CHECKING or __package__:
    from ._nixl_runtime import _has_nixl_library
else:
    # Python -I omits the script directory. Expose just this test directory for the import.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from _nixl_runtime import _has_nixl_library
    finally:
        sys.path.pop(0)

STARTUP_TIMEOUT = 30
RENDEZVOUS_TIMEOUT = 90
SHUTDOWN_TIMEOUT = 15
KEY = b"two-node\0\xff"
TAIL = b"?" * 13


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
            child.poll() is None, f"{name} exited during startup ({child.returncode})"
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


def client(binaries, endpoint, sock, log):
    return service(
        binaries,
        "nsclient",
        ["--manager", endpoint, "--socket", str(sock), "--shutdown-grace", "5"],
        log,
    )


def send(peer, run, step, **fields):
    peer.sendall(json.dumps(dict(run=run, step=step, **fields)).encode() + b"\n")


def receive(messages, run, step):
    line = messages.readline(4096)
    require(line.endswith(b"\n"), f"Incomplete rendezvous message for {step}")
    message = json.loads(line)
    require(
        isinstance(message, dict)
        and message.get("run") == run
        and message.get("step") == step,
        f"Unexpected rendezvous message for {step}",
    )
    return message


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
                    f"Could not connect to writer at {writer_ip}:{port}"
                ) from error
            time.sleep(0.2)


def write_and_verify(binaries, logs, sock, peer, run, hosts, writer_ip, payload):
    with peer.makefile("rb") as messages:
        hello = receive(messages, run, "ready")
        require(
            hello.get("node") == hosts[1],
            f"Unexpected reader node: {hello.get('node')!r}",
        )
        manager_log = logs / "manager.log"
        with service(
            binaries, "manager", ["--listen", f"{writer_ip}:0"], manager_log
        ) as manager:
            address = re.compile(rf"listen_addr=({re.escape(writer_ip)}:[1-9]\d*)\b")
            endpoint = wait_ready(
                manager,
                lambda: address.search(manager_log.read_text(errors="replace")),
                "Manager listener",
            ).group(1)
            writer_log = logs / "writer-nsclient.log"
            with client(binaries, endpoint, sock, writer_log) as local:
                verify_client(local, sock)
                store = ns.Connector.connect(str(sock), run.encode())
                try:
                    result = store.put(KEY, payload)
                    require(
                        result.status == ns.Status.COMPLETED,
                        f"PUT failed: {result.status}",
                    )
                finally:
                    store.close()

                print(f"{hosts[0]} PUT completed for {len(payload)} bytes", flush=True)
                send(peer, run, "written", endpoint=endpoint)
                proof = receive(messages, run, "read")
                digest = hashlib.sha256(payload).hexdigest()
                require(
                    (proof.get("node"), proof.get("sha256"), proof.get("bytes"))
                    == (hosts[1], digest, len(payload)),
                    f"Unexpected reader proof: {proof!r}",
                )
                reader_peer = proof.get("peer_id")
                require(
                    type(reader_peer) is int and reader_peer > 0,
                    f"Invalid reader peer ID: {reader_peer!r}",
                )
                require(
                    manager.poll() is None,
                    "Manager exited before reader acknowledgement",
                )
                require(
                    local.poll() is None,
                    "Writer NSClient exited before reader acknowledgement",
                )
                send(peer, run, "verified")
                receive(messages, run, "stopped")

                # Registered peer loss stops Manager under the current native policy.
                status = manager.wait(timeout=SHUTDOWN_TIMEOUT)
                disconnect = f"registered peer Some(PeerId({reader_peer})) disconnected"
                require(
                    status == 1
                    and disconnect in manager_log.read_text(errors="replace"),
                    f"Manager did not report the reader disconnect: exit {status}",
                )
                status = local.wait(timeout=SHUTDOWN_TIMEOUT)
                manager_loss = (
                    "NSClient stopped after a failure error=the Manager connection failed: "
                    "Manager RPC worker stopped"
                )
                require(
                    status == 1
                    and manager_loss in writer_log.read_text(errors="replace"),
                    f"Unexpected writer NSClient exit after Manager shutdown: {status}",
                )
    summary = {
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "ci_job_id": os.environ["CI_JOB_ID"],
        "writer": hosts[0],
        "reader": hosts[1],
        "bytes": len(payload),
        "sha256": digest,
    }
    (logs / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def read_and_verify(binaries, sock, peer, run, node, writer_ip, payload):
    with peer.makefile("rb") as messages:
        send(peer, run, "ready", node=node)
        endpoint = receive(messages, run, "written").get("endpoint")
        require(
            isinstance(endpoint, str)
            and re.fullmatch(rf"{re.escape(writer_ip)}:[1-9]\d*", endpoint),
            f"Invalid Manager endpoint: {endpoint!r}",
        )
        reader_log = sock.parent / "reader-nsclient.log"
        with client(binaries, endpoint, sock, reader_log) as local:
            verify_client(local, sock)
            peer_id_pattern = re.compile(r"registration completed .*\bpeer_id=(\d+)")
            registration = wait_ready(
                local,
                lambda: peer_id_pattern.search(reader_log.read_text(errors="replace")),
                "reader NSClient peer ID",
            )
            target = bytearray(b"?" * (len(payload) + len(TAIL)))
            store = ns.Connector.connect(str(sock), run.encode())
            try:
                result = store.get(KEY, target)
                require(
                    result.status == ns.Status.COMPLETED, f"GET failed: {result.status}"
                )
                require(
                    result.destination_state == ns.DestinationState.COMPLETE,
                    f"Invalid GET destination state: {result.destination_state}",
                )
                require(
                    result.bytes_copied == len(payload),
                    f"Invalid GET length: {result.bytes_copied}",
                )
                require(
                    target[: len(payload)] == payload, "GET payload differs from PUT"
                )
                require(
                    target[len(payload) :] == TAIL, "GET changed the destination tail"
                )
            finally:
                store.close()

            digest = hashlib.sha256(target[: len(payload)]).hexdigest()
            print(
                f"{node} GET verified {result.bytes_copied} bytes, SHA-256 {digest}",
                flush=True,
            )
            send(
                peer,
                run,
                "read",
                node=node,
                sha256=digest,
                bytes=result.bytes_copied,
                peer_id=int(registration.group(1)),
            )
            receive(messages, run, "verified")
            require(
                local.poll() is None, "Reader NSClient exited before acknowledgement"
            )
        require(
            local.returncode == 0,
            f"Unexpected reader NSClient exit: {local.returncode}",
        )
        send(peer, run, "stopped")


def main():
    hosts = os.environ["NIXL_STORE_E2E_NODES"].split(",")
    node = os.environ["SLURMD_NODENAME"]
    require(
        len(hosts) == len(set(hosts)) == 2
        and all(re.fullmatch(r"[\w.-]+", host) for host in hosts),
        "NIXL_STORE_E2E_NODES must list two distinct Slurm hostnames",
    )
    require(
        node in hosts, f"Slurm node {node!r} is outside the test allocation {hosts!r}"
    )
    writer_ip, reader_ip = map(socket.gethostbyname, hosts)
    require(
        writer_ip != reader_ip, f"Slurm hostnames {hosts!r} resolve to the same address"
    )

    binaries = Path(os.environ["NIXL_STORE_E2E_BIN_DIR"]).resolve()
    run = f"python-two-node/{os.environ['CI_JOB_ID']}/{os.environ['SLURM_JOB_ID']}"
    seed = hashlib.sha256(run.encode()).digest()
    port = 49152 + int.from_bytes(seed[:2], "big") % 16384
    payload = bytes(range(256)) * 17 + seed

    with tempfile.TemporaryDirectory(prefix="nixl-e2e-", dir="/tmp") as work:
        sock = Path(work) / "store.sock"
        if node == hosts[0]:
            logs = Path(os.environ["NIXL_STORE_E2E_LOG_DIR"])
            logs.mkdir(parents=True, exist_ok=True)
            with socket.create_server((writer_ip, port)) as listener:
                listener.settimeout(RENDEZVOUS_TIMEOUT)
                peer, address = listener.accept()
                with peer:
                    require(
                        address[0] == reader_ip,
                        f"Unexpected rendezvous peer: {address[0]}",
                    )
                    peer.settimeout(RENDEZVOUS_TIMEOUT)
                    write_and_verify(
                        binaries, logs, sock, peer, run, hosts, writer_ip, payload
                    )
        else:
            with connect(writer_ip, reader_ip, port) as peer:
                peer.settimeout(RENDEZVOUS_TIMEOUT)
                read_and_verify(binaries, sock, peer, run, node, writer_ip, payload)


if __name__ == "__main__":
    main()
