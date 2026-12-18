# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The real-service fixture accepts wheel and in-tree NIXL libraries."""

from types import SimpleNamespace

import pytest

from . import cross_host
from ._nixl_runtime import _has_nixl_library


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("/opt/lib/libnixl_capi.so", True),
        ("/opt/lib/libnixl_capi.so.1.5", True),
        ("/opt/local build/libnixl.so", True),
        ("/opt/lib/libnixl.so.1", True),
        ("/opt/lib/libnixl.so.1.5.0 (deleted)", True),
        ("/opt/libnixl.so/libunrelated.so", False),
        ("/opt/lib/notlibnixl_capi.so", False),
        ("/opt/lib/libnixl_capi.so.backup", False),
        ("/opt/lib/libnixl_build.so", False),
        ("[anon:libnixl.so]", False),
    ],
)
def test_nixl_mapping_requires_a_native_library_basename(path, expected):
    maps = (
        "00001000-00002000 rw-p 00000000 00:00 0\n"
        f"00003000-00004000 r-xp 00000000 08:01 42 {path}\n"
    )
    assert _has_nixl_library(maps) is expected


def test_cross_host_accepts_in_tree_nixl(tmp_path, monkeypatch):
    maps = tmp_path / "maps"
    maps.write_text(
        "00001000-00002000 r-xp 00000000 08:01 42 /opt/lib/libnixl.so.1.5\n"
        "00002000-00003000 r-xp 00000000 08:01 43 /opt/lib/libucp.so.0\n"
    )
    monkeypatch.setattr(cross_host, "Path", lambda _: maps)
    child = SimpleNamespace(pid=42, poll=lambda: None, returncode=None)
    socket = SimpleNamespace(is_socket=lambda: True)

    cross_host.verify_client(child, socket)


def test_cross_host_layout_without_gitlab_job_id(monkeypatch, tmp_path):
    monkeypatch.delenv("CI_JOB_ID", raising=False)
    monkeypatch.setenv("SLURM_JOB_ID", "8731")
    monkeypatch.setenv("NIXL_STORE_E2E_NODES", "127.0.0.1,127.0.0.2")
    monkeypatch.setenv("NIXL_STORE_E2E_BIN_DIR", str(tmp_path))
    monkeypatch.setenv("NIXL_STORE_E2E_LOG_DIR", str(tmp_path))

    monkeypatch.setenv("SLURMD_NODENAME", "127.0.0.1")
    writer = cross_host.Layout.from_env()
    monkeypatch.setenv("SLURMD_NODENAME", "127.0.0.2")
    reader = cross_host.Layout.from_env()

    assert writer.run == reader.run == "python-cross-host/8731"
    assert writer.port == reader.port


_MANAGER_FAILURE = (
    "ERROR nixl_store_manager::business: business service failed and stopped; "
    "restart the deployment"
)
_MANAGER_PEER_LOSS = (
    _MANAGER_FAILURE + " reason=registered peer Some(PeerId({peer_id})) "
    "disconnected: peer closed the TCP connection"
)
_WRITER_TCP_EOF = (
    "ERROR nixl_store_nsclient::rpc: connection failed manager_addr=127.0.0.1:8080 "
    "phase=Active { peer_id: PeerId(1), session_id: RpcSessionId(1) } "
    "error=peer closed the TCP connection retry=false\n"
)
_WRITER_MANAGER_LOSS = (
    "NSClient stopped after a failure error=the Manager connection failed: "
    "Manager RPC worker stopped"
)


def _check_shutdown(
    tmp_path,
    *,
    manager_exit=0,
    manager_output="",
    writer_exit=0,
    writer_output="",
):
    manager_log = tmp_path / "manager.log"
    manager_log.write_text(manager_output)
    writer_log = tmp_path / "writer.log"
    writer_log.write_text(writer_output)

    cross_host.check_writer_shutdown(
        manager_exit,
        manager_log,
        writer_exit,
        writer_log,
        writer_peer_id=1,
        reader_peer_id=2,
    )


def test_cross_host_accepts_clean_shutdown(tmp_path):
    _check_shutdown(tmp_path)


@pytest.mark.parametrize("manager_exit", [0, 1])
def test_cross_host_accepts_writer_exit_after_reader_disconnect(tmp_path, manager_exit):
    _check_shutdown(
        tmp_path,
        manager_exit=manager_exit,
        manager_output=_MANAGER_PEER_LOSS.format(peer_id=2),
        writer_exit=1,
        writer_output=_WRITER_TCP_EOF + _WRITER_MANAGER_LOSS,
    )


def test_cross_host_accepts_manager_exit_after_clean_writer_shutdown(tmp_path):
    _check_shutdown(
        tmp_path,
        manager_exit=1,
        manager_output=_MANAGER_PEER_LOSS.format(peer_id=1),
    )


@pytest.mark.parametrize(
    "manager_output",
    [
        pytest.param(
            _MANAGER_FAILURE + " peer_id=2 rpc_session=2 reason=unexpected failure",
            id="manager-shutdown-error",
        ),
        pytest.param(
            _MANAGER_PEER_LOSS.format(peer_id=2).replace(
                "peer closed the TCP connection",
                "message session differs from active session",
            ),
            id="known-peer-protocol-error",
        ),
        pytest.param(
            _MANAGER_PEER_LOSS.format(peer_id=3),
            id="unrelated-peer",
        ),
    ],
)
@pytest.mark.parametrize("manager_exit", [0, 1])
def test_cross_host_rejects_manager_failure(tmp_path, manager_exit, manager_output):
    with pytest.raises(RuntimeError, match="Unexpected Manager exit"):
        _check_shutdown(
            tmp_path,
            manager_exit=manager_exit,
            manager_output=manager_output,
        )


@pytest.mark.parametrize(
    "cleanup_error",
    [
        pytest.param(
            "ERROR nixl_store_manager::business: business worker panicked",
            id="business-worker-panic",
        ),
        pytest.param(
            "ERROR nixl_store_manager::business: business shutdown failed error=worker panicked",
            id="business-shutdown-error",
        ),
        pytest.param(
            "ERROR nixl_store_manager::business: RPC shutdown after a business failure failed",
            id="rpc-shutdown-error",
        ),
        pytest.param(
            "WARN nixl_store_manager::rpc::tcp::transport: connection task failed during shutdown",
            id="connection-task-error",
        ),
    ],
)
def test_cross_host_rejects_manager_cleanup_failure(tmp_path, cleanup_error):
    manager_output = _MANAGER_PEER_LOSS.format(peer_id=2) + "\n" + cleanup_error
    with pytest.raises(RuntimeError, match="Manager cleanup failed"):
        _check_shutdown(tmp_path, manager_output=manager_output)


def test_cross_host_rejects_unexplained_nonzero_manager_exit(tmp_path):
    with pytest.raises(RuntimeError, match="Unexpected Manager exit 1"):
        _check_shutdown(tmp_path, manager_exit=1)


def test_cross_host_rejects_writer_shutdown_error(tmp_path):
    with pytest.raises(RuntimeError, match="Unexpected writer NSClient exit 1"):
        _check_shutdown(
            tmp_path,
            manager_exit=1,
            manager_output=_MANAGER_PEER_LOSS.format(peer_id=2),
            writer_exit=1,
            writer_output="operations outlived the shutdown grace period; exiting",
        )


def test_cross_host_rejects_writer_exit_after_writer_disconnect(tmp_path):
    with pytest.raises(RuntimeError, match="Unexpected writer NSClient exit 1"):
        _check_shutdown(
            tmp_path,
            manager_exit=1,
            manager_output=_MANAGER_PEER_LOSS.format(peer_id=1),
            writer_exit=1,
            writer_output=_WRITER_TCP_EOF + _WRITER_MANAGER_LOSS,
        )


def test_cross_host_rejects_writer_protocol_error_after_reader_disconnect(tmp_path):
    writer_output = _WRITER_TCP_EOF.replace(
        "peer closed the TCP connection",
        "response session differs from active session",
    )
    with pytest.raises(RuntimeError, match="Unexpected writer NSClient exit 1"):
        _check_shutdown(
            tmp_path,
            manager_exit=1,
            manager_output=_MANAGER_PEER_LOSS.format(peer_id=2),
            writer_exit=1,
            writer_output=writer_output + _WRITER_MANAGER_LOSS,
        )


def test_cross_host_rejects_manager_transport_error_on_exit_zero(tmp_path):
    manager_output = (
        "INFO nixl_store_manager::rpc::tcp::transport: "
        "registration completed peer_id=2 rpc_session=9\n"
        "ERROR nixl_store_manager::rpc::tcp::transport: "
        "connection ended rpc_session=9 error=message session differs from active session\n"
    )
    with pytest.raises(RuntimeError, match="Manager transport failed"):
        _check_shutdown(tmp_path, manager_output=manager_output)


def test_cross_host_rejects_writer_rpc_error_on_exit_zero(tmp_path):
    writer_output = _WRITER_TCP_EOF.replace(
        "peer closed the TCP connection",
        "response session differs from active session",
    )
    with pytest.raises(RuntimeError, match="Unexpected writer NSClient exit 0"):
        _check_shutdown(
            tmp_path,
            manager_output=_MANAGER_PEER_LOSS.format(peer_id=2),
            writer_output=writer_output,
        )
