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

"""Tier-0 pure-CPU mock unit tests for ``src/api/python/_api.py``.

Mocks ``nixl._bindings`` in an isolated synthetic package so every Python
wrapper path runs without compiled native bindings, GPUs, UCX, or etcd, and
never leaks mocked modules into real-binding tests.
"""

from __future__ import annotations

import gc
import importlib.util
import sys
import types
from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.cpu_fast

ROOT = Path(__file__).resolve().parents[2]
PY_API_DIR = ROOT / "src" / "api" / "python"


# ---------------------------------------------------------------------------
# Picklable fake native types mirroring src/bindings/python/nixl_bindings.cpp
# ---------------------------------------------------------------------------


class FakeNixlNotPostedError(RuntimeError):
    pass


class FakeNixlInvalidParamError(RuntimeError):
    pass


class FakeNixlBackendError(RuntimeError):
    pass


class FakeNixlNotFoundError(RuntimeError):
    pass


class FakeNixlMismatchError(RuntimeError):
    pass


class FakeNixlNotAllowedError(RuntimeError):
    pass


class FakeNixlRepostActiveError(RuntimeError):
    pass


class FakeNixlUnknownError(RuntimeError):
    pass


class FakeNixlNotSupportedError(RuntimeError):
    pass


class FakeNixlRemoteDisconnectError(RuntimeError):
    pass


class FakeNixlCancelledError(RuntimeError):
    pass


class FakeNixlNoTelemetryError(RuntimeError):
    pass


class _StubNdArray:
    """Minimal 2D ndarray stub used only when real ``numpy`` is absent."""

    def __init__(self, rows: list[list[int]], dtype: str = "uint64"):
        self._rows = [list(r) for r in rows]
        self.dtype = dtype
        if not self._rows:
            self.ndim = 1
            self.shape: tuple[int, ...] = (0,)
        elif isinstance(self._rows[0], list):
            self.ndim = 2
            self.shape = (len(self._rows), len(self._rows[0]))
        else:
            self.ndim = 1
            self.shape = (len(self._rows),)

    @classmethod
    def empty_2d(cls, rows: int, cols: int, dtype: str = "uint64") -> _StubNdArray:
        arr = cls.__new__(cls)
        arr._rows = [[0] * cols for _ in range(rows)]
        arr.dtype = dtype
        arr.ndim = 2
        arr.shape = (rows, cols)
        return arr

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            r, c = idx
            if c == slice(None):
                return self._rows[r]
            return self._rows[r][c]
        return self._rows[idx]

    def __setitem__(self, idx, value):
        if isinstance(idx, tuple):
            r, c = idx
            if c == slice(None):
                self._rows[r] = list(value)
                return
            self._rows[r][c] = value
            return
        self._rows[idx] = value

    def tolist(self):
        return [list(r) if isinstance(r, list) else r for r in self._rows]

    @property
    def __array_interface__(self) -> dict[str, Any]:
        return {
            "shape": self.shape,
            "typestr": "<u8" if self.dtype == "uint64" else "<i8",
            "version": 3,
        }


def _make_stub_numpy() -> types.ModuleType:
    mod = types.ModuleType("numpy")
    mod.ndarray = _StubNdArray  # type: ignore[attr-defined]
    mod.uint64 = "uint64"  # type: ignore[attr-defined]
    mod.int64 = "int64"  # type: ignore[attr-defined]
    mod.float64 = "float64"  # type: ignore[attr-defined]

    def _zeros(shape, dtype="uint64"):
        if isinstance(shape, tuple) and len(shape) == 2:
            return _StubNdArray.empty_2d(shape[0], shape[1], dtype=dtype)
        return _StubNdArray([0] * int(shape), dtype=dtype)

    mod.zeros = _zeros  # type: ignore[attr-defined]
    return mod


class _FakeDListBase:
    """Picklable descriptor list stub matching nixlReg/Xfer/RemoteDList."""

    def __init__(self, mem_type: int, descs=None):
        self._mem_type = mem_type
        if descs is None:
            self._descs: list[tuple] = []
        elif isinstance(descs, list):
            self._descs = [tuple(d) for d in descs]
        elif hasattr(descs, "tolist"):
            self._descs = [tuple(int(x) for x in row) for row in descs.tolist()]
        else:
            self._descs = list(descs)

    def getType(self) -> int:
        return self._mem_type

    def descCount(self) -> int:
        return len(self._descs)

    def isEmpty(self) -> bool:
        return len(self._descs) == 0

    def addDesc(self, desc: tuple) -> None:
        self._descs.append(tuple(desc))

    def remDesc(self, idx: int) -> None:
        del self._descs[idx]

    def clear(self) -> None:
        self._descs.clear()

    def __len__(self) -> int:
        return len(self._descs)

    def __getitem__(self, idx: int) -> tuple:
        return self._descs[idx]

    def __iter__(self):
        return iter(self._descs)

    def __eq__(self, other: object) -> bool:
        return (
            type(self) is type(other)
            and self._mem_type == other._mem_type  # type: ignore[attr-defined]
            and self._descs == other._descs  # type: ignore[attr-defined]
        )


class FakeRegDList(_FakeDListBase):
    pass


class FakeXferDList(_FakeDListBase):
    pass


class FakeRemoteDList(_FakeDListBase):
    pass


class FakeAgentConfig:
    def __init__(self):
        self.useProgThread = True
        self.useListenThread = False
        self.listenPort = 8888
        self.syncMode = 0
        self.pthrDelay = 0
        self.lthrDelay = 100000
        self.captureTelemetry = False


class FakeXferTelemetry:
    def __init__(
        self,
        start_time: int = 1000,
        post_duration: int = 10,
        xfer_duration: int = 50,
        total_bytes: int = 4096,
        desc_count: int = 2,
    ):
        self.startTime = start_time
        self.postDuration = post_duration
        self.xferDuration = xfer_duration
        self.totalBytes = total_bytes
        self.descCount = desc_count


class FakeXferTraceInfo:
    def __init__(
        self,
        request_id: int = 42,
        execution: int = 1,
        traceparent: str = "00-0123456789abcdef0123456789abcdef-0123456789abcdef-03",
    ):
        self.requestId = request_id
        self.execution = execution
        self.traceparent = traceparent


class FakeNativeAgent:
    """In-memory mock of ``nixl._bindings.nixlAgent``."""

    # Class-level defaults reset before every test by the ``mock_env`` fixture.
    default_plugins: list[str] = ["UCX", "POSIX"]
    default_plugin_params: dict[str, tuple[dict[str, str], list[str]]] = {}
    default_capabilities: dict[str, list[str]] = {}
    failing_plugin_params: set[str] = set()
    instances: list[FakeNativeAgent] = []

    def __init__(self, agent_name: str, agent_config: FakeAgentConfig):
        if not agent_name:
            raise ValueError("Agent name cannot be empty")
        self.agent_name = agent_name
        self.agent_config = agent_config
        self.calls: list[tuple[str, tuple]] = []
        self._next_handle = 0x1000
        self._backend_handles: dict[str, int] = {}
        self._handle_to_backend: dict[int, str] = {}
        self.avail_plugins = list(self.default_plugins)
        self.plugin_params = dict(self.default_plugin_params)
        self.capabilities = dict(self.default_capabilities)
        self.failing_params = set(self.failing_plugin_params)
        self.pending_notifs: dict[str, list[bytes]] = {}
        self.loaded_remotes: set[str] = set()
        self.post_status: int = 0  # NIXL_SUCCESS
        self.xfer_status: int = 0  # NIXL_SUCCESS
        self.cost_result: tuple[int, int, int] = (120, 15, 0)
        self.telemetry_result = FakeXferTelemetry()
        self.trace_info_result: FakeXferTraceInfo | None = FakeXferTraceInfo()
        self.query_mem_result: list[dict[str, str] | None] = []
        self.xfer_backend_handle: int | None = None
        self.release_xfer_error: Exception | None = None
        self.release_dlist_error: Exception | None = None
        self.invalidate_remote_status: int = 0  # NIXL_SUCCESS
        self.check_remote_status: int = 0  # NIXL_SUCCESS
        FakeNativeAgent.instances.append(self)

    def _alloc_handle(self) -> int:
        handle = self._next_handle
        self._next_handle += 0x10
        return handle

    def getAvailPlugins(self) -> list[str]:
        self.calls.append(("getAvailPlugins", ()))
        return list(self.avail_plugins)

    def getPluginParams(self, plugin: str) -> tuple[dict[str, str], list[str]]:
        self.calls.append(("getPluginParams", (plugin,)))
        if plugin in self.failing_params:
            raise RuntimeError(f"failed params for {plugin}")
        return self.plugin_params.get(plugin, ({"opt": "default"}, ["DRAM"]))

    def createBackend(self, backend: str, init_params: dict[str, str]) -> int:
        self.calls.append(("createBackend", (backend, dict(init_params))))
        if backend not in self.avail_plugins:
            raise FakeNixlNotFoundError(f"Unknown backend: {backend}")
        handle = self._alloc_handle()
        self._backend_handles[backend] = handle
        self._handle_to_backend[handle] = backend
        return handle

    def getBackendParams(self, b_handle: int) -> tuple[dict[str, str], list[str]]:
        self.calls.append(("getBackendParams", (b_handle,)))
        name = self._handle_to_backend[b_handle]
        return self.plugin_params.get(name, ({"initialized": "1"}, ["DRAM"]))

    def getBackendCapabilities(self, b_handle: int) -> list[str]:
        self.calls.append(("getBackendCapabilities", (b_handle,)))
        name = self._handle_to_backend[b_handle]
        return self.capabilities.get(name, ["LOCAL", "REMOTE"])

    def registerMem(self, reg_descs, handles: list[int]) -> int:
        self.calls.append(("registerMem", (reg_descs, list(handles))))
        return 0

    def deregisterMem(self, dereg_descs, handles: list[int]) -> int:
        self.calls.append(("deregisterMem", (dereg_descs, list(handles))))
        return 0

    def queryMem(self, reg_descs, b_handle: int):
        self.calls.append(("queryMem", (reg_descs, b_handle)))
        return list(self.query_mem_result)

    def makeConnection(self, remote_agent, handles: list[int]) -> int:
        self.calls.append(("makeConnection", (remote_agent, list(handles))))
        return 0

    def prepXferDlist(self, *args) -> int:
        self.calls.append(("prepXferDlist", args))
        return self._alloc_handle()

    def releasedDlistH(self, handle: int) -> int:
        self.calls.append(("releasedDlistH", (handle,)))
        if self.release_dlist_error is not None:
            raise self.release_dlist_error
        return 0

    def estimateXferCost(self, req_handle: int) -> tuple[int, int, int]:
        self.calls.append(("estimateXferCost", (req_handle,)))
        return self.cost_result

    def makeXferReq(
        self,
        op,
        local_side,
        local_indices,
        remote_side,
        remote_indices,
        notif_msg,
        handles,
        skip_desc_merge,
    ) -> int:
        self.calls.append(
            (
                "makeXferReq",
                (
                    op,
                    local_side,
                    local_indices,
                    remote_side,
                    remote_indices,
                    notif_msg,
                    list(handles),
                    skip_desc_merge,
                ),
            )
        )
        return self._alloc_handle()

    def createXferReq(
        self, op, local_descs, remote_descs, remote_agent, notif_msg, handles
    ) -> int:
        self.calls.append(
            (
                "createXferReq",
                (op, local_descs, remote_descs, remote_agent, notif_msg, list(handles)),
            )
        )
        return self._alloc_handle()

    def postXferReq(self, handle: int, notif_msg=b"") -> int:
        self.calls.append(("postXferReq", (handle, notif_msg)))
        return self.post_status

    def getXferStatus(self, handle: int) -> int:
        self.calls.append(("getXferStatus", (handle,)))
        return self.xfer_status

    def getXferTelemetry(self, handle: int) -> FakeXferTelemetry:
        self.calls.append(("getXferTelemetry", (handle,)))
        return self.telemetry_result

    def getXferTraceInfo(self, handle: int) -> FakeXferTraceInfo | None:
        self.calls.append(("getXferTraceInfo", (handle,)))
        return self.trace_info_result

    def queryXferBackend(self, handle: int) -> int:
        self.calls.append(("queryXferBackend", (handle,)))
        if self.xfer_backend_handle is not None:
            return self.xfer_backend_handle
        return next(iter(self._handle_to_backend))

    def cancelXferReq(self, handle: int) -> None:
        self.calls.append(("cancelXferReq", (handle,)))

    def releaseXferReq(self, handle: int) -> int:
        self.calls.append(("releaseXferReq", (handle,)))
        if self.release_xfer_error is not None:
            raise self.release_xfer_error
        return 0

    def prepMemView(self, dlist, handles: list[int]) -> int:
        self.calls.append(("prepMemView", (dlist, list(handles))))
        return self._alloc_handle()

    def releaseMemView(self, mvh: int) -> None:
        self.calls.append(("releaseMemView", (mvh,)))

    def getNotifs(
        self, notif_map: dict[str, list[bytes]], handles: list[int]
    ) -> dict[str, list[bytes]]:
        self.calls.append(("getNotifs", (dict(notif_map), list(handles))))
        for agent, msgs in self.pending_notifs.items():
            notif_map.setdefault(agent, []).extend(msgs)
        self.pending_notifs.clear()
        return notif_map

    def genNotif(self, remote_agent, notif_msg, *extra) -> int:
        self.calls.append(("genNotif", (remote_agent, notif_msg, *extra)))
        return 0

    def getLocalMD(self) -> bytes:
        self.calls.append(("getLocalMD", ()))
        return f"md:{self.agent_name}".encode()

    def getLocalPartialMD(self, descs, inc_conn_info: bool, handles: list[int]) -> bytes:
        self.calls.append(("getLocalPartialMD", (descs, inc_conn_info, list(handles))))
        return f"partial:{self.agent_name}:{inc_conn_info}".encode()

    def loadRemoteMD(self, metadata: bytes) -> bytes:
        self.calls.append(("loadRemoteMD", (metadata,)))
        peer = metadata.decode().split(":", 1)[-1]
        self.loaded_remotes.add(peer)
        return peer.encode()

    def invalidateRemoteMD(self, agent) -> int:
        self.calls.append(("invalidateRemoteMD", (agent,)))
        name = agent.decode() if isinstance(agent, bytes) else agent
        if name == self.agent_name:
            raise FakeNixlInvalidParamError("cannot remove self")
        self.loaded_remotes.discard(name)
        return self.invalidate_remote_status

    def sendLocalMD(self, ip_addr: str, port: int) -> None:
        self.calls.append(("sendLocalMD", (ip_addr, port)))

    def sendLocalPartialMD(
        self, descs, inc_conn_info: bool, handles: list[int], ip_addr: str, port: int, label: str
    ) -> None:
        self.calls.append(
            (
                "sendLocalPartialMD",
                (descs, inc_conn_info, list(handles), ip_addr, port, label),
            )
        )

    def fetchRemoteMD(self, remote_agent, ip_addr: str, port: int, label: str) -> None:
        self.calls.append(("fetchRemoteMD", (remote_agent, ip_addr, port, label)))

    def invalidateLocalMD(self, ip_addr: str, port: int) -> None:
        self.calls.append(("invalidateLocalMD", (ip_addr, port)))

    def checkRemoteMD(self, agent, descs) -> int:
        self.calls.append(("checkRemoteMD", (agent, descs)))
        return self.check_remote_status


def _build_fake_bindings() -> types.ModuleType:
    mod = types.ModuleType("_nixl_cpu_mock._bindings")
    mod.DEFAULT_COMM_PORT = 8888  # type: ignore[attr-defined]
    mod.NIXL_INIT_AGENT = ""  # type: ignore[attr-defined]
    mod.HAVE_UCX_GPU_DEVICE_API = False  # type: ignore[attr-defined]

    mod.NIXL_THREAD_SYNC_NONE = 0  # type: ignore[attr-defined]
    mod.NIXL_THREAD_SYNC_STRICT = 1  # type: ignore[attr-defined]
    mod.NIXL_THREAD_SYNC_RW = 2  # type: ignore[attr-defined]
    mod.NIXL_THREAD_SYNC_DEFAULT = 3  # type: ignore[attr-defined]

    mod.DRAM_SEG = 0  # type: ignore[attr-defined]
    mod.VRAM_SEG = 1  # type: ignore[attr-defined]
    mod.BLK_SEG = 2  # type: ignore[attr-defined]
    mod.OBJ_SEG = 3  # type: ignore[attr-defined]
    mod.FILE_SEG = 4  # type: ignore[attr-defined]

    mod.NIXL_READ = 0  # type: ignore[attr-defined]
    mod.NIXL_WRITE = 1  # type: ignore[attr-defined]

    mod.NIXL_IN_PROG = 1  # type: ignore[attr-defined]
    mod.NIXL_SUCCESS = 0  # type: ignore[attr-defined]
    mod.NIXL_ERR_NOT_POSTED = -1  # type: ignore[attr-defined]
    mod.NIXL_ERR_INVALID_PARAM = -2  # type: ignore[attr-defined]
    mod.NIXL_ERR_BACKEND = -3  # type: ignore[attr-defined]
    mod.NIXL_ERR_NOT_FOUND = -4  # type: ignore[attr-defined]

    mod.NIXL_COST_ANALYTICAL_BACKEND = 0  # type: ignore[attr-defined]

    mod.nixlAgentConfig = FakeAgentConfig  # type: ignore[attr-defined]
    mod.nixlAgent = FakeNativeAgent  # type: ignore[attr-defined]
    mod.nixlRegDList = FakeRegDList  # type: ignore[attr-defined]
    mod.nixlXferDList = FakeXferDList  # type: ignore[attr-defined]
    mod.nixlRemoteDList = FakeRemoteDList  # type: ignore[attr-defined]
    mod.nixlXferTelemetry = FakeXferTelemetry  # type: ignore[attr-defined]
    mod.nixlXferTraceInfo = FakeXferTraceInfo  # type: ignore[attr-defined]

    mod.nixlNotPostedError = FakeNixlNotPostedError  # type: ignore[attr-defined]
    mod.nixlInvalidParamError = FakeNixlInvalidParamError  # type: ignore[attr-defined]
    mod.nixlBackendError = FakeNixlBackendError  # type: ignore[attr-defined]
    mod.nixlNotFoundError = FakeNixlNotFoundError  # type: ignore[attr-defined]
    mod.nixlMismatchError = FakeNixlMismatchError  # type: ignore[attr-defined]
    mod.nixlNotAllowedError = FakeNixlNotAllowedError  # type: ignore[attr-defined]
    mod.nixlRepostActiveError = FakeNixlRepostActiveError  # type: ignore[attr-defined]
    mod.nixlUnknownError = FakeNixlUnknownError  # type: ignore[attr-defined]
    mod.nixlNotSupportedError = FakeNixlNotSupportedError  # type: ignore[attr-defined]
    mod.nixlRemoteDisconnectError = FakeNixlRemoteDisconnectError  # type: ignore[attr-defined]
    mod.nixlCancelledError = FakeNixlCancelledError  # type: ignore[attr-defined]
    mod.nixlNoTelemetryError = FakeNixlNoTelemetryError  # type: ignore[attr-defined]
    return mod


@pytest.fixture(scope="module")
def api_mod():
    """Load ``src/api/python/_api.py`` against a private mocked ``_bindings``.

    Uses a private synthetic package name so ``sys.modules['nixl']`` and any
    installed native ``nixl._bindings`` are completely untouched.
    """
    mp = pytest.MonkeyPatch()
    pkg_name = "_nixl_cpu_mock"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(PY_API_DIR)]  # type: ignore[attr-defined]
    fake_bindings = _build_fake_bindings()

    mp.setitem(sys.modules, pkg_name, pkg)
    mp.setitem(sys.modules, f"{pkg_name}._bindings", fake_bindings)
    setattr(pkg, "_bindings", fake_bindings)

    # Load real src/api/python/logging.py inside the synthetic package.
    log_spec = importlib.util.spec_from_file_location(
        f"{pkg_name}.logging", PY_API_DIR / "logging.py"
    )
    assert log_spec is not None and log_spec.loader is not None
    log_mod = importlib.util.module_from_spec(log_spec)
    mp.setitem(sys.modules, f"{pkg_name}.logging", log_mod)
    log_spec.loader.exec_module(log_mod)
    setattr(pkg, "logging", log_mod)

    # Inject a temporary numpy stub ONLY while executing _api.py if real numpy
    # is not installed. Pop it immediately after so pytest.importorskip("numpy")
    # still accurately reflects the host environment.
    inserted_stub_numpy = False
    if importlib.util.find_spec("numpy") is None and "numpy" not in sys.modules:
        sys.modules["numpy"] = _make_stub_numpy()
        inserted_stub_numpy = True

    try:
        api_spec = importlib.util.spec_from_file_location(
            f"{pkg_name}._api", PY_API_DIR / "_api.py"
        )
        assert api_spec is not None and api_spec.loader is not None
        loaded_api = importlib.util.module_from_spec(api_spec)
        mp.setitem(sys.modules, f"{pkg_name}._api", loaded_api)
        api_spec.loader.exec_module(loaded_api)
    finally:
        if inserted_stub_numpy:
            sys.modules.pop("numpy", None)

    try:
        yield loaded_api
    finally:
        mp.undo()


@pytest.fixture
def mock_env(api_mod, monkeypatch):
    """Reset fake native agent class defaults before every test."""
    monkeypatch.setattr(FakeNativeAgent, "default_plugins", ["UCX", "POSIX"])
    monkeypatch.setattr(FakeNativeAgent, "default_plugin_params", {})
    monkeypatch.setattr(
        FakeNativeAgent,
        "default_capabilities",
        {
            "UCX": ["REMOTE", "LOCAL", "NOTIF", "TRACE_CONTEXT"],
            "POSIX": ["LOCAL"],
        },
    )
    monkeypatch.setattr(FakeNativeAgent, "failing_plugin_params", set())
    monkeypatch.setattr(FakeNativeAgent, "instances", [])

    def make_agent(name="agent_a", backends=None, **cfg_kwargs):
        cfg = api_mod.nixl_agent_config(
            backends=["UCX"] if backends is None else backends, **cfg_kwargs
        )
        return api_mod.nixl_agent(name, nixl_conf=cfg)

    return types.SimpleNamespace(
        api=api_mod,
        bindings=api_mod.nixlBind,
        make_agent=make_agent,
    )


class _FakeTensor:
    """Duck-typed PyTorch tensor stand-in for testing _api.py without torch."""

    def __init__(
        self,
        ptr: int,
        numel: int,
        elem_size: int = 4,
        device_id: int = -1,
        contiguous: bool = True,
    ):
        self._ptr = ptr
        self._numel = numel
        self._elem_size = elem_size
        self._device_id = device_id
        self._contiguous = contiguous
        self.device = "cpu" if device_id == -1 else f"cuda:{device_id}"

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return self._elem_size

    def get_device(self) -> int:
        return self._device_id


@pytest.fixture
def fake_torch(monkeypatch):
    """Install a scoped fake ``torch`` module into ``sys.modules``."""
    mod = types.ModuleType("torch")
    mod.Tensor = _FakeTensor  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", mod)
    return mod


# ---------------------------------------------------------------------------
# 1. nixl_agent_config
# ---------------------------------------------------------------------------


def test_agent_config_defaults_and_independent_backend_lists(mock_env):
    cfg1 = mock_env.api.nixl_agent_config()
    cfg2 = mock_env.api.nixl_agent_config()

    assert cfg1.backends == ["UCX"]
    assert cfg1.enable_pthread is True
    assert cfg1.enable_listen is False
    assert cfg1.port == mock_env.bindings.DEFAULT_COMM_PORT == 8888
    assert cfg1.capture_telemetry is False
    assert cfg1.num_threads == 0
    assert cfg1.sync_mode is None
    assert cfg1.prog_thread_delay_us == 0

    cfg1.backends.append("POSIX")
    assert cfg2.backends == ["UCX"]


def test_agent_config_explicit_fields_and_validation(mock_env):
    sync_enum = mock_env.api.nixl_thread_sync_t
    cfg = mock_env.api.nixl_agent_config(
        enable_prog_thread=False,
        enable_listen_thread=True,
        listen_port=0,
        capture_telemetry=True,
        num_threads=4,
        backends=["POSIX", "UCX"],
        sync_mode=sync_enum.NIXL_THREAD_SYNC_RW,
        prog_thread_delay_us=250,
    )
    assert cfg.enable_pthread is False
    assert cfg.enable_listen is True
    assert cfg.port == 0
    assert cfg.capture_telemetry is True
    assert cfg.num_threads == 4
    assert cfg.backends == ["POSIX", "UCX"]
    assert cfg.sync_mode is sync_enum.NIXL_THREAD_SYNC_RW
    assert cfg.prog_thread_delay_us == 250

    with pytest.raises(TypeError, match="sync_mode must be a nixl_thread_sync_t"):
        mock_env.api.nixl_agent_config(sync_mode="STRICT")

    for bad_delay in (-1, -100, 1.5, "10"):
        with pytest.raises(ValueError, match="prog_thread_delay_us must be"):
            mock_env.api.nixl_agent_config(prog_thread_delay_us=bad_delay)


# ---------------------------------------------------------------------------
# 2. nixl_agent initialization, plugins, backends
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("enable_listen", [False, True])
@pytest.mark.parametrize("sync_mode_name", [None, "NIXL_THREAD_SYNC_NONE", "NIXL_THREAD_SYNC_STRICT", "NIXL_THREAD_SYNC_RW", "NIXL_THREAD_SYNC_DEFAULT"])
def test_agent_init_config_propagation(mock_env, enable_listen, sync_mode_name):
    sync_enum = mock_env.api.nixl_thread_sync_t
    sync_mode = None if sync_mode_name is None else getattr(sync_enum, sync_mode_name)
    cfg = mock_env.api.nixl_agent_config(
        enable_prog_thread=False,
        enable_listen_thread=enable_listen,
        listen_port=9123,
        capture_telemetry=True,
        backends=[],
        sync_mode=sync_mode,
        prog_thread_delay_us=75,
    )
    agent = mock_env.api.nixl_agent("my_agent", nixl_conf=cfg)
    native_cfg = agent.agent.agent_config

    assert agent.name == "my_agent"
    assert native_cfg.useProgThread is False
    assert native_cfg.useListenThread is enable_listen
    assert native_cfg.listenPort == 9123
    assert native_cfg.pthrDelay == 75
    assert native_cfg.lthrDelay == 100000
    assert native_cfg.captureTelemetry is True

    expected_sync = (
        sync_mode.value
        if sync_mode is not None
        else (
            sync_enum.NIXL_THREAD_SYNC_STRICT.value
            if enable_listen
            else sync_enum.NIXL_THREAD_SYNC_NONE.value
        )
    )
    assert native_cfg.syncMode == expected_sync


def test_agent_init_no_plugins_raises_runtime_error(mock_env, monkeypatch):
    monkeypatch.setattr(FakeNativeAgent, "default_plugins", [])
    with pytest.raises(RuntimeError, match="No plugins available"):
        mock_env.api.nixl_agent("no_plugins_agent")


def test_agent_init_instantiate_all_and_conf_precedence(mock_env, monkeypatch):
    monkeypatch.setattr(FakeNativeAgent, "default_plugins", ["UCX", "POSIX"])

    all_agent = mock_env.api.nixl_agent("all_agent", nixl_conf=None, instantiate_all=True)
    assert set(all_agent.backends) == {"UCX", "POSIX"}

    # Providing nixl_conf overrides instantiate_all=True.
    cfg = mock_env.api.nixl_agent_config(backends=["POSIX"])
    only_posix = mock_env.api.nixl_agent("posix_only", nixl_conf=cfg, instantiate_all=True)
    assert list(only_posix.backends) == ["POSIX"]


def test_agent_init_skips_missing_backend_and_maps_num_threads(mock_env, monkeypatch):
    monkeypatch.setattr(
        FakeNativeAgent,
        "default_plugins",
        ["UCX", "OBJ", "LIBFABRIC", "MOONCAKE", "GDS_MT", "UCCL", "POSIX"],
    )
    cfg = mock_env.api.nixl_agent_config(
        backends=["UCX", "OBJ", "GDS_MT", "UCCL", "POSIX", "MISSING"],
        num_threads=6,
    )
    agent = mock_env.api.nixl_agent("threaded_agent", nixl_conf=cfg)

    assert "MISSING" not in agent.backends
    create_calls = {
        args[0]: args[1] for name, args in agent.agent.calls if name == "createBackend"
    }
    assert create_calls == {
        "UCX": {"num_threads": "6"},
        "OBJ": {"num_threads": "6"},
        "GDS_MT": {"thread_count": "6"},
        "UCCL": {"num_cpus": "6"},
        "POSIX": {},
    }


def test_plugin_and_backend_introspection(mock_env, monkeypatch):
    monkeypatch.setattr(
        FakeNativeAgent,
        "default_plugin_params",
        {
            "UCX": ({"ucx_opt": "val"}, ["DRAM", "VRAM"]),
            "POSIX": ({"use_aio": "true"}, ["FILE", "DRAM"]),
        },
    )
    monkeypatch.setattr(FakeNativeAgent, "failing_plugin_params", {"BROKEN"})
    monkeypatch.setattr(FakeNativeAgent, "default_plugins", ["UCX", "POSIX", "BROKEN"])

    agent = mock_env.make_agent(backends=["UCX"])

    assert agent.get_plugin_list() == ["UCX", "POSIX", "BROKEN"]
    # Plugin params are loaded lazily and cached.
    assert agent.get_plugin_params("POSIX") == {"use_aio": "true"}
    assert agent.get_plugin_mem_types("POSIX") == ["FILE", "DRAM"]
    param_calls = [c for c in agent.agent.calls if c[0] == "getPluginParams"]
    assert param_calls == [("getPluginParams", ("POSIX",))]

    # Missing or failing plugin returns empty collections without raising.
    assert agent.get_plugin_params("UNKNOWN") == {}
    assert agent.get_plugin_mem_types("UNKNOWN") == []
    assert agent.get_plugin_params("BROKEN") == {}
    assert agent.get_plugin_mem_types("BROKEN") == []

    # Instantiated backend vs uninstantiated backend.
    assert agent.get_backend_params("UCX") == {"ucx_opt": "val"}
    assert agent.get_backend_mem_types("UCX") == ["DRAM", "VRAM"]
    assert agent.get_backend_capabilities("UCX") == [
        "REMOTE",
        "LOCAL",
        "NOTIF",
        "TRACE_CONTEXT",
    ]
    assert agent.get_backend_params("POSIX") == {}
    assert agent.get_backend_mem_types("POSIX") == []
    assert agent.get_backend_capabilities("POSIX") == []

    agent.create_backend("POSIX", {"use_aio": "false"})
    assert agent.get_backend_capabilities("POSIX") == ["LOCAL"]


# ---------------------------------------------------------------------------
# 3. Descriptor conversions (tuples, fake ndarray/tensor, real numpy/torch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mem_str, expected_attr",
    [
        ("DRAM", "DRAM_SEG"),
        ("VRAM", "VRAM_SEG"),
        ("FILE", "FILE_SEG"),
        ("BLOCK", "BLK_SEG"),
        ("OBJ", "OBJ_SEG"),
        ("cpu", "DRAM_SEG"),
        ("cuda", "VRAM_SEG"),
    ],
)
def test_get_reg_xfer_remote_descs_tuples_and_mem_types(
    mock_env, mem_str, expected_attr
):
    agent = mock_env.make_agent(backends=[])
    expected_seg = getattr(mock_env.bindings, expected_attr)

    reg = agent.get_reg_descs([(0x100, 64, 0, "meta")], mem_str)
    assert isinstance(reg, FakeRegDList)
    assert reg.getType() == expected_seg
    assert list(reg) == [(0x100, 64, 0, "meta")]
    assert agent.get_reg_descs(reg) is reg

    xfer = agent.get_xfer_descs([(0x100, 64, 0)], mem_str)
    assert isinstance(xfer, FakeXferDList)
    assert xfer.getType() == expected_seg
    assert list(xfer) == [(0x100, 64, 0)]
    assert agent.get_xfer_descs(xfer) is xfer

    remote = agent.get_remote_descs([(0x100, 64, 0, "peer")], mem_str)
    assert isinstance(remote, FakeRemoteDList)
    assert remote.getType() == expected_seg
    assert list(remote) == [(0x100, 64, 0, "peer")]
    assert agent.get_remote_descs(remote) is remote


def test_descriptor_conversion_validation_and_empty_inputs(mock_env):
    agent = mock_env.make_agent(backends=[])
    reg = FakeRegDList(mock_env.bindings.DRAM_SEG)
    xfer = FakeXferDList(mock_env.bindings.DRAM_SEG)

    # Cross-type rejection.
    assert agent.get_xfer_descs(reg) is None
    assert agent.get_reg_descs(xfer) is None

    # Wrong tuple arity or missing mem_type.
    assert agent.get_xfer_descs([(1, 2, 3, 4)], "DRAM") is None
    assert agent.get_xfer_descs([(1, 2, 3)], None) is None
    assert agent.get_reg_descs([(1, 2, 3)], "DRAM") is None
    assert agent.get_reg_descs([(1, 2, 3, "")], None) is None
    assert agent.get_remote_descs([(1, 2, 3)], "DRAM") is None
    assert agent.get_remote_descs([(1, 2, 3, "peer")], None) is None

    # Unsupported element type.
    assert agent.get_xfer_descs(["not-a-tuple"], "DRAM") is None
    assert agent.get_reg_descs(["not-a-tuple"], "DRAM") is None
    assert agent.get_remote_descs(["not-a-tuple"], "DRAM") is None

    # Empty list / tuple containers.
    for empty in ([], ()):
        for method, cls in (
            ("get_reg_descs", FakeRegDList),
            ("get_xfer_descs", FakeXferDList),
            ("get_remote_descs", FakeRemoteDList),
        ):
            out = getattr(agent, method)(empty, "DRAM")
            assert isinstance(out, cls) and out.isEmpty()
            assert getattr(agent, method)(empty, None) is None
            with pytest.raises(KeyError):
                getattr(agent, method)(empty, "NO_SUCH_MEM")

    # Unknown memory type raises KeyError.
    with pytest.raises(KeyError):
        agent.get_xfer_descs([(1, 2, 3)], "BAD_MEM")
    with pytest.raises(KeyError):
        agent.get_reg_descs([(1, 2, 3, "")], "BAD_MEM")
    with pytest.raises(KeyError):
        agent.get_remote_descs([(1, 2, 3, "peer")], "BAD_MEM")


def test_descriptor_conversion_duck_typed_arrays(mock_env):
    """Exercise ndarray branches using _api.np (real numpy or built-in stub)."""
    agent = mock_env.make_agent(backends=[])
    np_mod = mock_env.api.np

    arr_nx3 = np_mod.zeros((2, 3), dtype=np_mod.uint64)
    arr_nx3[0, :] = (1000, 64, 0)
    arr_nx3[1, :] = (2000, 128, 1)

    xfer = agent.get_xfer_descs(arr_nx3, "DRAM")
    assert isinstance(xfer, FakeXferDList)
    assert list(xfer) == [(1000, 64, 0), (2000, 128, 1)]

    reg = agent.get_reg_descs(arr_nx3, "DRAM")
    assert isinstance(reg, FakeRegDList)
    assert list(reg) == [(1000, 64, 0), (2000, 128, 1)]

    # Missing mem_type or invalid shape -> None.
    assert agent.get_xfer_descs(arr_nx3, None) is None
    assert agent.get_reg_descs(arr_nx3, None) is None

    bad_shape = np_mod.zeros((2, 2), dtype=np_mod.uint64)
    assert agent.get_xfer_descs(bad_shape, "DRAM") is None
    assert agent.get_reg_descs(bad_shape, "DRAM") is None


def test_descriptor_conversion_fake_torch_tensors(mock_env, fake_torch):
    agent = mock_env.make_agent(backends=[])

    cpu_t1 = _FakeTensor(ptr=0x1000, numel=16, elem_size=4, device_id=-1)
    cpu_t2 = _FakeTensor(ptr=0x2000, numel=8, elem_size=2, device_id=-1)
    gpu_t = _FakeTensor(ptr=0x3000, numel=4, elem_size=8, device_id=2)
    non_contig = _FakeTensor(ptr=0x4000, numel=4, elem_size=4, contiguous=False)

    # Single contiguous CPU tensor -> DRAM, dev_id 0.
    xfer_cpu = agent.get_xfer_descs(cpu_t1)
    assert xfer_cpu.getType() == mock_env.bindings.DRAM_SEG
    assert list(xfer_cpu) == [(0x1000, 64, 0)]

    reg_cpu = agent.get_reg_descs(cpu_t1)
    assert reg_cpu.getType() == mock_env.bindings.DRAM_SEG
    assert list(reg_cpu) == [(0x1000, 64, 0, "")]

    # Single contiguous VRAM tensor -> VRAM, dev_id 2.
    xfer_gpu = agent.get_xfer_descs(gpu_t)
    assert xfer_gpu.getType() == mock_env.bindings.VRAM_SEG
    assert list(xfer_gpu) == [(0x3000, 32, 2)]

    reg_gpu = agent.get_reg_descs(gpu_t)
    assert reg_gpu.getType() == mock_env.bindings.VRAM_SEG
    assert list(reg_gpu) == [(0x3000, 32, 2, "")]

    # Non-contiguous single tensor -> None.
    assert agent.get_xfer_descs(non_contig) is None
    assert agent.get_reg_descs(non_contig) is None

    # List of contiguous tensors.
    xfer_list = agent.get_xfer_descs([cpu_t1, cpu_t2])
    assert xfer_list.getType() == mock_env.bindings.DRAM_SEG
    assert list(xfer_list) == [(0x1000, 64, 0), (0x2000, 16, 0)]

    reg_list = agent.get_reg_descs([cpu_t1, cpu_t2])
    assert reg_list.getType() == mock_env.bindings.DRAM_SEG
    assert list(reg_list) == [(0x1000, 64, 0), (0x2000, 16, 0)]

    # Mixed-device or non-contiguous tensor list -> None.
    assert agent.get_xfer_descs([cpu_t1, gpu_t]) is None
    assert agent.get_reg_descs([cpu_t1, gpu_t]) is None
    assert agent.get_xfer_descs([cpu_t1, non_contig]) is None
    assert agent.get_reg_descs([cpu_t1, non_contig]) is None


def test_is_torch_tensor_false_when_torch_not_imported(mock_env, monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert mock_env.api._is_torch_tensor(object()) is False


def test_descriptor_conversion_real_numpy(mock_env):
    np = pytest.importorskip("numpy")
    agent = mock_env.make_agent(backends=["UCX"])

    arr = np.array([[100, 32, 0], [200, 64, 0]], dtype=np.uint64)
    xfer = agent.get_xfer_descs(arr, "DRAM")
    assert list(xfer) == [(100, 32, 0), (200, 64, 0)]

    reg = agent.get_reg_descs(arr, "DRAM")
    assert list(reg) == [(100, 32, 0), (200, 64, 0)]

    empty = np.empty((0, 3), dtype=np.uint64)
    assert agent.get_xfer_descs(empty, "DRAM").isEmpty()
    assert agent.get_reg_descs(empty, "DRAM").isEmpty()

    strided = np.array([[1000, 64, 0, 128, 4]], dtype=np.uint64)
    handle = agent.prep_xfer_dlist("NIXL_INIT_AGENT", strided, mem_type="DRAM")
    assert isinstance(handle, mock_env.api.nixl_prepped_dlist_handle)
    handle.release()


def test_descriptor_conversion_real_cpu_torch(mock_env):
    torch = pytest.importorskip("torch")
    agent = mock_env.make_agent(backends=[])

    t1 = torch.ones((2, 4), dtype=torch.float32)
    t2 = torch.zeros((4,), dtype=torch.float32)
    expected1 = (t1.data_ptr(), t1.numel() * t1.element_size(), 0)
    expected2 = (t2.data_ptr(), t2.numel() * t2.element_size(), 0)

    assert agent.get_xfer_descs(t1)[0] == expected1
    assert agent.get_reg_descs(t1)[0][:3] == expected1
    assert list(agent.get_xfer_descs([t1, t2])) == [expected1, expected2]
    assert list(agent.get_reg_descs([t1, t2])) == [expected1, expected2]

    non_contig = t1.transpose(0, 1)
    assert not non_contig.is_contiguous()
    assert agent.get_xfer_descs(non_contig) is None
    assert agent.get_reg_descs(non_contig) is None


# ---------------------------------------------------------------------------
# 4. Memory registration, query, connections, prep_xfer_dlist
# ---------------------------------------------------------------------------


def test_register_deregister_and_query_memory(mock_env):
    agent = mock_env.make_agent(backends=["UCX", "POSIX"])
    ucx_h = agent.backends["UCX"]
    posix_h = agent.backends["POSIX"]

    reg = agent.register_memory([(0x1000, 256, 0, "tag")], "DRAM", backends=["UCX"])
    assert isinstance(reg, FakeRegDList)
    assert ("registerMem", (reg, [ucx_h])) in agent.agent.calls

    agent.deregister_memory(reg, backends=["UCX", "POSIX"])
    assert ("deregisterMem", (reg, [ucx_h, posix_h])) in agent.agent.calls

    agent.agent.query_mem_result = [{"size": "256"}, None]
    res = agent.query_memory([(0, 0, 0, "/tmp/f1"), (0, 0, 0, "/tmp/f2")], "POSIX", "FILE")
    assert res == [{"size": "256"}, None]

    with pytest.raises(ValueError, match="Backend 'MISSING' not found"):
        agent.query_memory([], "MISSING", "FILE")


def test_make_connection_and_prep_xfer_dlist_modes(mock_env):
    agent = mock_env.make_agent(backends=["UCX", "POSIX"])
    ucx_h = agent.backends["UCX"]

    agent.make_connection("peer_1", backends=["UCX"])
    assert ("makeConnection", ("peer_1", [ucx_h])) in agent.agent.calls

    # "NIXL_INIT_AGENT" and "" both map to nixlBind.NIXL_INIT_AGENT.
    h_local = agent.prep_xfer_dlist("NIXL_INIT_AGENT", [(0x10, 8, 0)], "DRAM", ["UCX"])
    h_empty = agent.prep_xfer_dlist("", [(0x20, 8, 0)], "DRAM")
    h_remote = agent.prep_xfer_dlist("peer_1", [(0x30, 8, 0)], "DRAM")

    prep_calls = [args for name, args in agent.agent.calls if name == "prepXferDlist"]
    assert prep_calls[0][0] == mock_env.bindings.NIXL_INIT_AGENT
    assert prep_calls[0][2] == [ucx_h]
    assert prep_calls[1][0] == mock_env.bindings.NIXL_INIT_AGENT
    assert prep_calls[2][0] == "peer_1"

    # Strided Nx5 array path.
    np_mod = mock_env.api.np
    strided = np_mod.zeros((1, 5), dtype=np_mod.uint64)
    strided[0, :] = (0x5000, 64, 0, 128, 4)

    with pytest.raises(ValueError, match="mem type for strided descriptors"):
        agent.prep_xfer_dlist("NIXL_INIT_AGENT", strided)

    h_strided = agent.prep_xfer_dlist("NIXL_INIT_AGENT", strided, mem_type="DRAM", backends=["UCX"])
    strided_call = [args for name, args in agent.agent.calls if name == "prepXferDlist"][-1]
    assert strided_call == (mock_env.bindings.NIXL_INIT_AGENT, mock_env.bindings.DRAM_SEG, strided, [ucx_h])

    # Release is idempotent via both agent helper and handle method.
    agent.release_dlist_handle(h_local)
    h_local.release()
    for h in (h_empty, h_remote, h_strided):
        h.release()
    released = [args[0] for name, args in agent.agent.calls if name == "releasedDlistH"]
    assert released.count(h_local._handle) == 1


# ---------------------------------------------------------------------------
# 5. Transfer lifecycle, cost, telemetry, trace, cancel, backend query, mem_view
# ---------------------------------------------------------------------------


def test_transfer_lifecycle_and_status_mapping(mock_env):
    agent = mock_env.make_agent(backends=["UCX"])
    src = agent.get_xfer_descs([(0x100, 64, 0)], "DRAM")
    dst = agent.get_xfer_descs([(0x200, 64, 0)], "DRAM")

    with pytest.raises(KeyError):
        agent.initialize_xfer("INVALID", src, dst, "peer")

    handle = agent.initialize_xfer("WRITE", src, dst, "peer", b"done", backends=["UCX"])
    assert isinstance(handle, mock_env.api.nixl_xfer_handle)

    # Status mapping for transfer() and check_xfer_state().
    for status_code, expected in (
        (mock_env.bindings.NIXL_SUCCESS, "DONE"),
        (mock_env.bindings.NIXL_IN_PROG, "PROC"),
        (mock_env.bindings.NIXL_ERR_BACKEND, "ERR"),
    ):
        agent.agent.post_status = status_code
        agent.agent.xfer_status = status_code
        assert agent.transfer(handle, b"ping") == expected
        assert agent.check_xfer_state(handle) == expected

    # Prepped xfer path.
    l_side = agent.prep_xfer_dlist("NIXL_INIT_AGENT", src)
    r_side = agent.prep_xfer_dlist("peer", dst)
    with pytest.raises(KeyError):
        agent.make_prepped_xfer("BAD_OP", l_side, [0], r_side, [0])

    prepped_h = agent.make_prepped_xfer(
        "READ", l_side, [0], r_side, [0], notif_msg=b"n", backends=["UCX"], skip_desc_merge=True
    )
    make_call = [args for name, args in agent.agent.calls if name == "makeXferReq"][-1]
    assert make_call[0] == mock_env.bindings.NIXL_READ
    assert make_call[5] == b"n"
    assert make_call[7] is True

    agent.release_xfer_handle(prepped_h)
    agent.release_xfer_handle(handle)
    l_side.release()
    r_side.release()


def test_cost_telemetry_trace_backend_query_cancel_and_mem_view(mock_env):
    agent = mock_env.make_agent(backends=["UCX", "POSIX"])
    src = agent.get_xfer_descs([(0x100, 64, 0)], "DRAM")
    dst = agent.get_xfer_descs([(0x200, 64, 0)], "DRAM")
    handle = agent.initialize_xfer("WRITE", src, dst, "peer")

    # estimate_xfer_cost
    agent.agent.cost_result = (250, 20, mock_env.bindings.NIXL_COST_ANALYTICAL_BACKEND)
    assert agent.estimate_xfer_cost(handle) == (250, 20, "ANALYTICAL_BACKEND")
    agent.agent.cost_result = (10, 1, 999)
    assert agent.estimate_xfer_cost(handle) == (10, 1, "UNKNOWN")

    # get_xfer_telemetry
    telem = agent.get_xfer_telemetry(handle)
    assert telem.totalBytes == 4096
    assert telem.descCount == 2

    # get_xfer_trace_info (active vs released)
    trace = agent.get_xfer_trace_info(handle)
    assert trace is not None and trace.requestId == 42 and trace.execution == 1

    # query_xfer_backend
    agent.agent.xfer_backend_handle = agent.backends["POSIX"]
    assert agent.query_xfer_backend(handle) == "POSIX"

    # cancel_xfer_handle on active handle
    assert agent.cancel_xfer_handle(handle) is None
    assert ("cancelXferReq", (handle._handle,)) in agent.agent.calls

    # prep_mem_view / release_mem_view
    mvh = agent.prep_mem_view(src, backends=["UCX"])
    assert isinstance(mvh, int) and mvh != 0
    agent.release_mem_view(mvh)
    assert ("releaseMemView", (mvh,)) in agent.agent.calls

    # Release refusal keeps handle alive for retry.
    agent.agent.release_xfer_error = FakeNixlRepostActiveError("still active")
    with pytest.raises(FakeNixlRepostActiveError):
        agent.release_xfer_handle(handle)
    assert handle._released is False

    agent.agent.release_xfer_error = None
    agent.release_xfer_handle(handle)
    assert handle._released is True

    # Released handle short-circuits trace info and raises on cancel.
    trace_calls_before = len([c for c in agent.agent.calls if c[0] == "getXferTraceInfo"])
    assert agent.get_xfer_trace_info(handle) is None
    assert len([c for c in agent.agent.calls if c[0] == "getXferTraceInfo"]) == trace_calls_before

    with pytest.raises(FakeNixlInvalidParamError, match="released"):
        agent.cancel_xfer_handle(handle)


# ---------------------------------------------------------------------------
# 6. Notifications
# ---------------------------------------------------------------------------


def test_notifications_flow_and_matching(mock_env):
    agent = mock_env.make_agent(backends=["UCX"])
    ucx_h = agent.backends["UCX"]

    agent.send_notif("peer_a", b"hello")
    agent.send_notif("peer_a", b"hello2", backend="UCX")
    assert ("genNotif", ("peer_a", b"hello")) in agent.agent.calls
    assert ("genNotif", ("peer_a", b"hello2", ucx_h)) in agent.agent.calls

    # get_new_notifs returns fresh map without mutating self.notifs.
    agent.agent.pending_notifs = {"peer_a": [b"msg1"]}
    assert agent.get_new_notifs(backends=["UCX"]) == {"peer_a": [b"msg1"]}
    assert agent.notifs == {}

    # update_notifs accumulates into self.notifs (also with explicit backends filter).
    agent.agent.pending_notifs = {"peer_a": [b"prefix_one", b"mid_sub_end"]}
    assert agent.update_notifs(backends=["UCX"]) == {
        "peer_a": [b"prefix_one", b"mid_sub_end"]
    }

    # Invalid UTF-8 bytes agent name returns False safely.
    assert agent.check_remote_xfer_done(b"\xff\xfe", b"prefix", backends=["UCX"]) is False
    # Unknown agent returns False.
    assert agent.check_remote_xfer_done("nobody", b"prefix") is False

    # Prefix match with bytes agent name consumes only matching notification.
    assert agent.check_remote_xfer_done(b"peer_a", b"prefix", tag_is_prefix=True) is True
    assert agent.check_remote_xfer_done("peer_a", b"prefix", tag_is_prefix=True) is False

    # Substring match.
    assert agent.check_remote_xfer_done("peer_a", b"sub", tag_is_prefix=True) is False
    assert agent.check_remote_xfer_done("peer_a", b"sub", tag_is_prefix=False) is True
    assert agent.check_remote_xfer_done("peer_a", b"sub", tag_is_prefix=False) is False


# ---------------------------------------------------------------------------
# 7. Metadata exchange (full, partial, P2P, central server)
# ---------------------------------------------------------------------------


def test_metadata_methods(mock_env):
    agent = mock_env.make_agent(backends=["UCX"])
    ucx_h = agent.backends["UCX"]
    reg = agent.get_reg_descs([(0x100, 64, 0, "")], "DRAM")

    md = agent.get_agent_metadata()
    assert md == b"md:agent_a"

    pmd = agent.get_partial_agent_metadata(reg, inc_conn_info=True, backends=["UCX"])
    assert pmd == b"partial:agent_a:True"
    assert ("getLocalPartialMD", (reg, True, [ucx_h])) in agent.agent.calls

    assert agent.add_remote_agent(b"md:peer_b") == b"peer_b"

    # check_remote_metadata with default None constructs empty DRAM xfer dlist.
    agent.agent.check_remote_status = mock_env.bindings.NIXL_SUCCESS
    assert agent.check_remote_metadata("peer_b") is True
    check_args = [args for name, args in agent.agent.calls if name == "checkRemoteMD"][-1]
    assert check_args[0] == "peer_b"
    assert isinstance(check_args[1], FakeXferDList) and check_args[1].isEmpty()

    agent.agent.check_remote_status = mock_env.bindings.NIXL_ERR_NOT_FOUND
    custom = agent.get_xfer_descs([(0x10, 4, 0)], "DRAM")
    assert agent.check_remote_metadata("peer_b", custom) is False

    # send/fetch/invalidate/partial metadata forwarding.
    agent.send_local_metadata("127.0.0.1", 9999)
    assert ("sendLocalMD", ("127.0.0.1", 9999)) in agent.agent.calls

    agent.send_partial_agent_metadata(
        reg, inc_conn_info=True, backends=["UCX"], ip_addr="127.0.0.1", port=9999, label="lbl"
    )
    assert (
        "sendLocalPartialMD",
        (reg, True, [ucx_h], "127.0.0.1", 9999, "lbl"),
    ) in agent.agent.calls

    agent.fetch_remote_metadata("peer_b", "127.0.0.1", 9999, "lbl")
    assert ("fetchRemoteMD", ("peer_b", "127.0.0.1", 9999, "lbl")) in agent.agent.calls

    agent.invalidate_local_metadata("127.0.0.1", 9999)
    assert ("invalidateLocalMD", ("127.0.0.1", 9999)) in agent.agent.calls

    # remove_remote_agent status & self-removal error.
    agent.agent.invalidate_remote_status = mock_env.bindings.NIXL_SUCCESS
    assert agent.remove_remote_agent("peer_b") is True
    agent.agent.invalidate_remote_status = mock_env.bindings.NIXL_ERR_NOT_FOUND
    assert agent.remove_remote_agent("peer_b") is False
    with pytest.raises(FakeNixlInvalidParamError):
        agent.remove_remote_agent("agent_a")


# ---------------------------------------------------------------------------
# 8. Error propagation
# ---------------------------------------------------------------------------


def test_native_nixl_error_propagates_intact(mock_env, monkeypatch):
    agent = mock_env.make_agent(backends=["UCX"])
    src = agent.get_xfer_descs([(0x100, 64, 0)], "DRAM")
    dst = agent.get_xfer_descs([(0x200, 64, 0)], "DRAM")
    handle = agent.initialize_xfer("WRITE", src, dst, "peer")

    def _raise(*_args, **_kwargs):
        raise FakeNixlBackendError("simulated failure")

    monkeypatch.setattr(agent.agent, "postXferReq", _raise)
    with pytest.raises(FakeNixlBackendError, match="simulated failure"):
        agent.transfer(handle)

    agent.release_xfer_handle(handle)


# ---------------------------------------------------------------------------
# 9. Pickle serialization & __del__ cleanup safety
# ---------------------------------------------------------------------------


def test_pickle_roundtrip_for_descriptor_lists(mock_env):
    agent = mock_env.make_agent(backends=[])

    for dlist in (
        agent.get_reg_descs([(100, 32, 0, "m1"), (200, 64, 1, "m2")], "DRAM"),
        agent.get_xfer_descs([(100, 32, 0), (200, 64, 1)], "VRAM"),
        agent.get_remote_descs([(100, 32, 0, "peer")], "DRAM"),
        agent.get_xfer_descs([], "FILE"),
    ):
        raw = agent.get_serialized_descs(dlist)
        assert isinstance(raw, bytes)
        restored = agent.deserialize_descs(raw)
        assert restored == dlist


def test_handle_repr_and_del_cleanup_safety(mock_env):
    agent = mock_env.make_agent(backends=["UCX"])

    # Prepped dlist handle: __repr__ and __del__ swallows errors cleanly.
    d_ok = agent.prep_xfer_dlist("NIXL_INIT_AGENT", [(0x10, 8, 0)], "DRAM")
    d_ok_id = d_ok._handle
    assert f"0x{d_ok_id:x}" in repr(d_ok)
    assert "released=False" in repr(d_ok)
    del d_ok
    gc.collect()
    assert ("releasedDlistH", (d_ok_id,)) in agent.agent.calls

    agent.agent.release_dlist_error = RuntimeError("dlist release boom")
    d_fail = agent.prep_xfer_dlist("NIXL_INIT_AGENT", [(0x20, 8, 0)], "DRAM")
    del d_fail
    gc.collect()  # Must not raise.
    agent.agent.release_dlist_error = None

    # Xfer handle: failing __del__ appends to _leaked_xfer_handles, and agent.__del__ retries.
    src = agent.get_xfer_descs([(0x100, 64, 0)], "DRAM")
    dst = agent.get_xfer_descs([(0x200, 64, 0)], "DRAM")
    agent.agent.release_xfer_error = FakeNixlRepostActiveError("still running")
    x_fail = agent.initialize_xfer("WRITE", src, dst, "peer")
    x_fail_id = x_fail._handle
    assert f"0x{x_fail_id:x}" in repr(x_fail)
    del x_fail
    gc.collect()
    assert agent._leaked_xfer_handles == [x_fail_id]

    # Agent __del__ attempts to release leaked handles and clears the list even on failure.
    agent.__del__()
    assert agent._leaked_xfer_handles == []

    # Agent __del__ on a partially initialized object (no attributes set) does not raise.
    partial = object.__new__(mock_env.api.nixl_agent)
    partial.__del__()
