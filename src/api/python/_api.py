# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from __future__ import annotations

import pickle
import sys
import threading
from enum import Enum
from typing import TYPE_CHECKING, Iterable, Optional, Union

import numpy as np

from . import _bindings as nixlBind  # type: ignore
from .logging import get_logger

if TYPE_CHECKING:
    import torch

# Get logger using centralized configuration
logger = get_logger(__name__)


def _is_torch_tensor(obj: object) -> bool:
    """Return True if obj is a torch.Tensor and torch is already imported.

    Importing torch costs ~1s and dominates `import nixl`. A value can only be
    a torch.Tensor if torch has already been imported elsewhere, so we consult
    sys.modules instead of importing torch here.
    """
    torch = sys.modules.get("torch")
    return torch is not None and isinstance(obj, torch.Tensor)


DEFAULT_COMM_PORT = nixlBind.DEFAULT_COMM_PORT


def _spelling_hint(name: str, known: Iterable[str]) -> str:
    """Suggest the known names that differ from name only in case or padding.

    Backend names stay exact; this only makes a near miss easier to spot.
    """
    folded = name.strip().upper()
    matches = sorted({k for k in known if k != name and k.upper() == folded})
    if not matches:
        return ""
    return " Did you mean " + " or ".join(f"'{m}'" for m in matches) + "?"


def _trace_headers(trace: Optional[dict[str, str]]) -> tuple[str, str]:
    if not trace:
        return "", ""
    return trace.get("traceparent", ""), trace.get("baggage", "")


class _UnknownBackendError(KeyError):
    """KeyError for a backend name that was not created, with a readable message."""

    def __str__(self) -> str:
        return str(self.args[0])


class nixl_prepped_dlist_handle:
    """Opaque handle wrapper for a prepared transfer descriptor list.
    Use release() to explicitly free resources; __del__ performs best-effort cleanup.

    Args:
        agent: Owning nixl_agent used to perform release operations.
        value: Internal handle
    """

    __slots__ = ("_handle", "_agent", "_released")

    def __init__(self, agent, value: int):
        self._handle = int(value)
        self._agent = agent
        self._released = False

    def __repr__(self) -> str:
        return (
            f"nixl_prepped_dlist_handle(0x{self._handle:x}, released={self._released})"
        )

    def release(self):
        if not self._released:
            self._agent.agent.releasedDlistH(self._handle)
            self._released = True

    def __del__(self):
        if not self._released:
            try:
                self._agent.agent.releasedDlistH(self._handle)
            except Exception:
                try:
                    logger.error(
                        "nixl_prepped_dlist_handle finalization failed for 0x%x",
                        self._handle,
                    )
                except Exception:
                    pass


class nixl_xfer_handle:
    """Opaque handle wrapper for a transfer request.

    Use release() explicitly. If a backend cannot release the transfer, it raises
    nixlRepostActiveError and the handle remains valid. Keep the agents, buffers,
    and registrations alive; poll a pending transfer and retry after completion.
    Finalization makes a best-effort release attempt, not a completion guarantee.
    To cancel an in-flight request, call cancel_xfer_handle() and poll check_xfer_state()
    until it completes.

    Args:
        agent: Owning nixl_agent used to perform release operations.
        value: Internal handle
    """

    __slots__ = ("_handle", "_agent", "_released", "_monitor")

    def __init__(self, agent, value: int):
        self._handle = int(value)
        self._agent = agent
        self._released = False
        self._monitor: Optional[nixl_completion_monitor] = None

    def __repr__(self) -> str:
        return f"nixl_xfer_handle(0x{self._handle:x}, released={self._released})"

    def _set_monitor(self, monitor: Optional[nixl_completion_monitor]) -> None:
        # A handle keeps its last monitor alive until the release or the next transfer
        if self._monitor is not None:
            self._monitor._handles.pop(self._handle, None)
        self._monitor = monitor
        if monitor is not None:
            monitor._handles[self._handle] = self

    def release(self):
        """Release the request; on refusal retain it for explicit polling and retry.

        Raises:
            nixlRepostActiveError: The backend refused release. This may mean the
                transfer is pending or the backend failed; retry is not guaranteed
                to succeed. See nixl_agent.release_xfer_handle for lifetime rules.
        """
        if not self._released:
            self._agent.agent.releaseXferReq(self._handle)
            self._released = True
            self._set_monitor(None)

    def __del__(self):
        if not self._released:
            try:
                self._agent.agent.releaseXferReq(self._handle)
            except Exception:
                try:
                    logger.error(
                        "nixl_xfer_handle finalization failed for 0x%x; keeping handle alive in agent leak list",
                        self._handle,
                    )
                except Exception:
                    pass
                try:
                    self._agent._leaked_xfer_handles.append(self._handle)
                except Exception:
                    pass
                return


class nixl_completion_monitor:
    """Waits for the completion of transfers without polling each handle.

    A transfer is attached to a monitor by nixl_agent.transfer(handle, monitor=monitor).
    A wait returns the completed handles and detaches them. The monitor never releases
    a handle. If a signal interrupts the underlying wait, the wait resumes unless
    the signal handler raises an exception.

    A monitor must be used by one thread only, which posts, waits for, and releases
    its transfers. It must stay alive until all attached transfers are released.

    Args:
        agent: Agent on which the transfers attached to this monitor will be posted.
    """

    __slots__ = ("_monitor", "_handles")

    def __init__(self, agent: nixl_agent):
        self._monitor = nixlBind.nixlCompletionMonitor(agent.agent)
        # Attached handles: they stay alive until a wait returns them
        self._handles: dict[int, nixl_xfer_handle] = {}

    def fd(self) -> int:
        """Event file descriptor for poll, epoll or an event loop.
        It becomes readable when an attached transfer completes. Do not actually read from it,
        call wait_any(timeout_ms=0) instead.
        """
        return self._monitor.fd()

    fileno = fd

    def size(self) -> int:
        """Number of attached transfers, which no wait has returned yet."""
        return self._monitor.size()

    def wait_any(self, timeout_ms: int = -1) -> list[tuple[nixl_xfer_handle, str]]:
        """Wait until at least one attached transfer completes.

        Args:
            timeout_ms: Time limit in milliseconds. Negative waits without a limit,
                0 returns all currently completed requests without waiting.

        Returns:
            List of (handle, state) of all transfers completed so far, where state is
                "DONE" or "ERR". Empty if the timeout is reached without any transfer completing.
        """
        return self._to_handles(self._monitor.waitAny(timeout_ms))

    def wait_all(self, timeout_ms: int = -1) -> list[tuple[nixl_xfer_handle, str]]:
        """Wait until all attached transfers complete.

        Args:
            timeout_ms: Time limit in milliseconds. Negative waits without a limit,
                0 returns what is available without blocking.

        Returns:
            List of (handle, state) of the completed transfers, where state is "DONE"
                or "ERR". Empty or partial list of completed transfers if the timeout expires without all transfers completing. Transfers not in the result list stay attached to the monitor.
        """
        return self._to_handles(self._monitor.waitAll(timeout_ms))

    def _to_handles(self, completions) -> list[tuple[nixl_xfer_handle, str]]:
        result = []
        for value, status in completions:
            # The handle keeps its monitor: a late completion callback can still signal it
            handle = self._handles.pop(value)
            state = "DONE" if status == nixlBind.NIXL_SUCCESS else "ERR"
            result.append((handle, state))
        return result


# Opaque handle for backend can be just int, as it's not passed to the user
nixl_backend_handle = int


class nixl_notification_monitor:
    """Wait on notifications that agents route to it by byte prefix.

    Subscribe with nixl_agent.add_notif_monitor(), then drain with wait_any().
    The queue is unbounded, like the agent's own notification queue. The
    monitor keeps each subscribed agent alive until its subscriptions are
    removed or the monitor is closed.
    """

    __slots__ = ("_monitor", "_lock", "_subscribed")

    def __init__(self) -> None:
        self._monitor = nixlBind._NotificationMonitor()
        # The native subscriptions refer to these agents. The lock pairs each
        # native subscription change with its update here, since the native
        # calls release the GIL.
        self._lock = threading.Lock()
        self._subscribed: dict[tuple[int, bytes], nixl_agent] = {}

    def __enter__(self) -> nixl_notification_monitor:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def __del__(self) -> None:
        # Deregister while the subscribed agents are still referenced.
        try:
            self.close()
        except Exception:
            pass

    def fd(self) -> int:
        """Borrow the eventfd for poll or an event loop.

        When it becomes readable, drain the monitor with wait_any(timeout_ms=0)
        instead of reading it. Raises RuntimeError after close().
        """
        return self._monitor.fd()

    def fileno(self) -> int:
        """Same as fd(), for select and asyncio."""
        return self._monitor.fd()

    def wait_any(self, timeout_ms: int = -1) -> list[tuple[str, str, bytes]]:
        """Return all queued (local_agent, remote_agent, message) tuples.

        Waits until at least one notification is queued. timeout_ms=0 drains
        without blocking, -1 waits indefinitely, and a timeout returns an empty
        list. Raises RuntimeError when the monitor is closed. Use one consumer
        per monitor.
        """
        return self._monitor.wait_any(timeout_ms)

    def close(self) -> None:
        """Remove all subscriptions and discard queued notifications.

        Wakes a blocked wait_any() with RuntimeError and releases the eventfd.
        Closing twice is allowed.
        """
        with self._lock:
            self._monitor.close()
            self._subscribed.clear()

    def _subscribe(self, agent: nixl_agent, prefix: bytes) -> None:
        key = (id(agent), bytes(prefix))
        with self._lock:
            # Keep the agent alive before the native subscription refers to it.
            # A rejected duplicate keeps the existing subscription's entry.
            tracked = key in self._subscribed
            self._subscribed[key] = agent
            try:
                agent.agent.addNotifMonitor(self._monitor, agent.name, prefix)
            except BaseException:
                if not tracked:
                    del self._subscribed[key]
                raise

    def _unsubscribe(self, agent: nixl_agent, prefix: bytes) -> bool:
        with self._lock:
            removed = agent.agent.removeNotifMonitor(self._monitor, prefix)
            if removed:
                self._subscribed.pop((id(agent), bytes(prefix)), None)
            return removed


class nixl_thread_sync_t(Enum):
    """Enumeration of supported thread synchronization modes."""

    NIXL_THREAD_SYNC_NONE = nixlBind.NIXL_THREAD_SYNC_NONE
    NIXL_THREAD_SYNC_STRICT = nixlBind.NIXL_THREAD_SYNC_STRICT
    NIXL_THREAD_SYNC_RW = nixlBind.NIXL_THREAD_SYNC_RW
    NIXL_THREAD_SYNC_DEFAULT = nixlBind.NIXL_THREAD_SYNC_DEFAULT


class nixl_agent_config:
    """Configuration class for NIXL agent.

    Args:
        enable_prog_thread: Whether to enable the progress thread, if available.
        enable_listen_thread: Whether to enable the listener thread for metadata communication.
        listen_port: Specify the port for the listener thread to listen on.
        capture_telemetry: Whether to enable telemetry capture.
        num_threads: Specify number of threads for the supported multi-threaded backends.
        backends: List of backend names for agent to initialize.
            Default is UCX, other backends can be added to the list, or after
            agent creation, can be initialized with create_backend. Each
            configuration has its own default backend list.
        sync_mode: Thread synchronization mode to use for the agent.
            If None, sync_mode is set based on the enable_listen flag.
        prog_thread_delay_us: Delay in microseconds between progress thread
            iterations, for backends that run one. 0 polls continuously.
            LIBFABRIC sleeps for exactly this long when no completions are
            pending. UCX rounds the delay up to whole milliseconds for its
            poll() timeout (so 50 and 250 both become 1ms) and wakes earlier
            on pending events.
    """

    def __init__(
        self,
        enable_prog_thread: bool = True,
        enable_listen_thread: bool = False,
        listen_port: int = DEFAULT_COMM_PORT,
        capture_telemetry: bool = False,
        num_threads: int = 0,
        backends: Optional[list[str]] = None,
        sync_mode: Optional[nixl_thread_sync_t] = None,
        prog_thread_delay_us: int = 0,
    ):
        """Initialize the configuration, creating a fresh default backend list."""
        # TODO: add backend init parameters
        self.backends = ["UCX"] if backends is None else backends
        self.enable_pthread = enable_prog_thread
        self.enable_listen = enable_listen_thread
        self.port = listen_port
        self.capture_telemetry = capture_telemetry
        self.num_threads = num_threads
        if sync_mode is not None and not isinstance(sync_mode, nixl_thread_sync_t):
            raise TypeError(
                f"sync_mode must be a nixl_thread_sync_t (got {type(sync_mode).__name__!r})"
            )

        self.sync_mode = sync_mode
        if not isinstance(prog_thread_delay_us, int) or prog_thread_delay_us < 0:
            raise ValueError(
                "prog_thread_delay_us must be a non-negative int "
                f"(got {prog_thread_delay_us!r})"
            )
        self.prog_thread_delay_us = prog_thread_delay_us


class nixl_agent:
    """Main class for creating a NIXL agent and performing transfers.
    This class provides methods for initializing backends, creating descriptor lists,
    registering memory, performing data transfers, and destroying NIXL objects.

    Args:
        agent_name: Name of the agent, should be unique for clarity.
        nixl_conf: Optional configuration for the agent, described in nixl_agent_config.
        instantiate_all: Whether to instantiate all available backend plugins.
    """

    def __init__(
        self,
        agent_name: str,
        nixl_conf: Optional[nixl_agent_config] = None,
        instantiate_all: bool = False,
    ):
        if nixl_conf and instantiate_all:
            instantiate_all = False
            logger.warning(
                "Ignoring instantiate_all based on the provided config in agent creation."
            )
        if not nixl_conf:
            nixl_conf = nixl_agent_config()  # Using defaults set in nixl_agent_config

        default_sync_mode = (
            nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT
            if nixl_conf.enable_listen
            else nixl_thread_sync_t.NIXL_THREAD_SYNC_NONE
        )

        # Set agent config and instantiate an agent
        agent_config = nixlBind.nixlAgentConfig()
        agent_config.useProgThread = nixl_conf.enable_pthread
        agent_config.useListenThread = nixl_conf.enable_listen
        agent_config.listenPort = nixl_conf.port
        agent_config.syncMode = (nixl_conf.sync_mode or default_sync_mode).value
        agent_config.pthrDelay = nixl_conf.prog_thread_delay_us
        agent_config.lthrDelay = 100000
        agent_config.captureTelemetry = nixl_conf.capture_telemetry
        self.agent = nixlBind.nixlAgent(agent_name, agent_config)

        self.name = agent_name
        self._leaked_xfer_handles: list[int] = []
        self.notifs: dict[str, list[bytes]] = {}
        self.backends: dict[str, nixl_backend_handle] = {}
        self.backend_mems: dict[str, list[str]] = {}
        self.backend_options: dict[str, dict[str, str]] = {}

        self.plugin_list = self.agent.getAvailPlugins()
        if len(self.plugin_list) == 0:
            logger.error("No plugins available, cannot start transfers!")
            raise RuntimeError("No plugins available for NIXL, cannot start transfers!")

        self.plugin_b_options: dict[str, dict[str, str]] = {}
        self.plugin_mem_types: dict[str, list[str]] = {}

        if instantiate_all:
            nixl_conf.backends = self.plugin_list

        for bknd in nixl_conf.backends:
            if bknd not in self.plugin_list:
                logger.warning(
                    "Skipping backend registration %s due to the missing plugin.%s",
                    bknd,
                    _spelling_hint(bknd, self.plugin_list),
                )
            else:
                # TODO: improve population of init from nixl_conf
                init: dict[str, str] = {}
                if nixl_conf.num_threads > 0:
                    if bknd in ("UCX", "OBJ", "LIBFABRIC", "MOONCAKE"):
                        init["num_threads"] = str(nixl_conf.num_threads)
                    elif bknd == "GDS_MT":
                        init["thread_count"] = str(nixl_conf.num_threads)
                    elif bknd == "UCCL":
                        init["num_cpus"] = str(nixl_conf.num_threads)
                self.create_backend(bknd, init)

        self.nixl_mems = {
            "DRAM": nixlBind.DRAM_SEG,
            "VRAM": nixlBind.VRAM_SEG,
            "FILE": nixlBind.FILE_SEG,
            "BLOCK": nixlBind.BLK_SEG,
            "OBJ": nixlBind.OBJ_SEG,
            "cpu": nixlBind.DRAM_SEG,  # deprecated
            "cuda": nixlBind.VRAM_SEG,  # deprecated
        }
        self.nixl_ops = {
            "WRITE": nixlBind.NIXL_WRITE,
            "READ": nixlBind.NIXL_READ,
        }

        logger.info("Initialized NIXL agent: %s", agent_name)

    def __del__(self):
        # Best-effort cleanup of any leaked xfer handles belonging to this agent
        if getattr(self, "_leaked_xfer_handles", None):
            for h in list(self._leaked_xfer_handles):
                try:
                    self.agent.releaseXferReq(h)
                except Exception as e:
                    try:
                        logger.error(
                            "Failed to finalize leaked nixl_xfer_handle 0x%x: %s", h, e
                        )
                    except Exception:
                        pass
            self._leaked_xfer_handles.clear()

    def _load_plugin_params(self, plugin: str):
        if plugin not in self.plugin_list:
            return
        try:
            (backend_options, mem_types) = self.agent.getPluginParams(plugin)
            self.plugin_b_options[plugin] = backend_options
            self.plugin_mem_types[plugin] = mem_types
        except Exception:
            logger.warning("Failed to load params for plugin %s", plugin, exc_info=True)

    def get_plugin_list(self) -> list[str]:
        """Get the list of available plugins.

        Returns:
            List of plugin names.
        """
        return self.plugin_list

    def get_plugin_mem_types(self, backend: str) -> list[str]:
        """Get the memory types supported by a plugin.

        Args:
            backend: Name of the plugin.

        Returns:
            List of supported memory types.
        """
        if backend not in self.plugin_mem_types:
            self._load_plugin_params(backend)
        if backend not in self.plugin_mem_types:
            logger.warning(
                "Plugin %s is not available to get its supported mem types.%s",
                backend,
                _spelling_hint(backend, self.plugin_list),
            )
            return []
        return self.plugin_mem_types[backend]

    def get_plugin_params(self, backend: str) -> dict[str, str]:
        """Get the initialization parameters of a plugin.
        This is a dictionary of strings (option name) to strings (default value for that option).

        Args:
            backend: Name of the plugin to get params for.

        Returns:
            Dictionary of plugin parameters, described above.
        """
        if backend not in self.plugin_b_options:
            self._load_plugin_params(backend)
        if backend not in self.plugin_b_options:
            logger.warning(
                "Plugin %s is not available to get its parameters.%s",
                backend,
                _spelling_hint(backend, self.plugin_list),
            )
            return {}
        return self.plugin_b_options[backend]

    def get_backend_mem_types(self, backend: str) -> list[str]:
        """Get the memory types supported by a backend.
        Here, a backend means an initialized plugin.
        After a plugin is initialized, the supported memory types might have changed.
        This function is for getting a refreshed list of those memory types.

        Args:
            backend: Name of the backend.

        Returns:
            List of supported memory types.
        """
        if backend in self.backend_mems:
            return self.backend_mems[backend]
        else:
            logger.warning(
                "Backend %s not instantiated to get its supported mem types.%s",
                backend,
                _spelling_hint(backend, self.backends),
            )
            return []

    def get_backend_params(self, backend: str) -> dict[str, str]:
        """Get the parameters of a backend.
        Here, a backend means an initialized plugin.
        Available initialization parameters (described above) might have changed after initialization.
        This function is for getting a refreshed list of those parameters.

        Args:
            backend: Name of the backend.

        Returns:
            Dictionary of backend parameters, described in get_plugin_params.
        """
        if backend in self.backend_options:
            return self.backend_options[backend]
        else:
            logger.warning(
                "Backend %s not instantiated to get its parameters.%s",
                backend,
                _spelling_hint(backend, self.backends),
            )
            return {}

    def get_backend_capabilities(self, backend: str) -> list[str]:
        """Get the capabilities of a backend.
        Here, a backend means an initialized plugin. Capabilities belong to the
        initialized backend and can depend on its initialization parameters.

        Args:
            backend: Name of the backend.

        Returns:
            List of capability names, such as "REMOTE" for operations with other
            agents, "LOCAL" for operations within this agent, "NOTIF" for
            notifications, "TRACE_CONTEXT" for carrying trace context,
            "XFER_CANCEL" for canceling in-flight transfers,
            "TRANSFORM" for data transformations that require explicit backend selection,
            "NOTIF_CALLBACK" for delivering notifications to monitors,
            "COMPLETION" for reporting transfer completions, and
            "PREP_RAW_DESCS" for zero-copy request preparation, without intermediate
            descriptor lists.
        """
        if backend not in self.backends:
            logger.warning(
                "Backend %s not instantiated to get its capabilities.%s",
                backend,
                _spelling_hint(backend, self.backends),
            )
            return []
        return self.agent.getBackendCapabilities(self.backends[backend])

    def _backend_handle(self, backend: str) -> nixl_backend_handle:
        """The handle of a created backend; the error suggests a near-miss name."""
        try:
            return self.backends[backend]
        except KeyError:
            raise _UnknownBackendError(
                f"Backend '{backend}' not found. Available backends: "
                f"{list(self.backends)}.{_spelling_hint(backend, self.backends)}"
            ) from None

    def _backend_handles(self, backends: list[str]) -> list[nixl_backend_handle]:
        """Each named backend's handle once, in first-occurrence order."""
        return list(dict.fromkeys(self._backend_handle(name) for name in backends))

    def create_backend(self, backend: str, initParams: dict[str, str] = {}):
        """Initialize a backend with the specified initialization parameters, described above.

        Args:
            backend: Name of the backend.
            initParams: Dictionary of initialization parameters.
        """
        try:
            handle = self.agent.createBackend(backend, initParams)
        except nixlBind.nixlNotFoundError:
            hint = _spelling_hint(backend, self.agent.getAvailPlugins())
            if hint:
                logger.warning("Backend plugin %s not found.%s", backend, hint)
            raise
        self.backends[backend] = handle

        (backend_options, mem_types) = self.agent.getBackendParams(
            self.backends[backend]
        )
        self.backend_mems[backend] = mem_types
        self.backend_options[backend] = backend_options
        logger.info("Backend %s was instantiated", backend)

    def register_memory(
        self,
        reg_list,
        mem_type: Optional[str] = None,
        backends: list[str] = [],
    ) -> nixlBind.nixlRegDList:
        """Register memory regions, optionally with specified backends.

        Args:
            reg_list: List of either memory regions, tensors, or nixlRegDList to register.
            mem_type: Optional memory type, necessary if specifying a list of memory regions.
            backends: Optional list of backend names for registration, otherwise NIXL will try to
                register with all backends that support this memory type. Each backend is used
                once, in first-occurrence order.

        Returns:
            nixlRegDList for the registered memory, can be used with deregister_memory.
        """
        reg_descs = self.get_reg_descs(reg_list, mem_type)

        handle_list = self._backend_handles(backends)
        self.agent.registerMem(reg_descs, handle_list)

        return reg_descs

    def deregister_memory(
        self, dereg_list: nixlBind.nixlRegDList, backends: list[str] = []
    ):
        """Deregister memory regions from the specified backends.

        Args:
            dereg_list: nixlRegDList of memory to deregister, received from register_memory or get_reg_descs.
            backends: Optional list of backend names for deregistration, otherwise NIXL will deregister
                with all the backends that have these memory regions registered.
        """
        handle_list = self._backend_handles(backends)
        self.agent.deregisterMem(dereg_list, handle_list)

    def query_memory(
        self, reg_list, backend: str, mem_type: Optional[str] = None
    ) -> list[Optional[dict[str, str]]]:
        """Query information about memory/storage for a specific backend.

        Args:
            reg_list: List of either memory regions, tensors, or nixlRegDList to query.
            backend: Backend name for querying.
            mem_type: Optional memory type, necessary if specifying a list of memory regions.

        Returns:
            List of query results where each item is either None if not found, or a dictionary with the info
        """
        reg_descs = self.get_reg_descs(reg_list, mem_type)

        # Get the backend handle
        if backend not in self.backends:
            raise ValueError(
                f"Backend '{backend}' not found. Available backends: "
                f"{list(self.backends)}.{_spelling_hint(backend, self.backends)}"
            )

        return self.agent.queryMem(reg_descs, self.backends[backend])

    def make_connection(
        self, remote_agent: Union[str, bytes], backends: list[str] = []
    ):
        """Proactively establish a connection with a remote agent,
        which will reduce the time spent in the first transfer between the two agents.
        NIXL will establish the connection for all the backends that talk to that remote
        agent, or limit to the set of backends passed through the backends argument.
        This function is optional.

        Args:
            backends: Optional list of backend names to limit the connections to specific backends
            remote_agent: Name of the remote agent.
        """
        handle_list = self._backend_handles(backends)

        self.agent.makeConnection(remote_agent, handle_list)

    def prep_xfer_dlist(
        self,
        agent_name: str,
        xfer_list,
        mem_type: Optional[str] = None,
        backends: list[str] = [],
    ) -> nixl_prepped_dlist_handle:
        """Prepare a transfer descriptor list for data transfer.
        Later, elements from this list can be used to create a transfer request by index.
        It should be done on the initiator agent, and for both sides of a transfer.
        Considering loopback, there are 3 modes for agent_name:
        - For local descriptors, it is set to NIXL_INIT_AGENT,
        indicating that this is a local preparation to be used as local_side handle.
        - For remote descriptors, it is set to the remote name, indicating
        that this is remote side preparation to be used for remote_side handle.
        - For loopback descriptors, it is set to local agent's name, indicating that
        this is for a loopback (local) transfer to be used for remote_side handle
        Preparation succeeds if there exists at least one backend that can handle all
        elements in the descriptor list.

        Args:
            agent_name: Name of the agent. It can be "NIXL_INIT_AGENT", local agent name, or remote agent name
            xfer_list: List of transfer descriptors, can be list of memory region tuples, tensors,
                Nx3 numpy array, or nixlXferDList. See get_xfer_descs for more details on the structure.
                Nx5 numpy array is taken as a compressed (strided) list, where `count` blocks of `len`
                bytes are spaced `stride` bytes apart (stride == len is dense), with start address
                of `address`, in the form (address, len, device ID, stride, count).
            mem_type: Optional memory type necessary for list of memory regions, mandatory for Nx5 arrays.
            backends: Optional list of backend names to limit which backends are used during preparation

        Returns:
            Opaque handle to the prepared transfer descriptor list.
        """
        is_strided = (
            isinstance(xfer_list, np.ndarray)
            and xfer_list.ndim == 2
            and xfer_list.shape[1] == 5
        )

        is_local = agent_name == "NIXL_INIT_AGENT" or agent_name == ""
        if is_local:
            agent_name = nixlBind.NIXL_INIT_AGENT

        handle_list = self._backend_handles(backends)

        if is_strided:
            if mem_type is None:
                raise ValueError("Please specify a mem type for strided descriptors")
            # An Nx5 array carries no memory type, so it is passed separately
            handle = self.agent.prepXferDlist(
                agent_name, self.nixl_mems[mem_type], xfer_list, handle_list
            )
        else:
            descs = self.get_xfer_descs(xfer_list, mem_type)
            handle = self.agent.prepXferDlist(agent_name, descs, handle_list)
        return nixl_prepped_dlist_handle(self, handle)

    def estimate_xfer_cost(self, req_handle: nixl_xfer_handle) -> tuple[int, int, int]:
        """Estimate the cost of a transfer operation.
        Times are in microseconds and the method indicates how the estimation was performed.

        Args:
            req_handle: Handle to the transfer operation.

        Returns:
            Tuple of duration, error margin, method
        """
        duration, err_margin, method = self.agent.estimateXferCost(req_handle._handle)
        if method == nixlBind.NIXL_COST_ANALYTICAL_BACKEND:
            method = "ANALYTICAL_BACKEND"
        else:
            method = "UNKNOWN"
        return duration, err_margin, method

    def make_prepped_xfer(
        self,
        operation: str,
        local_xfer_side: nixl_prepped_dlist_handle,
        local_indices: Union[list[int], np.ndarray],
        remote_xfer_side: nixl_prepped_dlist_handle,
        remote_indices: Union[list[int], np.ndarray],
        notif_msg: bytes = b"",
        backends: list[str] = [],
        skip_desc_merge: bool = False,
        trace: Optional[dict[str, str]] = None,
        *,
        custom_param: bytes = b"",
        track_flags: int = 0,
    ) -> nixl_xfer_handle:
        """Prepare a transfer operation using prep_xfer_dlist handles.

        Args:
            operation: Type of operation ("WRITE" or "READ").
            local_xfer_side: Handle to the local transfer descriptor list,
                received from prep_xfer_dlist.
            local_indices: List or numpy array (dtype=int32) of indices for selecting local descriptors.
            remote_xfer_side: Handle to the remote (or loopback) transfer descriptor list,
                received from prep_xfer_dlist.
            remote_indices: List or numpy array (dtype=int32) of indices for selecting remote descriptors.
            notif_msg: Optional notification message to send after transfer is done.
                notif_msg should be bytes, as that is what will be returned to the target, but will work with str too.
            backends: Optional list of backend names to limit which backends NIXL can use.
            skip_desc_merge: Whether to skip descriptor merging optimization.
            trace: Optional W3C trace headers of the caller's span, as OpenTelemetry's inject() writes them into a dict.
                "traceparent" makes the request's span its child, in its trace, and its sampled flag decides whether the request is traced;
                "baggage", up to 8192 printable ASCII characters, is recorded with the request's trace and carried to the peer. Other keys are ignored.
            custom_param: Opaque bytes passed to the selected backend at request creation.
            track_flags: Bitmask selecting which per-entry transfer events to collect.

        Returns:
            Opaque handle for posting/checking transfer.
                The handle can be released by calling release_xfer_handle from agent, or release() method on itself.
        """
        op = self.nixl_ops[operation]
        handle_list = self._backend_handles(backends)
        trace_context, trace_baggage = _trace_headers(trace)

        handle = self.agent.makeXferReq(
            op,
            local_xfer_side._handle,
            local_indices,
            remote_xfer_side._handle,
            remote_indices,
            notif_msg,
            handle_list,
            skip_desc_merge,
            trace_context,
            trace_baggage,
            custom_param=custom_param,
            track_flags=track_flags,
        )

        return nixl_xfer_handle(self, handle)

    def initialize_xfer(
        self,
        operation: str,
        local_descs: nixlBind.nixlXferDList,
        remote_descs: nixlBind.nixlXferDList,
        remote_agent: Union[str, bytes],
        notif_msg: bytes = b"",
        backends: list[str] = [],
        trace: Optional[dict[str, str]] = None,
        *,
        custom_param: bytes = b"",
        track_flags: int = 0,
    ) -> nixl_xfer_handle:
        """Initialize a transfer operation. This is a combined API, to create a transfer request
        from two descriptor lists, where NIXL prepares the descriptor lists and then the transfer.
        If there are common descriptors across different transfer requests, using
        this combined API will result in repeated computation, such as validity checks and
        pre-processing done in the preparation step.

        Args:
            operation: Type of operation ("WRITE" or "READ").
            local_descs: List of local transfer descriptors, from get_xfer_descs.
            remote_descs: List of remote (or loopback) transfer descriptors, from get_xfer_descs.
            remote_agent: Name of the remote agent.
            notif_msg: Optional notification message.
                notif_msg should be bytes, as that is what will be returned to the target, but will work with str too.
            backends: Optional list of backend names to limit which backends NIXL can use.
            trace: Optional W3C trace headers of the caller's span, as OpenTelemetry's inject() writes them into a dict.
                "traceparent" makes the request's span its child, in its trace, and its sampled flag decides whether the request is traced;
                "baggage", up to 8192 printable ASCII characters, is recorded with the request's trace and carried to the peer. Other keys are ignored.
            custom_param: Opaque bytes passed to the selected backend at request creation.
            track_flags: Bitmask selecting which per-entry transfer events to collect.

        Returns:
            Opaque handle for posting/checking transfer.
                The handle can be released by calling release_xfer_handle from agent, or release() method on itself.
        """
        op = self.nixl_ops[operation]
        handle_list = self._backend_handles(backends)
        trace_context, trace_baggage = _trace_headers(trace)

        handle = self.agent.createXferReq(
            op,
            local_descs,
            remote_descs,
            remote_agent,
            notif_msg,
            handle_list,
            trace_context,
            trace_baggage,
            custom_param=custom_param,
            track_flags=track_flags,
        )

        return nixl_xfer_handle(self, handle)

    def transfer(
        self,
        handle: nixl_xfer_handle,
        notif_msg: bytes = b"",
        monitor: Optional[nixl_completion_monitor] = None,
        trace: Optional[dict[str, str]] = None,
    ) -> str:
        """Initiate a data transfer operation.
        After calling this, the transfer state can be checked asynchronously till completion.
        In case of small transfers that are completed as part of the call itself, return value
        will be "DONE", otherwise "PROC" or "ERR".

        Args:
            handle: Handle to the transfer operation, from make_prepped_xfer, or initialize_xfer.
            notif_msg: Optional notification message can be specified or updated per transfer call.
                notif_msg should be bytes, as that is what will be returned to the target, but will work with str too.
            monitor: Optional completion monitor to attach the transfer to, also when it is
                completed as part of the call itself.
            trace: Optional W3C trace headers of the caller's span for this post alone, as OpenTelemetry's inject() writes them into a dict.
                "traceparent" makes the post's span its child; without "baggage" the post takes the request's. Other keys are ignored.
                It does not change which notification is sent.

        Returns:
            Status of the transfer operation ("DONE", "PROC", or "ERR").
        """
        trace_context, trace_baggage = _trace_headers(trace)
        native_monitor = monitor._monitor if monitor is not None else None
        try:
            status = self.agent.postXferReq(
                handle._handle, notif_msg, native_monitor, trace_context, trace_baggage
            )
        except BaseException:
            # The post failed, or a signal handler raised after it: follow the C++ state
            prev = handle._monitor
            if monitor is not None and monitor._monitor._contains(handle._handle):
                handle._set_monitor(monitor)
            elif prev is not None and not prev._monitor._contains(handle._handle):
                prev._handles.pop(handle._handle, None)
            raise
        handle._set_monitor(monitor)
        if status == nixlBind.NIXL_SUCCESS:
            return "DONE"
        elif status == nixlBind.NIXL_IN_PROG:
            return "PROC"
        else:
            return "ERR"

    def check_xfer_state(self, handle: nixl_xfer_handle) -> str:
        """Check the state of a transfer operation.

        Args:
            handle: Handle to the transfer operation, from make_prepped_xfer, or initialize_xfer.

        Returns:
            Status of the transfer operation ("DONE", "PROC", or "ERR").
        """
        status = self.agent.getXferStatus(handle._handle)
        if status == nixlBind.NIXL_SUCCESS:
            return "DONE"
        elif (
            status == nixlBind.NIXL_IN_PROG or status == nixlBind.NIXL_IN_PROG_WITH_ERR
        ):
            return "PROC"
        else:
            return "ERR"

    def get_xfer_status_with_events(
        self,
        handle: nixl_xfer_handle,
        events: nixlBind.nixlXferEntryEvents,
    ) -> int:
        """
        @brief Poll per-entry transfer status for requests created with track_flags.

        Pass the same ``nixlXferEntryEvents`` instance on each poll to avoid per-call
        allocations (append-only event list). Does not raise for in-progress statuses.

        @param handle Transfer handle from make_prepped_xfer or initialize_xfer (must have been
               created with non-zero track_flags).
        @param events Container created once (e.g. ``nixlBind.nixlXferEntryEvents()``) and reused.
        @return Raw status code (nixl_status_t), e.g. NIXL_SUCCESS, NIXL_IN_PROG,
                NIXL_IN_PROG_WITH_ERR, or an error code.
        """
        return self.agent.getXferStatus(handle._handle, events)

    def get_xfer_telemetry(
        self, handle: nixl_xfer_handle
    ) -> nixlBind.nixlXferTelemetry:
        """Get telemetry information of a transfer request.
        The output object has three time values fields in microseconds
        (startTime, postDuration, xferDuration), as well as integer totalBytes transferred
        for the request, and integer descCount representing number of descriptors involved
        (for example if there was some merging of descriptors).

        Args:
            handle: Handle to the transfer operation, from make_prepped_xfer or initialize_xfer.

        Returns:
            nixlXferTelemetry object
        """
        return self.agent.getXferTelemetry(handle._handle)

    def get_xfer_trace_info(
        self, handle: nixl_xfer_handle
    ) -> Optional[nixlBind.nixlXferTraceInfo]:
        """Get the trace identity of a transfer request, as its trace records carry it.
        The output object has the integer requestId (the NVTX payload and
        nixl.xfer_request_id), the integer execution number of the latest accepted post
        (0 before any), and that post's W3C traceparent string (the request's before any post).

        Args:
            handle: Handle to the transfer operation, from make_prepped_xfer or initialize_xfer.

        Returns:
            nixlXferTraceInfo object, or None if the request has no trace identity, such as
            when no tracing backend was active at its creation or the request is unsampled,
            if its latest post was not recorded, or if the handle was released.
        """
        if handle._released:
            return None
        return self.agent.getXferTraceInfo(handle._handle)

    def query_xfer_backend(self, handle: nixl_xfer_handle) -> str:
        """Query the backend that was chosen for a transfer operation.

        Args:
            handle: Handle to the transfer operation.

        Returns:
            Name of the backend decided for the transfer.
        """
        b_handle = self.agent.queryXferBackend(handle._handle)
        # this works because there should not be multiple matching handles in the Dict
        return next(
            backendS
            for backendS, backendH in self.backends.items()
            if backendH == b_handle
        )

    def cancel_xfer_handle(self, handle: nixl_xfer_handle) -> None:
        """Ask the backend to cancel an in-flight transfer.
        If the backend cannot cancel, nothing happens and the transfer runs to completion.
        After the call, poll check_xfer_state() until it is not "PROC", then release the
        handle. The transfer owns the buffers until then. Cancellation only makes "ERR"
        more likely.

        Args:
            handle: Handle to a posted transfer operation from initialize_xfer or make_xfer.

        Raises:
            nixlInvalidParamError: the handle was released.
        """
        if handle._released:
            raise nixlBind.nixlInvalidParamError("transfer handle was released")
        self.agent.cancelXferReq(handle._handle)

    def release_xfer_handle(self, handle: nixl_xfer_handle):
        """Release a transfer handle without canceling an active transfer.

        On refusal, the handle remains valid. Keep the agents, buffers, and memory
        registrations alive. Poll a pending transfer with check_xfer_state() and
        retry after completion. A transfer still reported in progress, including
        an in-flight notification, cannot be released. Backend failures may prevent release
        indefinitely; agent destruction is not a completion barrier for
        outstanding handles.

        Args:
            handle: Handle to the transfer operation from initialize_xfer or make_xfer.

        Raises:
            nixlRepostActiveError: The transfer is still active, or the backend
                refused release. Only
                successful release invalidates the handle.
        """
        handle.release()

    def release_dlist_handle(self, handle: nixl_prepped_dlist_handle):
        """Release a descriptor list handle, which internally frees the memory used for the handle.

        Args:
            handle: Handle to the descriptor list from make_prepped_dlist.
        """
        handle.release()

    """
    @brief Prepare a memory view handle for either a local or remote
           descriptor list. The underlying pybind11 overloads of
           nixlAgent::prepMemView are dispatched by the descriptor list type:
             - Local : prep_mem_view(dlist: nixlXferDList, backends=[])
             - Remote: prep_mem_view(dlist: nixlRemoteDList, backends=[])
           Build the remote list with get_remote_descs.
           Returns the raw uintptr handle; pair with release_mem_view to free.

    @param dlist A local (nixlXferDList) or remote (nixlRemoteDList) dlist.
    @param backends Optional list of backend names to limit the preparation to.
    @return Opaque uintptr handle for the memory view.
    @note Requires NIXL built against a UCX with the GPU device API (probe via
          nixl._bindings.HAVE_UCX_GPU_DEVICE_API); otherwise the backend raises
          nixlBackendError. The descriptors must reference device (VRAM) memory,
          and an active CUDA context must already exist when the owning agent is
          created. For a remote dlist, the remote agent's metadata -- including
          the registered region being viewed -- must be loaded first via
          add_remote_agent.
    """

    def prep_mem_view(
        self,
        dlist: Union[nixlBind.nixlXferDList, nixlBind.nixlRemoteDList],
        *,
        backends: Optional[list[str]] = None,
    ) -> int:
        handle_list = self._backend_handles(backends or [])
        return self.agent.prepMemView(dlist, handle_list)

    """
    @brief Release a memory view handle previously returned by prep_mem_view.

    @param mvh uintptr handle returned by prep_mem_view.
    """

    def release_mem_view(self, mvh: int) -> None:
        self.agent.releaseMemView(mvh)

    def add_notif_monitor(
        self, monitor: nixl_notification_monitor, prefix: bytes
    ) -> None:
        """Route notifications matching a byte prefix to the given monitor.

        Registration can happen before backend creation. Delivery depends on
        the receiving backend's callback support and progress.

        Prefixes of an agent must be disjoint, and b"" adds the default route for
        messages with no matching prefix. A prefix that overlaps an existing one,
        or a second default, raises nixlInvalidParamError. Remove the existing
        subscription first to replace it.
        The monitor keeps this agent alive until the subscription is removed.
        Closing or dropping the monitor removes all its subscriptions.
        """
        monitor._subscribe(self, prefix)

    def remove_notif_monitor(
        self, monitor: nixl_notification_monitor, prefix: bytes
    ) -> bool:
        """Remove this agent's subscription of the monitor to exactly this prefix.

        Return False if the monitor has no such subscription. Already queued
        notifications remain available on the monitor.
        """
        return monitor._unsubscribe(self, prefix)

    def get_new_notifs(self, backends: list[str] = []) -> dict[str, list[bytes]]:
        """Get new notifications that have come to the agent.

        Args:
            backends: Optional list of backend names to limit which backends are checked for notifications.

        Returns:
            Dictionary of new notifications.
                Return Dict is a map of remote agent names to a list of notification messages from that agent.
        """
        handle_list = self._backend_handles(backends)
        return self.agent.getNotifs({}, handle_list)

    def update_notifs(self, backends: list[str] = []) -> dict[str, list[bytes]]:
        """Update notifications in a map
        Same as get_new_notifs, but returns all unhandled notifications in agent.

        Args:
            backends: Optional list of backend names to limit which backends are checked for notifications.

        Returns:
            Dictionary of updated notifications.
        """
        handle_list = self._backend_handles(backends)
        self.notifs = self.agent.getNotifs(self.notifs, handle_list)  # Adds new notifs
        return self.notifs

    def check_remote_xfer_done(
        self,
        remote_agent_name: Union[str, bytes],
        lookup_tag: bytes,
        backends: list[str] = [],
        tag_is_prefix=True,
    ) -> bool:
        """Check if a remote transfer is done with a specific notification.
        Will only remove the notification that is found.

        Args:
            remote_agent_name: Text name or UTF-8 bytes returned by add_remote_agent.
            lookup_tag: A tag to match against available messages in the notification map.
                The tag Can be the same as the entire expected message.
            backends: Optional list of backend names to limit which backends are checked for notifications.
            tag_is_prefix: Optionally specify that the tag you want to search with is just a prefix, or can be search as a substring of the full message.

        Returns:
            True if the notification is found, False otherwise.
        """
        handle_list = self._backend_handles(backends)
        self.notifs = self.agent.getNotifs(self.notifs, handle_list)  # Adds new notifs
        if isinstance(remote_agent_name, bytes):
            try:
                remote_agent_name = remote_agent_name.decode("utf-8")
            except UnicodeDecodeError:
                # Notification keys from the binding are UTF-8 text.
                return False
        found = False
        message = None

        if remote_agent_name in self.notifs:
            for msg in self.notifs[remote_agent_name]:
                if (tag_is_prefix and msg.startswith(lookup_tag)) or (
                    not tag_is_prefix and lookup_tag in msg
                ):
                    message = msg
                    found = True
                    break
        if message is not None:
            self.notifs[remote_agent_name].remove(message)
        return found

    def send_notif(
        self,
        remote_agent_name: Union[str, bytes],
        notif_msg: bytes,
        backend: Optional[str] = None,
        trace: Optional[dict[str, str]] = None,
    ):
        """Send a standalone notification to a remote agent, not bound to a transfer.

        Args:
            remote_agent_name: Name of the remote agent.
            notif_msg: Message to send, it will be received as bytes.
                notif_msg should be bytes, as that is what will be returned to the target, but will work with str too.
            backends: Optional a backend name to use to send the notifications.
            trace: Optional W3C trace headers of the caller's span, as OpenTelemetry's inject() writes them into a dict.
                "traceparent" makes the notification's span its child, and the receiver records the notification under it;
                "baggage" is recorded with the notification's trace and carried to the receiver. Other keys are ignored.
        """
        trace_context, trace_baggage = _trace_headers(trace)
        if backend is None:
            self.agent.genNotif(
                remote_agent_name, notif_msg, [], trace_context, trace_baggage
            )
        else:
            self.agent.genNotif(
                remote_agent_name,
                notif_msg,
                [self.backends[backend]],
                trace_context,
                trace_baggage,
            )

    def get_agent_metadata(self) -> bytes:
        """Get the full metadata of the local agent.

        Returns:
            Metadata of the local agent, in bytes.
        """
        return self.agent.getLocalMD()

    def get_partial_agent_metadata(
        self,
        descs: nixlBind.nixlRegDList,
        inc_conn_info: bool = False,
        backends: list[str] = [],
    ) -> bytes:
        """Get partial metadata of the local agent.

        Args:
            descs: The list of descriptors to include metadata about.
                List can be empty if only trying to send connection info.
            inc_conn_info: Whether to include connection info in the metadata.
            backends: List of backends to consider when constructing partial metadata.

        Returns:
            Metadata of the local agent, in bytes.
        """
        handle_list = self._backend_handles(backends)
        return self.agent.getLocalPartialMD(descs, inc_conn_info, handle_list)

    def add_remote_agent(self, metadata: bytes) -> bytes:
        """Add a remote agent using its metadata. After this call, current agent can
        initiate transfers towards the remote agent.

        Args:
            metadata: Metadata of the remote agent, received out-of-band in bytes.

        Returns:
            Name of the added remote agent as bytes.
        """
        agent_name = self.agent.loadRemoteMD(metadata)
        return agent_name

    def remove_remote_agent(self, agent: Union[str, bytes]) -> bool:
        """Remove a remote agent. After this call, current agent cannot initiate
        transfers towards the remote agent specified in the call anymore.
        This call will also result in a disconnect between the two agents.

        Args:
            agent: Name of the remote agent.

        Returns:
            True if the remote agent was removed, False if no metadata was loaded
            for it, for example because it was already removed or the peer
            invalidated it.

        Raises:
            nixlInvalidParamError: If agent is this agent's own name.
            nixlBackendError: If a backend fails to disconnect from the agent. Other
                backend failures raise their matching nixl error.
        """
        return self.agent.invalidateRemoteMD(agent) == nixlBind.NIXL_SUCCESS

    def send_local_metadata(self, ip_addr: str = "", port: int = DEFAULT_COMM_PORT):
        """Send all of your metadata to a peer or central metadata server.

        Args:
            ip_addr: If specified, will only send metadata to one peer by IP address.
                Otherwise, metadata will be sent to central metadata server, if supported.
            port: If specified next to ip_addr, will try to send to this specific port of a peer.
                Ignored when sending to a central metadata server.
        """
        self.agent.sendLocalMD(ip_addr, port)

    def send_partial_agent_metadata(
        self,
        descs: nixlBind.nixlRegDList,
        inc_conn_info: bool = False,
        backends: list[str] = [],
        ip_addr: str = "",
        port: int = DEFAULT_COMM_PORT,
        label: str = "",
    ):
        """Send partial metadata of the local agent to a peer or central metadata server.

        Args:
            descs: The list of descriptors to include metadata about.
                List can be empty if only trying to send connection info.
            inc_conn_info: Whether to include connection info in the metadata.
            backends: List of backends to consider when constructing partial metadata.
            ip_addr: If specified, will only send metadata to one peer by IP address.
                Otherwise, metadata will be sent to central metadata server, if supported.
            port: If specified next to ip_addr, will try to send to this specific port of a peer.
                Ignored when sending to a central metadata server.
            label: Label to use for the metadata when sending to central metadata server.
                Ignored when sending to a peer.
        """
        handle_list = self._backend_handles(backends)
        self.agent.sendLocalPartialMD(
            descs, inc_conn_info, handle_list, ip_addr, port, label
        )

    def fetch_remote_metadata(
        self,
        remote_agent: Union[str, bytes],
        ip_addr: str = "",
        port: int = DEFAULT_COMM_PORT,
        label: str = "",
    ):
        """Request metadata be retrieved from central metadata server or sent by peer.

        Args:
            ip_addr: If specified, will request metadata from one peer by IP address.
            port: If specified, will try to request on specific port.
        """
        self.agent.fetchRemoteMD(remote_agent, ip_addr, port, label)

    def invalidate_local_metadata(
        self, ip_addr: str = "", port: int = DEFAULT_COMM_PORT
    ):
        """Invalidate your own metadata in the central metadata server, or from a specific peer.

        Args:
            ip_addr: If specified, will only send invalidation to one peer by IP address.
            port: If specified, will try to send to specific port.
        """
        self.agent.invalidateLocalMD(ip_addr, port)

    def check_remote_metadata(
        self, agent: Union[str, bytes], descs: nixlBind.nixlXferDList = None
    ) -> bool:
        """Check if the remote metadata for a specific agent is available.
        When partial metadata methods are used, the descriptor list in question can be specified.

        Args:
            agent: Name of the remote agent.

        Returns:
            True if available, False otherwise
        """
        if descs is None:  # Just empty list, mem_type not important
            descs = nixlBind.nixlXferDList(nixlBind.DRAM_SEG)
        if self.agent.checkRemoteMD(agent, descs) == nixlBind.NIXL_SUCCESS:
            return True
        else:
            return False

    @staticmethod
    def _tensor_mem_type(tensor: torch.Tensor) -> str:
        return "DRAM" if tensor.get_device() == -1 else "VRAM"

    def _tensor_list_descs(self, tensors, desc_type):
        first = tensors[0]
        device = first.device
        device_id = first.get_device()
        if device_id == -1:  # DRAM
            device_id = 0

        # Fill the binding's Nx3 buffer without a NumPy slice assignment per tensor.
        rows = np.empty((len(tensors), 3), dtype=np.uint64)
        view = memoryview(rows)
        for i in range(len(rows)):
            tensor = tensors[i]
            if tensor.device != device:
                logger.error(
                    "Tensor %d is on %s, expected device %s", i, tensor.device, device
                )
                return None
            if not tensor.is_contiguous():
                logger.error("Please use a list of contiguous Tensors")
                return None
            view[i, 0] = tensor.data_ptr()
            view[i, 1] = tensor.numel() * tensor.element_size()
            view[i, 2] = device_id
        return desc_type(self.nixl_mems[self._tensor_mem_type(first)], rows)

    def get_xfer_descs(
        self,
        descs,
        mem_type: Optional[str] = None,
    ) -> nixlBind.nixlXferDList:
        # can add check for DLPack input

        """Get nixlXferDList from different input types:
        a) list of 3 element tuples (address, len, device ID) alongside a mandatory memory type
        b) a tensor
        c) a list of tensors
        d) a Nx3 2D numpy array, each row defines a single descriptor (address, len, device ID),
        alongside a mandatory memory type
        e) passes along if an xfer_dlist is given.

        Args:
            descs: List of any of the above types
            mem_type: Optional memory type necessary for (a).

        Returns:
            Transfer descriptor list, nixlXferDList.
        """
        if isinstance(descs, nixlBind.nixlXferDList):
            return descs
        elif isinstance(descs, nixlBind.nixlRegDList):
            logger.error("RegList type detected for transfer, please use XferList")
            new_descs = None
        elif _is_torch_tensor(descs):
            if descs.is_contiguous():
                mem_type = self._tensor_mem_type(descs)
                base_addr = descs.data_ptr()
                region_len = descs.numel() * descs.element_size()
                gpu_id = descs.get_device()
                if gpu_id == -1:  # DRAM
                    gpu_id = 0
                new_descs = nixlBind.nixlXferDList(
                    self.nixl_mems[mem_type], [(base_addr, region_len, gpu_id)]
                )
            else:
                logger.error("Please use a list of contiguous Tensors")
                new_descs = None
        elif isinstance(descs, np.ndarray):
            if mem_type is not None and descs.ndim == 2 and descs.shape[1] == 3:
                new_descs = nixlBind.nixlXferDList(self.nixl_mems[mem_type], descs)
            elif mem_type is None:
                logger.error("Please specify a mem type if not using Tensors")
                new_descs = None
            else:
                logger.error(
                    "Nx3 shape required for transfer descriptor list from numpy array"
                )
                new_descs = None
        elif isinstance(descs, (list, tuple)) and len(descs) == 0:
            if mem_type is not None:
                new_descs = nixlBind.nixlXferDList(self.nixl_mems[mem_type])
            else:
                logger.error("Please specify a mem type if not using Tensors")
                new_descs = None
        elif isinstance(descs[0], tuple):
            if mem_type is not None and len(descs[0]) == 3:
                new_descs = nixlBind.nixlXferDList(self.nixl_mems[mem_type], descs)
            elif mem_type is None:
                logger.error("Please specify a mem type if not using Tensors")
                new_descs = None
            else:
                logger.error("3-tuple list needed for transfer")
                new_descs = None
        elif _is_torch_tensor(descs[0]):  # List[torch.Tensor]:
            new_descs = self._tensor_list_descs(descs, nixlBind.nixlXferDList)
        else:
            new_descs = None

        return new_descs

    """
    @brief Get nixlRemoteDList from different input types:
            a) list of 4 element tuples (address, len, device ID, remote agent name)
               alongside a mandatory memory type.
            b) passes along if a nixlRemoteDList is given.

    @param descs List of any of the above types.
    @param mem_type Optional memory type necessary for (a).
    @return Remote descriptor list, nixlRemoteDList.
    """

    def get_remote_descs(
        self,
        descs: Union[nixlBind.nixlRemoteDList, list[tuple]],
        mem_type: Optional[str] = None,
    ) -> nixlBind.nixlRemoteDList:
        if isinstance(descs, nixlBind.nixlRemoteDList):
            return descs
        elif isinstance(descs, (list, tuple)) and len(descs) == 0:
            if mem_type is not None:
                new_descs = nixlBind.nixlRemoteDList(self.nixl_mems[mem_type])
            else:
                logger.error("Please specify a mem type")
                new_descs = None
        elif isinstance(descs[0], tuple):
            if (mem_type is not None) and (len(descs[0]) == 4):
                new_descs = nixlBind.nixlRemoteDList(self.nixl_mems[mem_type], descs)
            elif mem_type is None:
                logger.error("Please specify a mem type")
                new_descs = None
            else:
                logger.error(
                    "4-tuple list (addr, len, dev_id, agent_name) needed for remote descriptors"
                )
                new_descs = None
        else:
            new_descs = None

        return new_descs

    def get_reg_descs(
        self,
        descs,
        mem_type: Optional[str] = None,
    ) -> nixlBind.nixlRegDList:
        # can add check for DLPack input

        """Get nixlRegDList from different input types:
        a) list of 4 element tuples (address, len, device ID, meta info) alongside a mandatory memory type
        b) a tensor
        c) a list of tensors
        d) a Nx3 2D numpy array, each row defines a single descriptor (address, len, device ID),
        alongside a mandatory memory type. Empty meta info will be considered for each descriptor.
        e) passes along if a reg_dlist is given.

        Args:
            descs: List of any of the above types
            mem_type: Optional memory type necessary for (a).

        Returns:
            Registration descriptor list, nixlRegDList.
        """
        if isinstance(descs, nixlBind.nixlRegDList):
            return descs
        elif isinstance(descs, nixlBind.nixlXferDList):
            logger.error("XferList type detected for registration, please use RegList")
            new_descs = None
        elif _is_torch_tensor(descs):
            if descs.is_contiguous():
                mem_type = self._tensor_mem_type(descs)
                base_addr = descs.data_ptr()
                region_len = descs.numel() * descs.element_size()
                gpu_id = descs.get_device()
                if gpu_id == -1:  # DRAM
                    gpu_id = 0
                new_descs = nixlBind.nixlRegDList(
                    self.nixl_mems[mem_type], [(base_addr, region_len, gpu_id, "")]
                )
            else:
                logger.error("Please use a list of contiguous Tensors")
                new_descs = None
        elif isinstance(descs, np.ndarray):
            if mem_type is not None and descs.ndim == 2 and descs.shape[1] == 3:
                new_descs = nixlBind.nixlRegDList(self.nixl_mems[mem_type], descs)
            elif mem_type is None:
                logger.error("Please specify a mem type if not using Tensors")
                new_descs = None
            else:
                logger.error(
                    "Nx3 shape required for transfer descriptor list from numpy array"
                )
                new_descs = None
        elif isinstance(descs, (list, tuple)) and len(descs) == 0:
            if mem_type is not None:
                new_descs = nixlBind.nixlRegDList(self.nixl_mems[mem_type])
            else:
                logger.error("Please specify a mem type if not using Tensors")
                new_descs = None
        elif isinstance(descs[0], tuple):
            if mem_type is not None and len(descs[0]) == 4:
                new_descs = nixlBind.nixlRegDList(self.nixl_mems[mem_type], descs)
            elif mem_type is None:
                logger.error("Please specify a mem type if not using Tensors")
                new_descs = None
            else:
                logger.error("4-tuple list needed for registration")
                new_descs = None
        elif _is_torch_tensor(descs[0]):  # List[torch.Tensor]:
            new_descs = self._tensor_list_descs(descs, nixlBind.nixlRegDList)
        else:
            new_descs = None

        return new_descs

    def get_serialized_descs(self, descs) -> bytes:
        """Serialize NIXL descriptor list with pickle.

        Args:
            descs: NIXL list to serialize.

        Returns:
            Serialized descriptor list.
        """
        return pickle.dumps(descs)

    def deserialize_descs(self, serialized_descs: bytes):
        """Deserialize NIXL descriptor list.

        Args:
            serialized_descs: Serialized NIXL descriptor list.

        Returns:
            Deserialized NIXL descriptor list.
        """
        return pickle.loads(serialized_descs)
