# NIXL Python API

The Python API can be found at `src/api/python/_api.py`. These are the pythonic APIs for NIXL, if more direct access to C++ style methods are desired,
the exact header implementation of `src/api/cpp` is done through pybind11 that can be found in `src/bindings/python`.

## Python API Features

The Python bindings provide access to the full NIXL API including:

- **Agent Management**: Create and configure NIXL agents
- **Memory Registration**: Register and deregister memory/storage
- **Transfer Operations**: Create and manage data transfers
- **Notification Monitors**: Wait for incoming notifications
- **QueryMem API**: Query memory/storage information and accessibility
- **Backend Management**: Create and configure different backends (UCX, GDS, etc.)

## Installation

### From PyPI

The nixl python API and libraries, including UCX, are available directly through PyPI:

```bash
pip install nixl
```

### From Source

To build from source, follow the main build instructions in the README.md, then install the Python bindings:

```bash
# From the root nixl directory
pip install .
```

## Waiting for transfers

Use `nixl_completion_monitor` with a backend that supports `COMPLETION`, such as
UCX with the progress thread enabled. Post, wait and release on the same thread.

`wait_any()` returns all ready handles as soon as one completes. `wait_all()` waits
for all handles. Both detach the handles they return, even on timeout. When
`monitor.fd()` becomes readable, call `monitor.wait_any(timeout_ms=0)` to collect results.

See [expanded_two_peers.py](../examples/python/expanded_two_peers.py) for an example
that uses one monitor for several batches of transfers.

## Waiting for notifications

On Linux, notification monitors expose a pollable file descriptor. You can
register a monitor before creating any backend. Delivery depends on the receiving
backend's callback support and progress. `wait_any()` waits on the monitor
queue. For a backend that relies on application-driven progress, use an agent
call that progresses receives, such as `get_new_notifs()` with UCX.

```python
from nixl import nixl_notification_monitor

# After exchanging metadata, with background progress on the target:
with nixl_notification_monitor() as incoming:
    target.add_notif_monitor(incoming, b"kv:")
    source.send_notif(target.name, b"kv:ready")

    for local_agent, remote_agent, message in incoming.wait_any(timeout_ms=5000):
        print(local_agent, remote_agent, message)
```

- `wait_any()` returns all queued notifications once at least one arrives.
  `timeout_ms=0` drains without blocking and `-1` waits indefinitely. A timed wait
  returns an empty list if no notification arrives. Use one consumer per monitor.
- A notification monitor can subscribe to multiple agents and byte prefixes.
  Nonempty prefixes for an agent must be disjoint. An empty prefix receives
  messages with no matching nonempty prefix, and an agent has at most one.
  Adding a prefix that overlaps an existing subscription of that agent, or a
  second default, raises `nixlInvalidParamError`. Call
  `agent.remove_notif_monitor(monitor, prefix)` first to replace a subscription.
  It returns whether the monitor had that subscription. Already queued messages
  remain available.
- Every message that matches a subscription goes to the monitor. Messages that
  match none, and all notifications of backends without callback support, remain
  available through `get_new_notifs()`. Like the agent's own notification queue,
  the monitor's queue is unbounded. Queued messages stay in memory until
  `wait_any()` returns them.
- Use `fd()` or `fileno()` with poll or an event loop. The descriptor is borrowed.
  When it becomes readable, call `wait_any(timeout_ms=0)` to drain the monitor.
  Remove any external reader before closing the monitor. `close()`, including at
  the end of a `with` block, wakes a blocking wait with `RuntimeError`, unregisters
  all subscriptions, and releases the descriptor once no wait still uses it.
  A monitor keeps each subscribed agent alive until its subscriptions are
  removed with `remove_notif_monitor()` or the monitor is closed.

## Backend initialization parameters

Backends expose their initialization parameters through `get_plugin_params(backend)`, which
returns the defaults. Override the values you need before passing the map to `create_backend`:

```python
from nixl import nixl_agent, nixl_agent_config

# backends=[] leaves backend creation to the caller. The default config
# initializes UCX, and a backend can only be created once per agent.
agent = nixl_agent("example_agent", nixl_agent_config(backends=[]))

params = agent.get_plugin_params("UCX")
params["ucx_error_handling_mode"] = "peer"   # or "none"
params["ucx_vram_memtype_hint"] = "auto"     # recommended default
agent.create_backend("UCX", params)
```

See [UCX backend initialization options](BackendGuide.md#ucx-backend-initialization-options)
for the supported UCX keys and their semantics. Note that `ucx_error_handling_mode` influences
UCP transport lane selection in addition to error reporting.

To keep one agent's transport selection unchanged and create another with explicit TCP
transport selection in the same process:

```python
primary = nixl_agent("primary")
tcp_agent = nixl_agent("tcp_agent", nixl_agent_config(backends=[]))
params = tcp_agent.get_plugin_params("UCX")
params["ucx_tls"] = "tcp,cuda_copy"
params["ucx_net_devices"] = "all"
tcp_agent.create_backend("UCX", params)
```

These nonempty values override the corresponding `NIXL_UCX_*` and `UCX_*` environment
defaults only for `tcp_agent`; the process environment and `primary` are unchanged. Empty
values preserve the existing defaults. The application chooses which agent and peer to use.

For `ucx_vram_memtype_hint`:

- `auto` is the recommended default. It hints `ze-device` when the UCX context supports `ze-device` and none of `cuda`, `cuda-managed` or `rocm`, and otherwise leaves detection to UCX.
- `none` never hints and always leaves detection to UCX. It differs from `auto` only on those contexts, where it turns the `ze-device` hint off.
- Explicit accelerator hints are also supported for advanced tuning: `cuda`, `cuda-managed`, `rocm`, `ze-device`.
- Values are case-sensitive, so `CUDA` is rejected.
- An explicit hint fails backend creation when the UCX context does not support the requested memory type.

## Backend capabilities

After a backend is created, `get_backend_capabilities(backend)` returns the names of its
capabilities. They belong to the created backend and can depend on its initialization
parameters:

- `REMOTE`: operations with other agents.
- `LOCAL`: operations within the same agent.
- `NOTIF`: notifications.
- `TRACE_CONTEXT`: carrying a request's trace context to the peer.
- `XFER_CANCEL`: canceling an in-flight transfer with `cancel_xfer_handle()`.
- `TRANSFORM` changes the data representation. Select the backend explicitly with `backends`.
- `NOTIF_CALLBACK`: delivering received notifications to notification monitors.
- `COMPLETION`: [waiting for transfers](#waiting-for-transfers) with a completion monitor.
- `PREP_RAW_DESCS`: zero-copy `make_prepped_xfer()`. The backend builds the request directly
  from the selected indices, and no intermediate descriptor lists are created.

```python
agent.create_backend("POSIX")
if "REMOTE" not in agent.get_backend_capabilities("POSIX"):
    print("POSIX only transfers within this agent")
```

In C++, `nixlAgent::getBackendCapabilities()` returns the same information as a combination of
`nixl_backend_capability_t` flags.

## Examples

See the [Python examples](../examples/python/) directory for complete working examples including:

- [query_mem_example.py](../examples/python/query_mem_example.py) - QueryMem API demonstration
- [nixl_gds_example.py](../examples/python/nixl_gds_example.py) - GDS backend usage
- [nixl_api_example.py](../examples/python/nixl_api_example.py) - General API usage
- [basic_two_peers.py](../examples/python/basic_two_peers.py) - Basic transfer operations
- [partial_md_example.py](../examples/python/partial_md_example.py) - Partial metadata handling
