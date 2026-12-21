<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Resiliency backend proxy

The fault-injection proxy connects `pluginLoader` to `forwardingEngine` through the normal
NIXL plugin entrypoints. It preserves the genuine plugin's name, version, backend
options, memory types, engine initialization parameters, and forwarding behavior.
It requires the existing toml++ and dynamic-loader dependencies; UCX is needed
only when UCX is the genuine backend.

## Build and deployment

Build and install explicitly with `-Dbuild_fault_injection=true`. The default
leaves the proxy uninstalled; focused tests may still build it.

```bash
meson setup build --buildtype=debugoptimized -Denable_plugins=UCX -Dbuild_fault_injection=true -Dbuild_examples=false -Dwith_trace=false
meson compile -C build nixl_fault_proxy
```

The installed library lives in `<libdir>/plugins/fault_injection`, separately
from genuine plugins. Select it using a backend-name symlink in a dedicated
directory. For a build-tree UCX experiment:

```bash
mkdir -p /tmp/nixl-proxy-plugins
ln -s "$PWD/build/src/plugins/fault_injection/libnixl_fault_proxy.so" /tmp/nixl-proxy-plugins/libplugin_UCX.so
export NIXL_PLUGIN_DIR=/tmp/nixl-proxy-plugins
export NIXL_FAULT_CONFIG_FILE=/absolute/path/to/inert.toml
```

Use `debugoptimized` for this discovery path: debug builds may prioritize their
generated `pluginlist` over `NIXL_PLUGIN_DIR`. Statically built-in backends also
bypass dynamic discovery. Keep the framework's backend selection as `UCX`.

Core caches loaded plugins. Start a fresh process after changing fault rules,
`real_plugin_path` (including aliases), or `NIXL_PLUGIN_UCX_DEEPBIND`. Creating
another agent does not reload configuration or reset injection counters.
In-process proxy unload/reinitialization is unsupported for harness runs.

Use one proxied backend per process. The loaded proxy has one backend identity
and configuration. Multiple symlinks to that library do not provide independent
proxy instances.

```toml
[fault_injection]
schema_version = 1
experiment_id = "inert-ucx"
real_plugin_path = "/absolute/path/to/genuine/libplugin_UCX.so"
rules = []
```

`real_plugin_path` must point to the genuine library, never the proxy or its
symlink. The configuration file is required even with no injection rules because
the proxy cannot infer the genuine library's location. Missing or invalid
configuration fails plugin initialization with a NIXL error log. The proxy uses
`faultConfig::load` for the shared [TOML schema and validation](fault_config.md).
An empty rule list forwards all calls. To fail the first write submitted through
`postXfer`, replace `rules = []` above with:

```toml
[[fault_injection.rules]]
id = "first-write"
method = "postXfer"
operation = "NIXL_WRITE"
inject_on_occurrence = 1
status = "NIXL_ERR_BACKEND"
```

The selected call returns the configured status without invoking the genuine
backend. An injected `releaseReqH` error preserves the request for retry.
An injected error on `deregisterMem`, `disconnect`, or `unloadMD` runs the genuine
call first, so the resource is released while the caller still sees the
failure. A non-error status on those suppresses the call as usual, which is
how to inject cleanup that was claimed but never performed. The rule is then
spent; later calls forward normally. Engines share one evaluator per
initialized plugin lifetime, so creating another engine does not restart the
counts. Injection leaves output arguments unchanged and fabricates no
metadata, memory views, or request handles. Because it cannot write one, the
parser rejects `NIXL_SUCCESS` and `NIXL_IN_PROG` for the methods that owe the
caller an output argument; see [the status vocabulary](fault_config.md).

Set `NIXL_LOG_LEVEL=INFO` before starting the process to capture configuration,
rule, and injection records. `NIXL_LOG_FILE` can also mirror them to a file.
Each record carries `experiment_id` and `config_digest`; injection records add
`rule_id`, `method`, the actual `operation`, `occurrence`, and `status`. String
values are quoted and escaped. The digest is an Abseil CRC32C checksum of the
original TOML bytes for run correlation, not a cryptographic integrity check.

The proxy reads configuration once per initialized lifetime. Matching calls to
`nixl_plugin_init` and `nixl_plugin_fini` share that state. Genuine engines retain
their plugin until their destruction, including after proxy finalization.
Matching initialization/finalization calls own the callback state explicitly,
avoiding C++ static-destructor ordering during late core shutdown. No plugin ABI
entry point throws across the boundary: initialization, engine creation, and the
option and memory accessors turn exceptions into a logged error and an empty
result. After the last finalization the identity accessors report `unknown` and
the option and memory lists are empty, as core reports for an accessor a plugin
omits. One immutable name/version pair keeps returned pointers stable across
finalization and reinitialization while the proxy library remains loaded.
Reinitialization with a different name or version fails; start a new process to
change backend identity. When `real_plugin_path` names `libplugin_UCX.so`, the
proxy applies core's `NIXL_PLUGIN_UCX_DEEPBIND` policy to it. See
[loader limitations](plugin_loader.md).

The proxy mutex serializes its initialization and finalization callbacks, but
does not protect cleanup triggered later by an engine's destruction. Direct
plugin-ABI callers can encounter this teardown race when restarting the proxy
within one process:

1. An old engine keeps the genuine plugin alive after proxy finalization.
2. The proxy reinitializes and creates new engines using the same genuine library.
3. The old engine and its deleter are destroyed. Releasing the last owner of the
   earlier loader calls the genuine plugin's finalizer outside the proxy mutex.
4. That finalizer can tear down plugin state the new engines still need.

An engine pointer's deleter retains plugin ownership even after the pointer is
reset. Direct plugin-ABI callers must destroy all earlier engines and their
deleters and complete teardown before reinitializing the same genuine library.

Retarget by changing the discovery symlink to `libplugin_<backend>.so` and
`real_plugin_path`; the proxy library needs no rebuild. The symlink name must
match the genuine backend name: engine creation rejects a genuine plugin whose
name differs from the one core looked up.

## Forwarding helper

`forwarding_engine.h` provides `nixl::fault::forwardingEngine`, a header-only
helper for the fault-injection proxy. It forwards every current
`nixlBackendEngine` virtual method, including optional methods and both
memory-view overloads. Both `prepXfer` overloads use the same fault rules.
The raw descriptor overload returns zero descriptors and bytes on an injected error.

See [fault configuration](fault_config.md) for the parsed configuration and
status-rule schema used by the proxy, and [plugin loading](plugin_loader.md)
for loading a genuine backend by path.

## Ownership and use

The proxy plugin creates the genuine engine with the original initialization
parameters, moves it into `forwardingEngine`, and returns the wrapper to NIXL.
vLLM continues requesting UCX normally.

The ownership example below shows an inert wrapper. Passing a shared
`faultRuntime` as the third constructor argument enables rule evaluation; the
wrapper retains it until engine destruction.

The proxy's `create_engine` callback must catch construction failures and return
`nullptr`, as core does not catch exceptions from this callback. Here `plugin`
is the genuine plugin interface and `plugin_owner` retains its library:

```cpp
nixlBackendEngine *
createEngine(const nixlBackendInitParams *params) {
    try {
        const nixl::fault::engineDeleter destroy(plugin->destroy_engine, plugin_owner);
        nixl::fault::engine_ptr_t engine(plugin->create_engine(params), destroy);
        return new nixl::fault::forwardingEngine(params, std::move(engine));
    }
    catch (const std::exception &error) {
        NIXL_ERROR << "Failed to create forwarding engine: " << error.what();
        return nullptr;
    }
}
```

The loader and forwarder share `engine_ptr_t`, defined in `engine_ptr.h` as
`std::unique_ptr<nixlBackendEngine, engineDeleter>`. Moving it into the constructor
transfers exclusive engine ownership with its original deleter. Pass
`loader.createEngine(&params)` directly, without releasing the raw pointer.

`engine_ptr_t` owns the engine. Supply the genuine plugin's `destroy_engine` callback
through `engineDeleter`, along with `plugin_owner`, a shared owner that finalizes
and unloads the plugin. The deleter retains that owner until engine cleanup has
finished. Directly allocated engines, including mocks, use the explicit
`engineDeleter::forOwnedEngine()` factory, which calls `delete` and retains no
plugin owner. Use the callback-and-owner constructor for plugin-created engines.
Cleanup runs once, including when wrapper construction fails.

Null initialization parameters, a null engine, missing plugin ownership or destroy
callback, and conflicting backend types or parameter values throw
`std::invalid_argument`. A null parameter map is valid. Engine-discovered keys are
adopted; caller-only keys added during engine initialization are preserved.

Calls preserve arguments, return values, and output references. Metadata, request
handles, and memory views stay genuine-backend objects. Release them through the
corresponding methods before destroying the engine.

## Limitations

Nonvirtual getters expose a construction-time snapshot of the genuine engine's
initialization error, type, and parameters, including discovered parameters.

Telemetry-enabled initialization is accepted. The nonvirtual telemetry getter
reads the wrapper's own empty queue. No backend currently calls
`addTelemetryEvent`, and core does not call `getTelemetryEvents`. If that changes,
drain the genuine engine's public `getTelemetryEvents()` into the wrapper queue.

Overhead measurement remains separate work.
Functional tests do not prove the design's
statistical non-perturbation requirement.

That measurement has to separate an armed run from a spent one: while two rules can
count the same calls, every such call takes a mutex, and an unlocked check skips it
once those rules are spent. Rules that cannot count the same call, including a lone
rule, never reach the lock.

## Validation

With NIXL dependencies and Google Test/Mock installed:

```bash
meson setup build --buildtype=debugoptimized -Denable_plugins=POSIX -Dbuild_examples=false -Dwith_trace=false
meson compile -C build forwarding_engine_test
meson test -C build --no-rebuild forwarding_engine --print-errorlogs
```

For focused component and proxy coverage:

```bash
meson test -C build fault_config plugin_loader forwarding_interface forwarding_engine proxy_plugin proxy_discovery --print-errorlogs
```

With a dynamic UCX backend and a non-debug build,
`meson test -C build proxy_ucx proxy_ucx_injection --print-errorlogs` exercises a
two-agent, same-host DRAM transfer through normal NIXL discovery, both inert and
with an injected first-write failure followed by a successful transfer. Each mode
runs in a fresh process because core caches loaded plugins. These tests disable
scatter-gather offload because some loopback transports lack SGL PUT. UCX must be able to open
its transport sockets; restricted sandboxes may prevent this test from running.
This smoke test does not establish multi-node behavior or inert-proxy overhead.

Forwarding-helper tests need no GPUs, network peers, or inference framework. They cover every
current virtual method, argument identity, representative statuses, outputs,
opaque handles, initialization, and cleanup. Extend the wrapper and tests when
the interface grows. The `forwarding_interface` test compares virtual method names
and overload counts in the two classes. C++ checks signatures and requires a transfer
operation only for methods that accept one. Unit tests exercise the injection paths.
