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

# NIXL fault-injection proxy

## Overview

The fault-injection proxy is a testing tool that stands in for a real NIXL backend
and returns a chosen status on a chosen call. Use it to test how an application
recovers from backend failures, for example by failing the first UCX write and
checking that the next transfer succeeds.

NIXL loads the proxy under the genuine backend's name. The proxy loads the genuine
plugin, forwards calls to it, and applies the rules in a TOML file. Applications keep
using the same backend name, options, and memory types. With no rules, the proxy
forwards every call.

## Dependencies

- The [NIXL source build prerequisites](../../../README.md#prerequisites-for-source-build-linux)
- toml++, Abseil (including CRC32C), and the system thread and dynamic loading libraries
- The genuine backend as a shared library, with its runtime dependencies (UCX in the
  example below)
- Google Test, Google Mock, and Python 3 to run the tests

## Build Instructions

The proxy is off by default. Run these commands from the repository root to build it
with the UCX plugin and an example application. If Meson cannot find UCX, add
`-Ducx_path=/path/to/ucx` to `meson setup`.

```bash
meson setup build --buildtype=debugoptimized --prefix="$PWD/build/install" --libdir=lib \
    -Denable_plugins=UCX -Dbuild_fault_injection=true -Dbuild_tests=false \
    -Dbuild_examples=true -Dwith_trace=false
meson compile -C build nixl_fault_proxy UCX nixl_example
```

Avoid `--buildtype=debug`. Debug builds can find the genuine plugin through a generated
plugin list and bypass the proxy.

To install NIXL and both plugins, run `meson install -C build`. The proxy goes to
`<libdir>/plugins/fault_injection` and the genuine plugin to `<libdir>/plugins`.

To build NIXL without the proxy, omit `-Dbuild_fault_injection=true`. Builds with tests
enabled can still compile the proxy for its own tests, but do not install it.

## Example Usage

Create a plugin directory whose UCX entry is the proxy, and a configuration that fails
the first write. Then run the example application, which writes between two agents.

```bash
NIXL_PLUGIN_DIR=$(mktemp -d "$PWD/build/proxy-plugins.XXXXXX")
export NIXL_PLUGIN_DIR
ln -s "$PWD/build/src/plugins/fault_injection/libnixl_fault_proxy.so" \
    "$NIXL_PLUGIN_DIR/libplugin_UCX.so"
export NIXL_FAULT_CONFIG_FILE="$NIXL_PLUGIN_DIR/fault.toml"
cat > "$NIXL_FAULT_CONFIG_FILE" <<EOF
[fault_injection]
schema_version = 1
experiment_id = "first-write-ucx"
real_plugin_path = "$PWD/build/src/plugins/ucx/libplugin_UCX.so"

[[fault_injection.rules]]
id = "first-write"
method = "postXfer"
operation = "NIXL_WRITE"
inject_on_occurrence = 1
status = "NIXL_ERR_BACKEND"
EOF
NIXL_LOG_LEVEL=INFO ./build/examples/cpp/nixl_example
```

The application exits with `Failed to post Xfer Req`, and the log contains an
`event=nixl_fault_injection` record with `rule_id="first-write"`. To check the setup
without a fault, replace the `[[fault_injection.rules]]` table with `rules = []` and run
the application again. It prints `Test done`, and the log shows `rule_count=0`. If the
host's loopback transport does not support scatter-gather PUT, also set
`NIXL_PLUGIN_UCX_SGL_ENABLE=0`.

To test your own application, start it from the same shell and select `UCX` as usual.
To proxy another backend, name the symlink `libplugin_<backend>.so` and point
`real_plugin_path` at that backend's library. The proxy does not need to be rebuilt.

## Behavior

### Configuration

- `NIXL_FAULT_CONFIG_FILE` is required, even with no rules. If the file is missing or
  invalid, plugin initialization fails with an error log.
- `real_plugin_path` must be the absolute path of the genuine library, never the proxy or
  a symlink to it.
- `NIXL_PLUGIN_DIR` replaces the default plugin directory. Link any other dynamic
  backends that the application needs into it. Statically built-in backends bypass the
  proxy.
- Use one proxied backend per process. More symlinks to the proxy do not create
  independent instances.
- Start a new process after changing the rules, `real_plugin_path`, or
  `NIXL_PLUGIN_UCX_DEEPBIND`. Creating another agent does not reload the configuration
  or reset the counters, and reinitializing the proxy in place is not supported.

### Injection

- Each rule fires once, on the configured occurrence. All engines in the process share
  the same counters.
- The selected call returns the configured status without calling the genuine backend,
  except for `checkXfer` and cleanup errors.
- `checkXfer` always polls the genuine backend first. Only `NIXL_SUCCESS` advances
  the rule counters. The proxy passes through `NIXL_IN_PROG` and backend errors unchanged.
- An injected error on `deregisterMem`, `disconnect`, or `unloadMD` runs the genuine
  cleanup first, so the resource is released while the caller sees a failure. A non-error
  status skips the cleanup, which simulates a backend that reports cleanup it never did.
- An injected `releaseReqH` error keeps the request, so the caller can retry the release.
- Injection never writes output arguments. Methods that must return one accept only error
  statuses. See the [rule schema](fault_config.md#schema).
- With `NIXL_LOG_LEVEL=INFO`, the proxy logs its configuration, rules, and each injection.
  Every record carries `experiment_id` and `config_digest` to identify the run.

## API Reference

These classes are in the `nixl::fault` namespace. `proxy_plugin.cpp` implements the
plugin entry points and shows how the classes fit together.

| Name | Header | Purpose |
| --- | --- | --- |
| `faultConfig` | `fault_config.h` | Parses and validates the TOML file |
| `ruleEvaluator` | `rule_evaluator.h` | Counts matching calls and selects the rule to inject |
| `faultRuntime` | `fault_runtime.h` | Shares one configuration and evaluator across engines, and logs injections |
| `pluginLoader` | `plugin_loader.h` | Loads the genuine plugin by path and creates its engines |
| `engine_ptr_t` | `engine_ptr.h` | Owns a genuine engine and keeps its plugin loaded until the engine is destroyed |
| `forwardingEngine` | `forwarding_engine.h` | Wraps a genuine engine, forwards its virtual methods, and applies the rules |

See [fault configuration](fault_config.md) for the rule schema and evaluator, and
[plugin loading](plugin_loader.md) for ownership and teardown.

## Limitations

- An injected `checkXfer` error reports failure after a successful transfer. The
  destination may already contain the data. To fail before submission, use `postXfer`.
- The proxy copies the genuine engine's initialization error, type, parameters, and
  capabilities at construction. It does not expose telemetry events that the genuine
  engine adds.

## Validation

Run the tests from the repository root in a fresh shell. The UCX tests need working UCX
transports. To skip them, set `-Denable_plugins=POSIX` instead.

```bash
meson setup build-tests --buildtype=debugoptimized -Denable_plugins=UCX \
    -Dbuild_examples=false -Dwith_trace=false
meson test -C build-tests --suite resiliency --print-errorlogs
```

When `nixlBackendEngine` gains a virtual method, add it to `forwardingEngine` and its
tests. The `forwarding_interface` test fails if the method names or overload counts differ.
