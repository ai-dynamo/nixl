<!--
SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# NIXL Backend Plugin Interface Overview

NIXL (NVIDIA Inference Xfer Library) is designed to provide high bandwidth, low-latency communication for distributed inference workloads, such as efficient data transfers in scenarios like LLM serving. The library abstracts communication mechanisms and memory access across heterogeneous devices including CPUs, GPUs, and various storage types. This abstraction is presented to the user of NIXL library as its North Bound API (NB API), where they can express transfer requests to NIXL agent through its simple buffer list primitive, and after creation of a request, start the transfer in a non-blocking and asynchronous manner. NIXL delegates the transfer to the optimal backend plugin, resulting in seamless data movement at Speed of Light (SOL) across heterogeneous memory and storage systems.

This is achieved through the South Bound API (SB API) that serves as the standardized interface between NIXL's Transfer Agent and various backend plugins. NIXL agent handles bookkeeping for the local registered memories with backend plugins, as well as managing the required metadata for one-sided transfers, i.e., Read and Write operations, for local or remote transfers. The following diagram further illustrates these components:

![Figure of NIXL high level architecture](figures/nixl_high_level.png)

Each backend can have unique characteristics and features – for example, UCX is a high-performance communication library, which performs data movement between system and/or GPU memories, while GPUDirect Storage (GDS) can move data between storage disks and GPU memory. To manage a multitude of these transports and ensure the dynamicity of NIXL, the libraries need to be loaded on-demand based on the transport requirement of inference apps. This additional set of APIs for the on-demand requirement, along with the SB APIs, is required to be implemented by a library to be pluggable to NIXL, and hence be called a NIXL Plugin.

Note that plugin implementation is in C++ to achieve SOL, and the header files for the backend plugin can be found in [the backend directory.](https://github.com/ai-dynamo/nixl/tree/main/src/api/cpp/backend)

# The Plugin Architecture and Implementation Overview

NIXL implements a modular plugin architecture where each backend is encapsulated within a library that exposes its features through the SB API, such as [UCX](https://github.com/ai-dynamo/nixl/tree/main/src/plugins/ucx), [GPUDirect Storage (GDS)](https://github.com/ai-dynamo/nixl/tree/main/src/plugins/cuda_gds), or any other custom implementation. The Plugin Manager component within NIXL handles discovery, loading, and instantiation of backend plugins, whether they are dynamically loaded or statically built into the NIXL library. Each plugin needs to implement the SB API, as well as a few methods for the plugin manager, which are discussed in the following sections.

![NIXL SB API](figures/nixl_sb_api.png)

## The South Bound API

For a backend to be compatible with NIXL, it must implement several key SB API methods including:

### Constructor and Destructor:

* Constructor: A key/value set of parameters alongside Agent name is passed to the backend.
* Destructor: Release the remaining resources.

The key/value parameters are a map of strings to byte arrays that are passed from the Agent. These can be whatever the backend needs as its initialization parameters. See the `get_backend_options` plugin API for more detail on how to specify these. The functions in `src/utils/common/backend.h` can be used to access the parameters and convert them to some commonly used types.

### Capability Indicators:

A backend passes its capabilities from `nixl_backend_capability_t`, combined with `|`, to the `nixlBackendEngine` constructor; none are set by default. Their meaning is described in `src/api/cpp/nixl_types.h`. Applications read them through `nixlAgent::getBackendCapabilities()`, which returns the backend's getCapabilities(), so they should describe the backend's current configuration.

In addition, `getSupportedMems()` indicates the memory types supported by the backend.
Set `TRANSFORM` in the engine's capability mask if its transfers change the data representation.
NIXL only selects these engines when the caller provides an explicit backend hint.

In-tree plugins that pass the request's [trace context](tracing.md#backend-phases) to the peer set `TRACE_CONTEXT`.

Based on the `LOCAL`, `REMOTE` and `NOTIF` capabilities, the required methods to be implemented change. Note that a network backend must have the `REMOTE` and `NOTIF` capabilities, and preferably `LOCAL` as well, so another backend doesn't need to be involved for local transfers. For a storage backend, it should have `LOCAL`, and `NOTIF` is optional.

### Connection Management:

* connect(): Initiates connection to a remote agent.
* disconnect(): Terminates connection with a remote agent
* getConnInfo(): Provides connection information in form of a serialized byte array for remote agents
* loadRemoteConnInfo(): Loads connection information (byte array) received from a remote agent

Some backends require a self connection for loopback, so connect and disconnect is always required, as a backend either supports local or remote communication, or both. However, getConnInfo and loadRemoteConnInfo are required only if the backend has the `REMOTE` capability.

Note that loadRemoteConnInfo does not initiate the connection, if the user wants to pre-establish the connection before the first transfer, there will be a call to the connect method. Another option when connect is called is when the backend has the `LOCAL` capability and a connection to the agent itself is called right after instantiation. During the time of the first transfer to an agent, if the connection was not pre-established, the backend should make the connection, either in prepXfer() or postXfer().

### Memory Management:

* registerMem(): Registers memory regions with the backend. Only a single contiguous memory descriptor, alongside the type of memory space is passed.
* deregisterMem(): Deregisters memory regions

Each backend inherits from nixlBackendMD base class to store any metadata required per registration. A pointer to an object of this class will be the output of registerMem, and the only input to deregisterMem.

For backends that support `FILE_SEG`, NIXL ships a shared **path-mode**
helper (`nixl::parsePathMeta()` + `nixlFilePathMD`) that lets callers
register files by path in `nixlBlobDesc::metaInfo` instead of by
pre-opened fd; see [`src/utils/file/README.md`](../src/utils/file/README.md#path-mode-file-registration).

### Metadata Management:

* getPublicData(): Provide a serialized byte array for remote identifier for a registered memory
* loadRemoteMD(): Loads a remote byte array received from a remote agent
* loadLocalMD(): Loads local memory metadata, directly from local metadata object
* unloadMD(): Releases resources for remote identifier metadata object

Similar to registration, each backend can make a class that inherits from nixlBackendMD to store remote identifiers in a deserialized form from the byte array, achieved by loadRemoteMD. For case of local transfers, the serialization/deserialization part is skipped, so loadLocalMD generates a pointer to an object for the remote identifier, or can output the input pointer for the registered memory.

getPublicData and loadRemoteMD are required if the backend has the `REMOTE` capability, and loadLocalMD is required if it has the `LOCAL` capability, and unloadMD is required in all cases to release the deserialized remote identifier object.

### Transfer Operations:

* prepXfer(): Given a descriptor list on each side, read or write operation, and remote agent name (can be loopback to itself if supported), any preparation for a transfer can be performed here, generating a pointer nixlBackendReqH that is a base class to be inherited by the backend for storing state of transfer request.
  With `PREP_RAW_DESCS`, `makeXferReq()` is zero-copy: the agent does not build the intermediate
  descriptor lists. Instead, the backend receives a `nixlXferDescs` view of the prepared lists and
  the selected indices. `nixlXferDescs::forEach()` gives it each merged descriptor pair once, and
  the backend writes it straight into its own request representation, such as a scatter-gather list.
  These requests have no descriptor lists, so `postXfer()` and `estimateXferCost()` receive empty
  lists and use the handle. `createXferReq()` still builds the lists.
* estimateXferCost: Given the same info as prepXfer, as well as the transfer request output from prepXfer, the backend can estimate the time of transfer, with noise margin and method of estimation. This is optional.
* postXfer(): Posts a transfer request, meaning the backend should start the transfer. This call is asynchronous, meaning it should not wait to finish the transfer. If the transfer is really small, it’s fine to return DONE right after this call.
  If the agent supplies a callback in `nixl_opt_b_args_t`, backends that advertise `COMPLETION`
  call `callback->completed(status)` when the request completes. The backend may call it from any
  thread, also inside `postXfer()`, and must not call it after the request is released.
* checkXfer(): Checks the status of a transfer request.
* releaseReqH(): Releases a transfer request handle, which should be an extension of the nixlBackendReqH. Core refuses release while `checkXfer()` reports `NIXL_IN_PROG`; release does not cancel transfers. A non-success return keeps the handle owned by the caller. Error-state cleanup remains the backend's responsibility; an error status alone does not prove that its operations have stopped.
* cancelXfer(): Optional. A backend that can cancel reports the `XFER_CANCEL` capability and overrides cancelXfer(). cancelXfer() only initiates the cancellation. It does not block, poll or free the handle. It returns nothing. The backend logs its own errors. The handle stays in use until checkXfer() returns a terminal status. Cancellation does not change the meaning of the checkXfer() return codes. It only makes NIXL_ERR_CANCELED more likely: the transfer can still finish with NIXL_SUCCESS or another error. The default logs at debug level and does nothing. The agent calls cancelXfer() only if the backend reports `XFER_CANCEL`, and may call it repeatedly for the same handle.

Within each transfer request, a descriptor list is passed, if there is room for parallelization across different contiguous memory locations, such as across different GPUs (one transfer can expand multiple GPUs). Optionally the user might ask for a notification, which should be sent after all the descriptors within a transfer request are sent. If a backend does not have the `NOTIF` capability, no such notification will be asked.

Note that any transfer request will be prepped only once, but can be posted multiple times, as long as it gets to DONE state before getting reposted. There is no ordering guarantee across transfer requests, and no locking mechanism for any specific memory region; the user is in charge of not corrupting the memory by having two simultaneous transfers to the same location.

Release does not cancel or wait for an active transfer. Core returns `NIXL_ERR_REPOST_ACTIVE` while it remains in progress, preserving the handle. The application must keep buffers and registrations alive, poll to completion, then retry release. To stop a transfer, cancel it with cancelXferReq(), poll to a terminal status, then release.

#### Transfer completion callbacks

Backends that advertise `COMPLETION` must wake the application without requiring it to poll. If
`nixl_opt_b_args_t::callback` is set, the backend must call `completed(status)` exactly once for
each accepted post, including when the transfer completes immediately or fails. The backend must
finish sending any notification before making the call. The backend must synchronize the callback
with `checkXfer()` so that the waiting thread sees the final status when it wakes. The backend
must prevent reuse of the request until the callback returns.

### Notification Handling:

* getNotifs(): Gets notifications received from remote agents (or local in case of loopback). The output is a map from remote agent name to a list (vector) of notifications, in the form of byte array.
* genNotif(): Generates a notification to a remote agent, used for control or dummy notifications.

Backends that advertise `NOTIF_CALLBACK` call `deliverNotif(remote_agent, message)` when
they receive a notification. If it returns false, the backend queues the original notification
for `getNotifs()`. The base engine uses the agent's `notifSink` from the initialization
parameters. The sink stays valid for the backend's lifetime and sees callbacks registered after
backend creation. The `notifSink` initialization parameter is part of backend plugin API version 5.

Note that getNotifs does not know which agent it should look for to receive the notification. So there should be a method to extract the agent name from the notification received, corresponding to a transfer. genNotif generates a notification which is not bound to any transfers, and does not provide any ordering guarantees. If a backend does not have the `NOTIF` capability, these two methods are not needed.

## Descriptor List Abstraction

A key underlying abstraction for NIXL library is a descriptor list, that is made of a memory space (host/GPU/block/File/Obj-Store) and a list of descriptors. There are 2 types of descriptors used for the SB API.

* For transfers: (addr, len, devID, metadata), where metadata is a pointer to an nixlBackendMD object relevant to the registered memory that this descriptor falls within.
* For registration, (addr, len, devID, str) where str is an optional byte-array for extra information. The table below shows the meaning of devID for different memory spaces, as well as optional meaning for File and Object-Store.

| mem type | addr   | len  | devID         | str (byte-array)           |
| -------- | ------ | ---- | ------------- | -------------------------- |
| DRAM     |        |      | 0 (or region) |        -                   |
| VRAM     |        |      | GPU ID        |        -                   |
| BLK      |        |      | Vol ID        |        -                   |
| FILE     | offset | Or 0 | fd            | Path + (access mode)       |
| OBJ      | offset | Or 0 | key           | Extended key (+ bucket ID) |

## Plugin Manager API

From a user perspective talking to the NIXL agent, the type of backend transport is selected, e.g., “UCX” or “GDS”, and NIXL will take care to search for the appropriate plugin, load it into memory, and then create an instance of that backend engine which supports the SB APIs. Within NIXL, there is a main component called the ‘Plugin Manager’ that handles the active discovery, loading, unloading, instance creation of various plugins. When the NIXL library is loaded, the Plugin Manager will read pre-known or configurable directories where NIXL plugins can be present. It then proceeds to verify that the plugin conforms to the set of NIXL APIs by finding dynamically loaded symbols in that library. If these requirements are satisfied, then the Plugin Manager keeps the plugin in memory for the duration of the application. In addition to the southbound API, a plugin needs to implement these methods for the plugin manager:

* get_plugin_name: Returns the name of the backend plugin
* get_plugin_version: Returns the current version of the plugin
* create_engine: Returns an instance of the backend engine
* destroy_engine: Destroys the engine instance
* get_backend_mems: Returns the supported memory types by this backend
* get_backend_options: Returns configuration options and parameters that the plugin can use during initialization. The user can use this information to know such parameters during runtime, and across different versions of the plugin.

The plugin manager maintains API versioning of these above APIs. The check is strict equality against `NIXL_PLUGIN_API_VERSION`: a plugin reporting any other version is refused at load rather than being run against an incompatible core. There is no backward- or forward-compatibility range, so a bump requires rebuilding out-of-tree plugins. Furthermore, there can be both static and dynamic plugins, meaning being auto-loaded and/or built-in into the NIXL library directly or being loaded from disk on-demand respectively. Static plugins can provide slightly better performance at the expense of a larger application size. The API for both options are the same.

## Plugin Documentation

Each new backend plugin must include a `README.md` with these sections:

* **Overview**: Basic functionality description
* **Dependencies**: List all external requirements
* **Build Instructions**: How to build with/without the plugin
* **API Reference**: Key classes and functions
* **Example Usage**: Simple, working example

## Comparing two plugins as an example

NIXL UCX plugin provides networking across different nodes, while GDS plugin provides storage access. UCX plugin declares the `LOCAL`, `REMOTE` and `NOTIF` capabilities, while GDS only declares `LOCAL`. The reason being UCX is a network plugin that should support inter-agent communication and notifications, and it also supports intra-agent transfers, for instance from GPU to CPU.

However, for NIXL storage backends, there is no need to run a NIXL agent on a remote storage node. Instead, a distributed storage client on the local agent talks to the remote distributed storage, and therefore from NIXL agent point of view for all storage, whether local or remote, it has to talk to this local storage client. In other words, all the transfers are loopback to the agent itself. For the current use case, there is no need for notifications within the same agent.

Moreover, the GDS plugin does not require a local connection to itself, so it returns SUCCESS for connect and disconnect, and for loadLocal simply returns back the input pointer as its output. The only 6 remaining methods that it has to implement are:

* registerMem
* deregisterMem
* prepXfer
* postXfer
* checkXfer
* releaseReqH.

# NIXL Agent usage of Plugin manager and SB APIs

In this section we will overview interactions with the NIXL agent from the user point of view, and how they map to the plugin manager and the SB APIs provided by each plugin.

### Create agent:

During this step, some of the configurations are shared among the backend plugins, for instance if use of progress thread is allowed or at what frequency it should be invoked. Also the plugin manager can be called during this step to find the available plugins, so they can be instantiated upon user’s request.

### Create transfer backends:

When user asks for a specific backend for its name, alongside a list of parameters in the form of key-value pairs, NIXL agent will instantiate an instance of that backend plugin through the plugin manager and calls its **initializer** (constructor) method in SB API with the initialization parameters. This includes both the parameters set by the agent during its creation, as well as the parameters passed by the user to this method. Note that there could be errors in such instantiation, and the failure is reported to the user.

In this step, if the plugin supports talking to remote agents, the required connection data for other agents to talk to it is acquired through **getConnInfo** in SB API. And/or if it supports within node transfers, a **connection** call to itself is called, as some backends might require that.

#### UCX backend initialization options

The UCX plugin exposes its initialization options through `getPluginParams("UCX", ...)` in C++
or `get_plugin_params("UCX")` in Python. The returned map contains the defaults, which can be
overridden before passing it to `createBackend` in C++ or `create_backend` in Python.

| Option key | Default | Description |
| ---------- | ------- | ----------- |
| `ucx_error_handling_mode` | `peer` | UCX endpoint error handling policy. `peer` requests peer failure reporting; `failover` (UCX 1.24 or newer) retries on another channel; `none` disables reporting. `failover` is used only when set explicitly, by this option or by `NIXL_PLUGIN_UCX_ERROR_HANDLING_MODE`. It does not support SGL offload, so setting it disables SGL offload. |
| `ucx_vram_memtype_hint` | `auto` | Controls how NIXL hints the UCX memory type during VRAM registration. Supported values are exactly: `auto`, `none`, `cuda`, `cuda-managed`, `rocm`, `ze-device`. |
| `ucx_num_device_channels` | `4` | Number of UCX device API (GDA) channels, passed to UCX as `RC_GDA_NUM_CHANNELS` with UCX 1.21 or newer. Must be at least 1. |
| `device_api` | not set | `none` disables the device API for this backend: NIXL does not request `UCP_FEATURE_DEVICE`, so endpoints get no device lanes, and preparing a memory view fails with `NIXL_ERR_NOT_SUPPORTED`. It cannot be combined with `device_proxy=true`. No other value is supported yet. Not returned by `getPluginParams`. |
| `ucx_tls` | empty | Transport selection for this backend's UCX context, for example `tcp,cuda_copy`. Nonempty values override `NIXL_UCX_TLS`, `UCX_TLS`, and `engine_config`. |
| `ucx_net_devices` | empty | Network device selection for this backend's UCX context, for example `all` or `eth0,eth1`. Nonempty values override `NIXL_UCX_NET_DEVICES`, `UCX_NET_DEVICES`, `device_list`, and `engine_config`. |

The options are independent; you do not need to set one to use another.

Per-context transport and device selection lets agents in one process use different network
fabrics or NIC sets for separate transfer groups.

`ucx_tls` and `ucx_net_devices` accept UCX syntax verbatim, including comma-separated lists.
Empty or omitted values leave the existing configuration behavior unchanged. The overrides
apply only when creating this backend's context; they do not modify process environment
variables or other agents. On NVIDIA GPU hosts, an explicit `ucx_tls` must enable CUDA memory
support, such as `tcp,cuda_copy`, just like an environment setting. UCX configuration or context
initialization errors fail backend creation.

The existing `engine_config` remains a comma-separated sequence of `key=value` defaults, with
environment variables taking precedence. Use the dedicated options above for transport/device
lists containing commas and for explicit per-context overrides. Choosing peers or retrying a
transfer with another agent remains the caller's responsibility.

The config option `NIXL_PLUGIN_UCX_ERROR_HANDLING_MODE` accepts the same values as
`ucx_error_handling_mode` and takes precedence over it, including a value set explicitly in the
backend parameters and the default returned by `getPluginParams`, which is read when the UCX
plugin is loaded. An invalid value is logged and ignored.

Agents that connect to each other must use the same `ucx_error_handling_mode`. UCX rejects
endpoints whose error handling modes differ, so set `failover` on all of them.

`ucx_error_handling_mode` affects UCP transport lane selection, not only error reporting.
NIXL creates endpoints with `err_mode` set from this option, and UCP only selects lanes whose
transport advertises peer failure support. A transport that does not advertise it is therefore
excluded from `peer` endpoints even when it is otherwise available and faster.

Setting `none` makes such lanes eligible, but removes the failure guarantees NIXL depends on.
Under `none`, UCX does not invoke the endpoint error handler and does not guarantee error
notification or clean completion of pending operations after a peer failure. NIXL installs an
error handler on every endpoint and uses it to move the endpoint to its failed state, which is
what produces `NIXL_ERR_REMOTE_DISCONNECT`. Without that callback the endpoint stays in its
connected state and pending transfers may remain incomplete and unreported, so a remote failure
can go undetected instead of surfacing as an error.

`none` therefore trades remote failure visibility for transport availability. Prefer fixing lane
eligibility in the transport over changing this option in deployments that need remote failure
reporting.

`ucx_vram_memtype_hint` controls the memory type NIXL passes to `ucp_mem_map` when registering
VRAM. `auto` is the recommended default: it hints `ze-device` when the UCX context supports
`ze-device` and none of `cuda`, `cuda-managed` or `rocm`, and otherwise leaves detection to UCX.
`none` never hints, so the two differ only on those contexts, where `none` turns the `ze-device`
hint off. The explicit values
(`cuda`, `cuda-managed`, `rocm`, `ze-device`) force the corresponding memory type.

Value matching is case-sensitive, so `CUDA` is rejected and backend creation fails with an
invalid-argument error. The same happens when an explicit hint is not supported by the UCX context
the backend was created with.

### Make connections (optional):

When a connection is requested to an remote agent, which is possible if the remote agent’s metadata is already loaded, the local Agent would look for common backend plugins between itself and the remote agent, and for each of them initiate a connect by using the **connect** API in SB API of such backends.

### Register (Deregister) memory with NIXL:

The agent will receive a list of allocated memories and desired backend from the user, and then will give only one element at a time to the specified backend. Note that backends usually require to register the memories they will access during transfers, and based on that registration keep some metadata for that memory region. For instance, in case of UCX, per each contiguous region of memory, it will produce some local metadata for that region. Agent will give only a single contiguous region of memory to the **register** call in SB API, and in return gets a key (a pointer) to the metadata that backend created for this memory region. Later on, during transfer, the agent will give the same key back to the backend, so backends do not need to do any bookkeeping of such metadata.

If a backend supports within-agent transfers, it might require a different metadata per each registered memory if that memory is the target of an operation, versus the memory that operation is initiated from. Therefore, at this stage the **loadLocalMD** method in SB API is called per each registered memory to acquire such metadata, and the backend returns the key (pointer) to the new metadata object. Similarly, the agent will do the bookkeeping and give the proper metadata during transfer time. Note that the metadata objects can be the same, and therefore both keys point to the same metadata.

For **deregister** call in SB API, the backend will give the key to the metadata object, alongside the original descriptor that the memory was registered with, so the backend can free those metadata.

### Get local agent metadata:

As mentioned earlier, through this API, the serialized form of required information per agent can be obtained. This information includes the connection info per each backend that supports remote Agents, which was acquired during creation of the backend. On top of that, per each registered memory with each backend, they can provide some remote identifiers, so their counterpart backend in another agent can access their memories. For instance, if GPU0 in Agent A wants to send some data to GPU2 in Agent B through the UCX backend, Agent A needs the required local metadata related to the data in local GPU0, as well as the remote identifier for the destination in Agent B’s GPU2, to be able to conduct the transfer. To get the remote identifier information, the agent will call **getPublicData** in SB API for each registered memory of each backend and get the serialized output for each. Finally the agent will do a serialization of all the connection and registered memory remote identifiers across the backends, alongside some extra metadata such as its own name, to produce the complete metadata object in a serialized format. Note that **getConnInfo** can be used here as well, just since we don’t expect backends to change their connection info after creation, we did it at the time of backend creation in our implementation.

### Load remote agent metadata:

When metadata of a remote agent is received in a serialized format, agent will parse the information and deserialize it. Per each connection info of each backend, if such backend is available locally, it will call **loadRemoteConnInfo** in SB API of that backend with the connection info of its counterpart in the remote agent, so later the local backend can communicate with the remote backend. Furthermore, per each piece of registered memory of a remote backend that has a counterpart available locally, its registered memory information alongside the serialized remote identifier information is given to the local backend engine through **loadRemoteMD** in SB API, which will generate a metadata object and return its key (pointer), similar to a target metadata object explained in register memory for local transfers. Similarly during the time of transfer, the agent will provide the proper metadata object key.

Note that after this step, if there was at least one backend in common between the two agents, there can be transfers between the two agents.

### Invalidate remote agent metadata

Agent will determine which backends were common during the time of loading remote metadata of that specific agent, and call **disconnect** in SB API to that agent for such backends. Also, for each of the remote identifiers stored for that remote agent for the corresponding common backends, it will call the **unloadMD** in SB API to release the resources. If transfer requests created against that metadata are still alive, **unloadMD** is deferred until the last of them is released, so it can run after **disconnect** and after the same remote agent's metadata has been loaded again. Until then the agent keeps calling **checkXfer** and **releaseReqH** on those requests, so a backend must keep whatever they use valid across **disconnect**.

Note that after this step, the local agent cannot initiate transfers to the remote agent anymore, until its metadata is reloaded again. Through these two methods the dynamicity requirement of NIXL agents are achieved.

Regarding marginal updates, they only require some extra bookkeeping within the agent, and central KV service mode is just the interface between the agent and central metadata server, and does not change how the SB APIs are used.

### Create transfer request:

This API does the preparations on the agent side and does not call the backend SB API. However, it decides which backend to choose (unless optionally specified by the user). If a backend is not specified, the agent will look at the memory types of the request on both sides, the available backend engines on both sides, as well as the memory ranges registered with each backend for that specific memory type. Usually considering all these factors only a single backend can deliver the transfer request, otherwise we select the first match, or use a preference list.

In addition to finding the best backend, this API does several checks, such as the request being proper in size, or the memory regions being available in the optional passed backend. Then it will populate each descriptor within the list on each side with the relevant metadata object key received from the backend, which can be different whether the element is on the initiator side of the transfer, or the target side, even for the within-agent transfers. After all the checks and preparations are done, a handle is returned to the user, which has all the required information for the backend engine to perform the transfer. Note that at this stage a transfer is not initiated.

For both direct and prepared request creation, NIXL excludes transforming backends from automatic
selection. An explicit backend hint can select a transforming backend. Preparing descriptor lists
without a backend hint can still retain their metadata for a later explicitly hinted request.

### Post transfer request:

A post transfer is called on a prepared transfer handle. Already the transfer backend is determined, and all the required metadata keys (pointers) are attached to the request. So a single call to **postXferReq** in SB API for the corresponding backend is the main goal of this function. This call will result in a backend engine specific transfer handle, which later the agent can use to ask for the transfer status. Note that this method can be called on the same agent transfer handle after the transfer is done, and it is up to the backend to create a new transfer handle each time a new transfer is started, or reuse the old one. Also if there is a transfer in progress, and a post is submitted for that, it will cause an error and potentially abort the transfer.

Note that inside a transfer, a backend might provide methods for network resiliency or optimizations, such as load balancing different transfers, within the same descriptor list of a single transfer, or across different transfers. This is handled and implemented by the backend plugin.

### Get transfer status:

The agent will call the backend specific transfer handle that is stored within the agent transfer handle, and check the status of the transfer. This is achieved through a call to **checkXfer** in the SB API. Internal to the backend, they can call their internal progress method, if that’s necessary to get the latest status of the transfers.

### Waiting for transfer completion

Set `nixl_opt_args_t::monitor` to a [`nixlCompletionMonitor`](../src/api/cpp/nixl_monitor.h)
that was created for the posting agent. `postXferReq()` attaches the request even on immediate success.
`waitAny()` and `waitAll()` detach the requests they return. Check each returned request's
`status`. On timeout only completed requests with a final status will be returned.

### Invalidate transfer request:

The agent refreshes the status of an in-progress transfer. If it remains `NIXL_IN_PROG`, **releaseXferReq** returns `NIXL_ERR_REPOST_ACTIVE` without calling **releaseReqH** or invalidating the handle. The application retains ownership and must keep buffers and registrations alive, poll the transfer to completion, then retry release. Release does not cancel the transfer. Otherwise, the agent calls **releaseReqH** for the backend handle, if present, and releases its own transfer-handle resources only after backend release succeeds. A backend refusal also preserves ownership for retry.

### Get notifications:

The agent will iterate over all the backends that support notification, and call their **getNotifs** from the SB API, which will return a list of notifications received from each remote node between the previous call to this method and this time. Then the agent will merge the results from all such backends, and append them to the map that the user has provided. Similar to get transfer status, Internal to the backend, they can call their internal progress method, if that’s necessary to get the latest notifications received from the transfers initiated by the other agents towards them.

### Generate notification:

If a backend is provided by the user, the agent will call **genNotif** from the SB API of that backend engine. Otherwise, it will look for a backend that is available locally and remotely and also supports notifications. If more than one candidate is found, it will choose the first one, or use a preference list.

### Destructor:

When an agent is getting destroyed at the end of the application, it will deregister all the remaining memories that were not deregistered by the application (bad practice, but agent takes care of it). Then for each of the backends it will call their **destructor** from the SB API, and finally do the rest of internal clean up.
