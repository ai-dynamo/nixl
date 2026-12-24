# DOCA plugin unit test

`nixl_gpunetio_progress_mode_test` checks `progress_mode=host|device_only` on one node
(parameter validation, connection handshake, host API guards and device-initiated GETs);
it is built with `-Dgpunetio_device_api=enabled`.
```
./nixl_gpunetio_progress_mode_test <NIC> <OOB_INTERFACE> <GID_INDEX> [GPU] [BASE_PORT]
```

Coverage:
- Invalid constructor arguments (unknown `progress_mode`, `device_only` with `native_qp_count=0`
  or `data_qp_count=2`) fail at `createBackend` with `NIXL_ERR_BACKEND` and a null handle.
- Mixed modes are rejected in both directions for a host with `native_qp_count=1` (v2 four-word
  header) and for a raw-QPN host with `native_qp_count=0` against `device_only`.
- `device_only` pairs connect with `native_qp_count=1` and `2`; mismatched native counts are
  rejected; device GET runs on channel 0 with one native QP and channel 1 with two native QPs.
- Host guards cover `createXferReq`/`prepXfer`, `genNotif` and `getNotifs`. `postXfer`,
  `checkXfer` and `releaseReqH` require a request handle that `createXferReq` cannot produce
  in `device_only` mode, so they are unreachable through the public agent API.
- A host pair with `native_qp_count=0` keeps the raw-QPN protocol and completes a byte-checked
  DRAM READ.

The command needs an RDMA NIC name, a control-plane interface with an IPv4 address (an empty
string selects the DOCA device address), and a GID index, for example `mlx5_0 bond0 3`.
`CUDA_MODULE_LOADING=EAGER`, `NIXL_PLUGIN_DIR` and `LD_LIBRARY_PATH` (NIXL plus DOCA) must
point at the build under test.

CI note: `.gitlab/test_nixlbench.sh` currently runs GPUNETIO cases through nixlbench and the
teardown test, which derive the control-plane address from the DOCA device when
`--gpunetio_oob_list` is omitted. Wiring this test into CI needs maintainer confirmation of the
NIC, OOB interface and GID index on CI hosts (or an explicit environment convention) before the
call can be made reliable.

Unit test application for the DOCA GPUNetIO backend plugin. It enables a GPU to GPU communications between initiator and target using the GPUDirect Async Kernel-Initiated (GDAKI) technology through the [DOCA GPUNetIO](https://docs.nvidia.com/doca/sdk/doca+gpunetio/index.html) library.

Initiator and target communicate over the network using the DOCA GPUNetIO plugin, so both processes should run on a system with a GPU. Initiator and target exchange a sequence of metadata and notifications for the setup then initiator posts twice the same transfer request with 32 buffers, with a value for the first transfer and updated value for the second transfer.

It's possible to execute in two modes:
- Stream attached: when creating a transfer request, the application can specify a CUDA stream where the transfer request (executed by a CUDA kernel implemented within the plugin) must be posted. Useful in situations where data is prepared in a GPU CUDA kernel and right after, asynchronously, it can be sent by the GPU without requiring any CPU synchronization.
- Stream pool: at transfer request creation time, no CUDA stream is provided by the app. The DOCA GPUNetIO plugin can still be used as it uses an internal pool of CUDA streams used in a round-robin fashion.

Please note in this unit test, data used for transfers is allocated in GPU memory. In real-world applications this is not mandatory: the DOCA GPUNetIO plugin can send/receive data from the CUDA kernel if it resides in CPU memory.

## System requirements

Please look at the [DOCA GPUNetIO](https://docs.nvidia.com/doca/sdk/doca+gpunetio/index.html) programming guide to properly configure youy system for the correct execution of this application.

## Execute

The following instructions assume DOCA libraries and NIXL libraries are set in LD_LIBRARY_PATH environment variable.

Target should start first. A command line example:

```
LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/path/to/gdrcopy/src:/opt/mellanox/doca NIXL_PLUGIN_DIR=/path/to/nixl/lib/x86_64-linux-gnu/plugins CUDA_MODULE_LOADING=EAGER ./nixl_gpunetio_stream_test target <initiator IP address> <connection port> <stream mode ('attached' or 'pool')>
```

To start the initiator:

```
LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/path/to/gdrcopy/src:/opt/mellanox/doca NIXL_PLUGIN_DIR=/path/to/nixl/lib/x86_64-linux-gnu/plugins CUDA_MODULE_LOADING=EAGER ./nixl_gpunetio_stream_test initiator <target IP address> <connection port> <stream mode ('attached' or 'pool')>
```

As specified in [DOCA GPUNetIO programming guide](https://docs.nvidia.com/doca/sdk/doca+gpunetio/index.html#src-3670647880_id-.DOCAGPUNetIOv3.0.0-RunningwithoutRootPrivileges) this application uses GDAKI technology thus can be executed without sudo/root privileges if the NVIDIA driver has been correctly configured with the right option. If not, the application must be executed with sudo/root privileges.

To test this application is highly recommented to have target and initiator running on two different machines with a network connection between the two.

## Output

To ensure everything works correctly as expected, tagert should print out 32 lines like the following ones for the first transfer:

```
>>>>>>> CUDA target kernel, buffer 0, all bytes received! val=187
>>>>>>> CUDA target kernel, buffer 1, all bytes received! val=187
...
>>>>>>> CUDA target kernel, buffer 30, all bytes received! val=187
>>>>>>> CUDA target kernel, buffer 31, all bytes received! val=187
```

and another set of 32 lines for the second tranfer:

```
>>>>>>> CUDA target kernel, buffer 0, all bytes received! val=188
>>>>>>> CUDA target kernel, buffer 1, all bytes received! val=188
...
>>>>>>> CUDA target kernel, buffer 30, all bytes received! val=188
>>>>>>> CUDA target kernel, buffer 31, all bytes received! val=188
```
