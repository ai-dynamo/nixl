<!--
SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# NIXL POSIX Plugin

This backend provides POSIX-compliant I/O operations using either Linux AIO (libaio) by default
Optionally POSIX plugin can also use liburing.

**POSIX AIO (`use_posix_aio`) is deprecated.** Use Linux AIO (`use_aio`) or io_uring
(`use_uring`) for new deployments.

## File registration

`FILE_SEG` descriptors accept either fd-in-`devId` (fd-mode) or a
`"<modes>:<path>"` string in `metaInfo` (path-mode, backend owns the
open/close); see [`src/utils/file/README.md`](../../utils/file/README.md#path-mode-file-registration).

## GPU memory (`VRAM_SEG`) with io_uring and dma-buf

Without this the backend takes `FILE_SEG` and `DRAM_SEG` only. What makes `VRAM_SEG`
possible is the dma-buf I/O support that Linux 7.4 added to io_uring, the block layer and
the NVMe driver: a dma-buf can be registered with io_uring as a fixed buffer for a file.
The backend checks for it when it is created, through the `IORING_FEAT_REGBUF_TYPES`
feature flag of io_uring, and not by kernel version, so a kernel with the series
backported works as well.

With `params["uring_dmabuf"] = "true"` the backend also takes `VRAM_SEG`: memory that
the application has exported as a dma-buf is registered with io_uring, and the storage
device then does DMA straight to and from it, with no copy through host memory. The
parameter selects the io_uring queue, so `use_uring` does not have to be set as well.

The backend does not export the memory, so it does not depend on a GPU vendor's runtime
and is the same build on every machine. The application exports the memory with what its
runtime has for it, `hsa_amd_portable_export_dmabuf` for memory from ROCm for example, and
registers `VRAM_SEG` with the address and length of the memory as usual, and with the
dma-buf in `metaInfo`:

```text
metaInfo := dmabuf:<fd>[:<offset>]
fd       := the file descriptor of the dma-buf, in decimal
offset   := where the registered address is in the dma-buf, in bytes and in decimal
            (default: 0)
```

For example `dmabuf:42` for memory that starts the dma-buf, and `dmabuf:42:1048576` for
memory 1 MiB into it. The backend keeps a duplicate of the descriptor until the memory is
deregistered, so the application may close its own once `registerMem` has returned.
Registration fails with `NIXL_ERR_INVALID_PARAM` if `metaInfo` does not have this form, the
descriptor is not a dma-buf, or the memory does not fit the dma-buf at that offset.

Any dma-buf is taken, not only GPU memory: system memory from `udmabuf` goes the same way,
which is what the tests use.

Requirements:

- Linux 7.4 or later, or a kernel with the dma-buf I/O series. Creating the backend with
  `uring_dmabuf` fails on a kernel without it; without the parameter the backend works as
  before on any kernel.
- Files opened with `O_DIRECT`: the `direct` flag in path-mode, or an fd opened with it in
  fd-mode. Offsets and lengths have to be aligned as `O_DIRECT` asks for.
- A file whose storage supports I/O to a dma-buf. In Linux 7.4 that is an NVMe block device
  that is neither a multipath nor a stacked device. For anything else, creating the
  transfer request fails: with `NIXL_ERR_NOT_SUPPORTED` when the kernel refuses the file
  with `EOPNOTSUPP`, and with `NIXL_ERR_BACKEND` for any other error from the kernel.

The kernel maps a dma-buf for one file at a time, so the backend maps each pair of a
registered memory region and a registered file when a transfer request first uses it, in
`createXferReq`, and keeps the mapping until one of the two is deregistered. The mapping
covers the whole dma-buf, which can be larger than the region, a whole GPU allocation for
example; Linux 7.4 limits it to 4 GiB. At most 1024 pairs are mapped at a
time, and pairs that no transfer request uses are unmapped to make room.

Whether the I/O is peer-to-peer is up to the GPU driver. If the storage device cannot reach
the GPU memory, because of how the two are connected for example, the driver can move the
memory to system memory when it is mapped, and I/O still works.

## Dependencies
To enable Linux AIO support, you need to install the libaio package:

```bash
# Ubuntu/Debian
sudo apt-get install libaio-dev

# RHEL/CentOS/Fedora
sudo dnf install libaio-devel
```

### liburing

liburing support is enabled automatically via the Meson wrap under `subprojects/liburing.wrap` (pinned to WrapDB `liburing_2.14-1`). `meson setup` builds it from source when a system `liburing` is not found via pkg-config, so no manual install is required.

To use liburing with POSIX plugin use params["use_uring"] = "true"

# Running liburing with Docker
Docker by default blocks io_uring syscalls to the host system. These need to be explicitly enabled when running NIXL agents that use the posix plugin in Docker.

## Create a seccomp json file

```bash
$> wget https://github.com/moby/moby/blob/master/profiles/seccomp/default.json

# Add the following to the section, syscalls:names in default.json
# "io_uring_setup",
# "io_uring_enter",
# "io_uring_register",
# "io_uring_sync"

# Run docker with the new seccomp json file

$> docker run --security-opt seccomp=default.json -it --runtime=runc ... <imageid>
```
