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

## Multi-threaded use

With `NIXL_THREAD_SYNC_RW`, the backend creates several I/O queues, each with its own lock, and
assigns each transfer request to one of them round-robin when it is prepared. Threads working on
requests in different queues do not block each other. Other sync modes use a single queue.

| Parameter | Default | Meaning |
|---|---|---|
| `num_io_queues` | `0` | Number of I/O queues with `NIXL_THREAD_SYNC_RW`. `0` picks `min(hardware threads, 8)`; the maximum is 64. Ignored in other sync modes. |
| `ios_pool_size` | `65536` | I/O entries per queue. A single request must fit in one queue. |
| `kernel_queue_size` | `256` | Kernel queue depth per queue. |

Each Linux AIO queue reserves kernel AIO events against the system-wide `fs.aio-max-nr` limit.
If a queue after the first cannot be created, the backend logs a warning and runs with the queues
it has.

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
