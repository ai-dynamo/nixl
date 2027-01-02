<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# NIXL Benchmark

GPUNetIO supports optional WRITE striping with `--gpunetio_data_qp_count=N` (1–4)
(default 1). Use the same value on both endpoints. Compare counts with identical
bytes, descriptors, pipeline depth and consistency checking; one GPU per worker
avoids single-GPU scheduling time-slicing. The flag does not enable peer-MR or
change SGE construction. Multi-QP mode allocates the selected WRITE QPs plus a
dedicated READ QP. A striped request uses one kernel launch with one block per
WRITE QP on a shared internal posting stream.

A comprehensive benchmarking tool for the NVIDIA Inference Xfer Library (NIXL) that supports multiple coordination backends. NIXLBench provides performance testing across multiple communication backends and storage systems, making it ideal for evaluating high-performance data transfer scenarios in distributed computing environments.

**Coordination Options:**
- **ASIO**: Lightweight TCP socket-based coordination (no external dependencies required)
- **ETCD**: Coordination using etcd key-value store (optional)

## Table of Contents

1. [Features](#features)
2. [System Requirements](#system-requirements)
3. [Quick Start](#quick-start)
4. [Building](#building)
5. [Usage](#usage)
6. [Backend-Specific Examples](#backend-specific-examples)
7. [Troubleshooting](#troubleshooting)
8. [Support and Resources](#support-and-resources)

## Features

- **Multiple Communication Backends**: UCX, GPUNETIO, Mooncake, Libfabric for network communication
- **Storage Backend Support**: GDS, GDS_MT, AIS, POSIX, HF3FS, OBJ (S3), AZURE_BLOB,
  GUSLI, INFINIA, DAOS, WQS for storage operations
- **Flexible Communication Patterns**:
  - **Pairwise**: Point-to-point communication between pairs
  - **Many-to-one**: Multiple initiators to single target
  - **One-to-many**: Single initiator to multiple targets
  - **TP (Tensor Parallel)**: Optimized for distributed training workloads
- **Memory Type Support**: Tests both CPU (DRAM) and GPU (VRAM) memory transfers
- **Multiple Worker Types**:
  - **NIXL worker**: Full-featured with all backend support
  - **NVSHMEM worker**: GPU-focused with VRAM-only transfers
- **Flexible Coordination**:
  - **ASIO**: TCP socket-based coordination - no external dependencies required
  - **ETCD**: Optional worker coordination using etcd
- **Performance Features**:
  - Multi-threading support with configurable progress threads
  - VMM memory allocation support for CUDA Fabric
  - Comprehensive performance metrics with latency percentiles
  - Data consistency validation for reliability testing

## System Requirements

### Hardware Requirements
- **CPU**: x86_64 or aarch64 architecture
- **Memory**: Minimum 8GB RAM (16GB+ recommended for compilation)
- **Storage**: At least 20GB free disk space
- **GPU**: NVIDIA GPU with CUDA support (for GPU features)
- **Network**:
  - ***InfiniBand/Ethernet Adapters*** - UCX/GPUNetIO/Mooncake Backends
  - ***Elastic Fabric Adapters (EFA) in AWS*** - UCX/Libfabric Backends

### Software Requirements
- **Operating System**: Ubuntu 22.04/24.04 LTS (recommended) or RHEL-based
- **Docker**: Version 20.10+ (for container builds)
- **Git**: For source code management
- **CUDA Toolkit**: 13.x (for GPU features)
- **ROCm / HIP** (optional): when CUDA is absent, Meson can build VRAM paths
  with HIP. A single build can target one GPU stack. See
  [Building NIXL and NIXLBench with ROCm](#building-nixl-and-nixlbench-with-rocm).
- **Python**: 3.12+ (for benchmark utilities)

## Quick Start

### Using Docker (Recommended)

The fastest way to get started is using the pre-built Docker container:

```bash
# Clone the NIXL repository
git clone https://github.com/ai-dynamo/nixl.git
cd nixl/benchmark/nixlbench/contrib

# Build the container with default settings
./build.sh

# Run a basic two-node benchmark using ASIO (no ETCD required)
# On initiator node (start first; binds --asio_address and gets rank 0):
docker run -it --gpus all --network host nixlbench:latest \
  bash -c "nixlbench --runtime_type ASIO --asio_address <INITIATOR_IP> --asio_port 23456 \
           --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM"

# On target node (start after ~10 seconds; gets rank 1):
docker run -it --gpus all --network host nixlbench:latest \
  bash -c "nixlbench --runtime_type ASIO --asio_address <INITIATOR_IP> --asio_port 23456 \
           --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM"
```

### Native Installation

For development or when Docker is not available:

```bash
# Install system dependencies (Ubuntu/Debian)
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config \
  libgflags-dev libgrpc-dev libprotobuf-dev \
  python3-dev python3-pip

# Build and install NIXL first
cd /path/to/nixl
meson setup build --prefix=/usr/local/nixl --buildtype=release
cd build && ninja && sudo ninja install

# Build NIXLBench
cd /path/to/nixlbench
meson setup build -Dnixl_path=/usr/local/nixl --buildtype=release
cd build && ninja && sudo ninja install
```

## Building

### Docker Container Build (Recommended)

The Docker approach handles all dependencies automatically and is the most reliable method.

#### Prerequisites - Docker Installation

**Ubuntu/Debian:**
```bash
# Install Docker using convenience script
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh

# Add user to docker group (logout/login required)
sudo usermod -aG docker $USER
```

**RHEL/CentOS/Fedora:**
```bash
# Install Docker
sudo yum install -y yum-utils
sudo yum-config-manager --add-repo https://download.docker.com/linux/rhel/docker-ce.repo
sudo yum install -y docker-ce docker-ce-cli containerd.io

# Start Docker
sudo systemctl start docker && sudo systemctl enable docker
sudo usermod -aG docker $USER
```

#### Building the Container

```bash
# Navigate to the build directory
cd nixl/benchmark/nixlbench/contrib

# Basic build
./build.sh

# Advanced build options
./build.sh --build-type debug --arch aarch64 --python-versions "3.10,3.11,3.12"
```

**Available Build Options:**
| Option | Description | Default |
|--------|-------------|---------|
| `--nixl <path>` | Path to NIXL source directory | Parent NIXL Directory |
| `--nixlbench <path>` | Path to NIXLBench source directory | Current directory |
| `--ucx <path>` | Path to custom UCX source (optional) | Uses base image UCX |
| `--build-type <type>` | Build type: `debug` or `release` | `release` |
| `--base-image <image>` | Base Docker image | `nvcr.io/nvidia/cuda-dl-base` |
| `--base-image-tag <tag>` | Base image tag | `26.11-cuda13.5-devel-ubuntu24.04` |
| `--arch <arch>` | Target architecture: `x86_64` or `aarch64` | Auto-detected |
| `--python-versions <versions>` | Python versions (comma-separated) | `3.12` |
| `--tag <tag>` | Custom Docker image tag | Auto-generated |
| `--no-cache` | Disable Docker build cache | Cache enabled |

### Native Build

For development environments or when Docker is not available.

#### Core Dependencies

**Required:**
- **NIXL**: Core communication library
- **UCX**: Unified Communication X library
- **CUDA**: NVIDIA CUDA Toolkit 13.x
- **CMake**: Build system (≥3.20)
- **Meson**: Build system for NIXL/NIXLBench
- **Ninja**: Build backend
- **ASIO**: Bundled TCP socket runtime subproject
- **GFlags**: Command line flag processing
- **OpenMP**: Multi-threading support

**Optional:**
- **etcd-cpp-api**: C++ client library for ETCD runtime support
- **LibFabric**: Fabric communication library
- **DOCA**: NVIDIA DOCA SDK for GPUNetIO
- **AWS SDK C++**: For S3 object storage backend
- **Azure SDK for C++**: For Azure Blob Storage backend
- **GDS**: NVIDIA GPUDirect Storage
- **GUSLI**: G3+ User Space Access Library for direct block device access
- **NVSHMEM**: Required for NVSHMEM worker type
- **hwloc**: Hardware locality detection (required for Libfabric only)

**Python Dependencies:**
- **PyTorch**: For KV-cache benchmarks
- **NumPy**: Numerical computing
- **PyYAML**: YAML configuration parsing
- **Click**: Command-line interface
- **Tabulate**: Table formatting

#### System Dependencies Installation

**Ubuntu/Debian:**
```bash
sudo apt-get update && sudo apt-get install -y \
  build-essential cmake ninja-build pkg-config \
  autotools-dev automake libtool libz-dev flex \
  libgtest-dev hwloc libhwloc-dev libgflags-dev \
  libgrpc-dev libgrpc++-dev libprotobuf-dev \
  libaio-dev protobuf-compiler-grpc \
  libcpprest-dev \
  pybind11-dev libclang-dev libcurl4-openssl-dev \
  libssl-dev uuid-dev libxml2-dev zlib1g-dev python3-dev python3-pip

# Install RDMA/InfiniBand packages
sudo apt-get reinstall -y --no-install-recommends \
  autoconf automake libtool pkg-config make g++ \
  libnuma-dev librdmacm-dev ibverbs-providers \
  libibverbs-dev rdma-core ibverbs-utils libibumad-dev
```

#### CUDA Toolkit Installation
```bash
# Install the CUDA toolkit
# Follow https://developer.nvidia.com/cuda-downloads for your distribution

# Set environment variables
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

#### UCX Installation
```bash
# Option 1: Use system UCX
sudo apt-get install -y libucx-dev

# Option 2: Build from source
git clone https://github.com/openucx/ucx.git
cd ucx
./autogen.sh
./contrib/configure-release --with-cuda=/usr/local/cuda --enable-mt
make -j$(nproc) && sudo make install
```

#### etcd-cpp-api Installation (Optional for ETCD Runtime)

```bash
# Clone and build etcd-cpp-api when ETCD runtime support is needed
git clone --depth 1 https://github.com/etcd-cpp-apiv3/etcd-cpp-apiv3.git
cd etcd-cpp-apiv3

# Remove cpprestsdk dependency from CMake config (already installed via apt)
sed -i '/^find_dependency(cpprestsdk)$/d' etcd-cpp-api-config.in.cmake

# Build and install
mkdir build && cd build
cmake .. \
  -DBUILD_ETCD_CORE_ONLY=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX=/usr/local
make -j$(nproc) && sudo make install
sudo ldconfig
```

#### Optional Dependencies

**LibFabric:**
```bash
wget https://github.com/ofiwg/libfabric/releases/download/v1.21.0/libfabric-1.21.0.tar.bz2
tar xjf libfabric-1.21.0.tar.bz2 && cd libfabric-1.21.0
./configure --prefix=/usr/local --with-cuda=/usr/local/cuda --enable-cuda-dlopen --enable-efa
make -j$(nproc) && sudo make install
```

**AWS SDK C++ (for S3 backend):**
```bash
git clone --recurse-submodules https://github.com/aws/aws-sdk-cpp.git --branch 1.11.581
mkdir sdk_build && cd sdk_build
cmake ../aws-sdk-cpp/ \
  -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_ONLY="s3" \
  -DENABLE_TESTING=OFF \
  -DCMAKE_INSTALL_PREFIX=/usr/local
make -j$(nproc) && sudo make install
```

**Azure SDK for C++ (for Azure Blob Storage backend):**
```bash
git clone --depth 1 https://github.com/Azure/azure-sdk-for-cpp.git --branch  azure-storage-blobs_12.15.0
cd azure-sdk-for-cpp/
mkdir build && cd build
AZURE_SDK_DISABLE_AUTO_VCPKG=1 cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX=/usr/local -DDISABLE_AMQP=ON -DDISABLE_AZURE_CORE_OPENTELEMETRY=ON
cmake --build . --target azure-storage-blobs azure-identity
cmake --install sdk/core
cmake --install sdk/storage/azure-storage-common
cmake --install sdk/storage/azure-storage-blobs
cmake --install sdk/identity
```

**DOCA (Optional):**
```bash
# Add Mellanox repository and install DOCA, from the release pinned in contrib/doca.env
. /path/to/nixl/contrib/doca.env
wget https://www.mellanox.com/downloads/DOCA/DOCA_v${DOCA_RELEASE}/host/doca-host_${DOCA_RELEASE}-${DOCA_HOST_BUILD}-ubuntu2404_amd64.deb -O doca-host.deb
sudo dpkg -i doca-host.deb
sudo apt-get update && sudo apt-get install -y doca-sdk-gpunetio libdoca-sdk-gpunetio-dev libdoca-sdk-telemetry-exporter-dev collectx-clxapidev
```

**GUSLI (Optional - for GUSLI backend):**
```bash
# Clone and build GUSLI
git clone https://github.com/nvidia/gusli.git
cd gusli
make all BUILD_RELEASE=1 BUILD_FOR_UNITEST=0 VERBOSE=1 ALLOW_USE_URING=1

# Install library and headers
sudo cp libgusli_clnt.so /usr/lib/
sudo cp gusli_*.hpp /usr/include/
sudo ldconfig
```

**Note**: GUSLI must be built before building NIXL. See [GUSLI Plugin README](../../src/plugins/gusli/README.md) for detailed installation and usage instructions.

#### Python Environment Setup
```bash
# Install uv (modern Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create virtual environment
uv venv .venv --python 3.12
source .venv/bin/activate

# Install Python dependencies
uv pip install meson pybind11 patchelf pyYAML click tabulate torch
```

#### Building NIXL and NIXLBench

```bash
# Build NIXL first
cd /path/to/nixl
rm -rf build && mkdir build
uv run meson setup build --prefix=/usr/local/nixl --buildtype=release
cd build && ninja && sudo ninja install

# Update library paths
echo "/usr/local/nixl/lib/x86_64-linux-gnu" | sudo tee /etc/ld.so.conf.d/nixl.conf
echo "/usr/local/nixl/lib/x86_64-linux-gnu/plugins" | sudo tee -a /etc/ld.so.conf.d/nixl.conf
sudo ldconfig

# Build NIXLBench
cd /path/to/nixlbench
rm -rf build && mkdir build
uv run meson setup build \
  -Dnixl_path=/usr/local/nixl/ \
  -Dbuild_raw_cli=true \
  -Dprefix=/usr/local/nixlbench \
  --buildtype=release
cd build && ninja && sudo ninja install

# Update PATH
export PATH=/usr/local/nixlbench/bin:/usr/local/nixl/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/nixlbench/lib:$LD_LIBRARY_PATH
```

#### Building NIXL and NIXLBench with ROCm

ROCm is never detected automatically. Pass `-Drocm_path=<prefix>` (the ROCm
install root, e.g. `/opt/rocm`) to both the NIXL and NIXLBench configures:

```bash
# NIXL (builds the AIS plugin when hipFile is found under rocm_path)
uv run meson setup build --prefix=/usr/local/nixl --buildtype=release \
  -Drocm_path=/opt/rocm

# NIXLBench
uv run meson setup build -Dnixl_path=/usr/local/nixl/ --buildtype=release \
  -Drocm_path=/opt/rocm -Dnixlbench_gpu=rocm
```

A single NIXLBench build targets one GPU stack, selected by `nixlbench_gpu`:
- `auto` (default): CUDA when present, otherwise ROCm. Without `rocm_path`, an
  AMD-only machine silently gets a CPU-only (DRAM) build.
- `cuda` / `rocm`: force that stack; configure fails if it is not found.

To build for both stacks on one machine, run two Meson configures in separate
build directories.

#### Available Meson Build Options
- `nixl_path`: Path to NIXL installation (default: /usr/local)
- `cudapath_inc`: Include path for CUDA
- `cudapath_lib`: Library path for CUDA
- `cudapath_stub`: Extra stub path for CUDA
- `etcd_inc_path`: Path to ETCD C++ client includes
- `etcd_lib_path`: Path to ETCD C++ client library
- `nvshmem_inc_path`: Path to NVSHMEM include directory
- `nvshmem_lib_path`: Path to NVSHMEM library directory
- `rocm_path`: Path to ROCm installation; required for any ROCm build (default: empty, ROCm not used)
- `nixlbench_gpu`: GPU stack to build against: `auto`, `cuda`, or `rocm` (default: auto)
- `use_rocm`: Deprecated alias for `nixlbench_gpu=rocm`; an empty `rocm_path` then defaults to `/opt/rocm` (default: false)
- `build_raw_cli`: Build the experimental CLI11-based raw command path (default: false)
- `build_tests`: Build NIXLBench tests for non-release builds (default: true)
- `buildtype`: Build type: `debug`, `release`, `debugoptimized` (default: release)
- `prefix`: Installation prefix (default: /usr/local)

## Usage

### Verb-based interface

When configured with `-Dbuild_raw_cli=true`, NIXLBench also provides a
verb-based interface. The first available command is `raw posix`, which runs
the existing NIXLBench worker with three explicit ownership layers:

- `raw` owns benchmark controls such as operation, transfer sizes, iterations,
  threads, and consistency checking.
- NIXLBench owns shared `FILE_SEG` resource controls such as path, filenames,
  file count, and direct file opening, and exposes them only when advertised by
  the selected plugin.
- The installed plugin owns its initialization parameters. NIXLBench forwards
  `--plugin-param KEY VALUE` overrides without interpreting names, values,
  ranges, or relationships.

Raw and `FILE_SEG` options are accepted before or after the backend subcommand.
Sizes accept `KB`, `MB`, `GB`, and `TB`, using 1024-based multipliers.

```bash
# Create the directory used by the examples below
mkdir -p /tmp/nixlbench-data

# Inspect backend-neutral raw benchmark controls
nixlbench raw --help

# Inspect POSIX configuration exposed by this plugin build
nixlbench raw posix --help

# Print the resolved configuration without creating a worker or touching files
nixlbench raw posix \
  --path /tmp/nixlbench-data \
  --total-buffer-size 64MB \
  --start-block-size 4KB \
  --max-block-size 1MB \
  --dry-run

# Run a checked write using the same existing benchmark execution machinery
nixlbench raw posix \
  --path /tmp/nixlbench-data \
  --operation write \
  --total-buffer-size 64MB \
  --start-block-size 4KB \
  --max-block-size 1MB \
  --check-consistency

# Override exact initialization keys advertised by this plugin build
nixlbench raw posix \
  --path /tmp/nixlbench-data \
  --total-buffer-size 64MB \
  --start-block-size 4KB \
  --max-block-size 1MB \
  --plugin-param ios_pool_size 4096 \
  --plugin-param use_uring true
```

Plugin keys and values retain their published spelling and exact string values.
Only keys advertised by the selected plugin may be overridden. The plugin
interprets and validates the resolved values during backend creation rather than
through copied NIXLBench rules, so the `use_uring` example depends on that
parameter being advertised by the installed POSIX plugin.

The existing flags-only interface remains available for all other commands.


### ASIO Runtime Setup (Recommended - No External Dependencies)

NIXLBench supports ASIO runtime using TCP sockets for metadata exchange. For two-instance UCX runs this removes the need to run an ETCD service or provide `--etcd_endpoints`.

**Key Requirements for ASIO Runtime:**
1. Use `--runtime_type ASIO`.
2. Use the initiator node's IP address for `--asio_address`; hostnames are not accepted by the ASIO runtime.
3. Use the same `--asio_address` and `--asio_port` on both instances.
4. ASIO supports two NIXLBench instances. Use ETCD for larger multi-process coordination.
5. The ASIO runtime ignores rank environment variables such as `OMPI_COMM_WORLD_RANK`: the instance that binds `--asio_address` (started first) receives rank 0 (`initiator`), and the connecting peer receives rank 1 (`target`). Start the initiator instance before the target instance.

**Two-node UCX VRAM example:**

```bash
INITIATOR_IP=<initiator-node-ip>
PORT=23456

# Initiator node (rank 0): start first, then wait about 10 seconds before launching the target.
./nixlbench --runtime_type ASIO --asio_address "${INITIATOR_IP}" --asio_port "${PORT}" \
  --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM

# Target node (rank 1): start second.
./nixlbench --runtime_type ASIO --asio_address "${INITIATOR_IP}" --asio_port "${PORT}" \
  --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM
```

#### Replay one local payload batch

The flags interface accepts `--payload_file` for two ASIO/UCX peers in pairwise SG mode.
Use a trusted, seekable local binary file on each peer. Each file must contain exactly
one batch of consecutive complete blocks, with any scales and padding already present.
Use the same build and matching transfer settings on both peers, including iteration
and warmup counts. Both peers must opt in and use identical bytes, geometry and
direction. Two replay-aware ranks reject a one-sided opt-in or incompatible
plan at their startup barrier before buffer allocation. File errors are checked
after registration. Run with bounded timeouts and check both exit statuses.

For example, create a deterministic two-block fixture on both hosts and run the same
command twice, first on the initiator and then on the target.

```bash
python3 -c 'from pathlib import Path; Path("blocks.bin").write_bytes(bytes(range(256))*16 + bytes(range(255,-1,-1))*16)'
./nixlbench --runtime_type ASIO --asio_address "$INITIATOR_IP" --asio_port 23456 \
  --backend UCX --op_type WRITE --initiator_seg_type DRAM --target_seg_type DRAM \
  --start_block_size 4096 --max_block_size 4096 --total_buffer_size 8192 \
  --start_batch_size 2 --max_batch_size 2 --payload_file blocks.bin
```

For READ the target provides the data. For WRITE the initiator provides it.
The initiator reports a diagnostic FNV-1a checksum, byte offset zero, block size and count.
The destination starts with the bitwise complement of the source. Both peers verify
the final buffer byte for byte after the transfer barrier. All iterations reuse the
same batch, so a successful final check cannot prove every iteration transferred it.
File I/O, initialization, device staging and verification are outside the timed interval.

Use one device per peer, one thread, one pipeline slot, one batch repeat and fixed
iteration counts. Disable location randomization, Device API and `--check_consistency`.
CUDA builds also accept VRAM. Omit `--payload_file` on both peers to retain the
existing startup message, initialization and consistency behavior. Keep captures local.

Run the optional two-process DRAM regression on a private host with a free loopback
port using `bash tests/replay_pair.sh /path/to/nixlbench 23075`. This requires UCX,
Bash and GNU coreutils. It checks both directions, mixed opt-in and default execution.

**Generic Slurm/Pyxis launch pattern:**

```bash
NODES=($(scontrol show hostnames "${SLURM_JOB_NODELIST}"))
INITIATOR_NODE=${NODES[0]}
TARGET_NODE=${NODES[1]}
INITIATOR_IP=$(srun --nodes=1 --nodelist="${INITIATOR_NODE}" hostname -i | awk '{print $1}')
PORT=23456
IMAGE=<container-image>

# Start initiator (rank 0, listener) first
srun --nodes=1 --nodelist="${INITIATOR_NODE}" --gpus=1 \
  --container-image="${IMAGE}" \
  nixlbench --runtime_type ASIO --asio_address "${INITIATOR_IP}" --asio_port "${PORT}" \
  --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM &

sleep 10

# Start target (rank 1, connects to initiator)
srun --nodes=1 --nodelist="${TARGET_NODE}" --gpus=1 \
  --container-image="${IMAGE}" \
  nixlbench --runtime_type ASIO --asio_address "${INITIATOR_IP}" --asio_port "${PORT}" \
  --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM

wait
```

### Basic Usage Examples

```bash
# Basic two-node UCX benchmark with VRAM transfers. Run on both nodes with the
# same ASIO address and port as shown above.
./nixlbench --runtime_type ASIO --asio_address <initiator-node-ip> --asio_port 23456 \
  --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM

# UCX benchmark with VMM memory localized to locality domain 0 (use 1 for domain 1)
./nixlbench --runtime_type ASIO --asio_address <initiator-node-ip> --asio_port 23456 \
  --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM --enable_vmm --use_localized=0

# Single-instance POSIX storage benchmark
./nixlbench --backend POSIX --filepath /mnt/storage/testdir

# Single-instance GDS storage benchmark, when GPUDirect Storage is available
./nixlbench --backend GDS --filepath /mnt/storage/testdir --storage_enable_direct

# S3 object storage benchmark
./nixlbench --backend OBJ --obj_bucket_name my-bucket \
  --obj_access_key "$AWS_ACCESS_KEY_ID" --obj_secret_key "$AWS_SECRET_ACCESS_KEY"

# DAOS object storage benchmark (single process, no ETCD required)
./nixlbench --backend DAOS --daos_pool nixl_pool --daos_container nixl_cont --daos_mount_path /mnt/dfuse

# Multi-threaded two-node UCX benchmark with progress threads
./nixlbench --runtime_type ASIO --asio_address <initiator-node-ip> --asio_port 23456 \
  --backend UCX --num_threads 4 --enable_pt --progress_threads 2
```

### Pipeline depth

For NIXL workers, descriptor depth is the smaller of the configured pipeline depth
and the larger per-worker iteration count across warmup and measurement, after
iteration rounding and the large-block reduction. Each phase caps active requests
to its iteration count while preserving each request's batch size.

The POSIX integration tests cover short READ/WRITE phases, capped WRITE byte
boundaries, large blocks with multiple workers, and phase warning behavior.

### Command Line Options

#### Core Configuration

```text
--config_file PATH         # Configuration file (default: NONE)
--runtime_type NAME        # Type of runtime to use [ETCD, ASIO] (default: ETCD)
--worker_type NAME         # Worker to use to transfer data [nixl, nvshmem] (default: nixl)
--backend NAME             # Communication backend [UCX, GDS, GDS_MT, AIS, POSIX, GPUNETIO, MOONCAKE, HF3FS, OBJ, AZURE_BLOB, GUSLI, INFINIA, DAOS, WQS] (default: UCX)
--benchmark_group NAME     # Name of benchmark group for parallel runs (default: default)
```

#### Memory and Transfer Configuration
```
--initiator_seg_type TYPE  # Memory segment type for initiator [DRAM, VRAM] (default: DRAM)
--target_seg_type TYPE     # Memory segment type for target [DRAM, VRAM] (default: DRAM)
--scheme NAME              # Communication scheme [pairwise, manytoone, onetomany, tp] (default: pairwise)
--mode MODE                # Process mode [SG (Single GPU per proc), MG (Multi GPU per proc)] (default: SG)
--op_type TYPE             # Operation type [READ, WRITE, QUERY] (default: WRITE)
--check_consistency        # Enable consistency checking
--total_buffer_size SIZE   # Total buffer size across devices per process (default: 8GiB)
--start_block_size SIZE    # Starting block size (default: 4KiB)
--max_block_size SIZE      # Maximum block size (default: 64MiB)
--start_batch_size SIZE    # Starting batch size (default: 1)
--max_batch_size SIZE      # Maximum batch size (default: 1)
--batch_repeat NUM         # Number of times to repeat each batch size (default: 1)
--recreate_xfer            # Recreate xfer for every iteration
```

#### Performance and Threading
```
--num_iter NUM             # Number of iterations (default: 1000)
--warmup_iter NUM          # Number of warmup iterations (default: 100)
--large_blk_iter_ftr NUM   # Factor to reduce transfer iteration for block size above 1MB (default: 16)
--num_threads NUM          # Number of threads used by benchmark (default: 1)
--num_initiator_dev NUM    # Number of devices in initiator processes (default: 1)
--num_target_dev NUM       # Number of devices in target processes (default: 1)
--enable_pt                # Enable progress thread (only used with nixl worker)
--progress_threads NUM     # Number of progress threads (default: 0)
--enable_vmm               # Enable VMM memory allocation for VRAM buffers
--vmm_gdr_capable BOOL     # Set gpuDirectRDMACapable for non-localized VMM(default: true)
--use_localized DOMAIN     # VMM locality: -1 disabled, 0 domain 0, 1 domain 1; requires --enable_vmm
```

`--vmm_gdr_capable` only controls non-localized VMM allocations. Explicit
locality-domain allocations always use `gpuDirectRDMACapable=0`. Use
`--enable_vmm --use_localized=-1 --vmm_gdr_capable=0` when placement is
provided by CUDA MPS locality-domain devices; setting the GDR-capable flag opts
such allocations out of that placement.

To transfer from both locality domains concurrently, launch two two-worker benchmark groups with
distinct `--benchmark_group` values. Select domain 0 in one group and domain 1 in the other.
Each process then has one memory location and one independent backend worker. Physical CUDA
devices can differ between the initiator and target processes.

#### Device and Network Configuration
```
--device_list LIST         # Comma-separated device names, or all (default: all)
--asio_address IP          # Initiator (rank 0 listener) ASIO TCP IP address used by both instances (default: 127.0.0.1)
--asio_port PORT           # ASIO TCP port used by both two-node instances (default: 12345)
--asio_recv_timeout_s SEC  # Seconds an ASIO instance waits for each message from the other; connection setup has a separate fixed timeout (default: 15)
--etcd_endpoints URL       # ETCD server URL when using --runtime_type ETCD
--etcd_barrier_poll_ms MS  # Interval at which the ETCD runtime polls a barrier, in ms, 1 to 3000 (default: 3000)
--etcd_msg_poll_ms MS      # Interval at which the ETCD runtime polls for a message or its acknowledgment, in ms, 1 to 3000 (default: 3000)
```

With `--runtime_type ETCD`, a rank leaves a barrier at its first poll after the last rank arrives,
so the ranks leave up to one `--etcd_barrier_poll_ms` apart. In SG pairwise mode each initiator
times its own loop after a barrier and Aggregate B/W sums their rates, so the loops should run
over the same window, much longer than the interval. Smaller values (e.g. 10) narrow the spread
but increase load on the etcd server while ranks wait. The barrier timeout does not depend on the
interval (see [Using ETCD for Coordination](#using-etcd-for-coordination)).

Setup exchanges metadata and descriptors as point-to-point messages. A rank sees a message, or the
acknowledgment of its own, at its first poll after the other rank wrote it, so polling adds up to one
`--etcd_msg_poll_ms` to each, on top of the time the other rank takes to write it. Smaller values
shorten setup but increase load on the etcd server while ranks wait. The 180 s message timeout does
not depend on the interval.

#### Storage Backend Options (GDS, GDS_MT, AIS, POSIX, HF3FS, OBJ, AZURE_BLOB, DAOS)
```
--filepath DIR             # Existing directory where the benchmark files are created (default: current directory)
--num_files NUM            # Number of files used by benchmark (default: 1)
--storage_enable_direct    # Enable direct I/O for storage operations
--randomize_location_mode MODE    # Controls block location randomization [none, blockaligned, bytealigned] (default: none)
                                  # blockaligned: randomizes the order of the otherwise sequentially block aligned iov's in the batch, also works on object plugins
                                  # bytealigned: randomizes the offset per iov scrambling the block order instead of being sequential.
--randomize_location_mode_seed NUM  # random seed used for randomized location mode (default: 0)
                                    # 0 signals using the random_device for the seed

```

#### Backend-Specific Options

**GDS Backend:**
```
--gds_batch_pool_size NUM  # Batch pool size for GDS operations (default: 32)
--gds_batch_limit NUM      # Batch limit for GDS operations (default: 128)
```

**GDS_MT / AIS `mt` mode (multi-threaded file backends):**
```
--gds_mt_num_threads NUM   # Taskflow worker threads for GDS_MT and AIS (default: 1)
```

Both plugins use a `thread_count` init parameter; nixlbench forwards your CLI
`--gds_mt_num_threads` flag unchanged. Paths start at `src/plugins/cuda_gds/`,
`src/plugins/rocm_ais/`, `src/utils/file/` (shared file helpers).


**POSIX Backend:**
```
--posix_api_type TYPE      # API type for POSIX operations [AIO, URING, POSIXAIO] (default: AIO)
--posix_ios_pool_size SIZE # IO pool size for POSIX operations (default: 65536)
--posix_kernel_queue_size SIZE # Kernel queue size for AIO and URING APIs (default: 256)
```

**GPUNETIO Backend:**
```
--gpunetio_device_list LIST # Comma-separated GPU CUDA device id for GPUNETIO
--gpunetio_oob_list IFACE   # OOB interface name for the control path
--gpunetio_gid_index N      # RoCE GID table index (default: 0)
--gpunetio_oob_port PORT    # OOB TCP port (default: 6544)
--gpunetio_data_qp_count N  # GPUNetIO WRITE QPs per peer [1-4] (default: 1)
--gpunetio_write_stripe MODE # GPUNETIO WRITE distribution: slots (default) or bytes
--gpunetio_write_stripe_min_bytes N # Minimum bytes per WRITE QP in bytes mode (default: 4194304)
```

**OBJ (S3) Backend:**
```
--obj_access_key KEY       # Access key for S3 backend
--obj_secret_key KEY       # Secret key for S3 backend
--obj_session_token TOKEN  # Session token for S3 backend
--obj_bucket_name NAME     # Bucket name for S3 backend
--obj_scheme SCHEME        # HTTP scheme for S3 backend [http, https] (default: http)
--obj_region REGION        # Region for S3 backend (default: eu-central-1)
--obj_use_virtual_addressing # Use virtual addressing for S3 backend
--obj_endpoint_override URL # Endpoint override for S3 backend
--obj_req_checksum TYPE    # Required checksum for S3 backend [supported, required] (default: supported)
```

**AZURE_BLOB Backend:**
```
--azure_blob_account_url ACCOUNT_URL              # Account URL for Azure Blob backend
--azure_blob_container_name CONTAINER_NAME        # Container name for Azure Blob backend
--azure_blob_connection_string CONNECTION_STRING  # Connection string for Azure Blob backend
```

**DAOS Backend:**
```
--daos_pool NAME                       # DAOS pool label or UUID (required)
--daos_container NAME                  # DAOS POSIX container label or UUID (required)
--daos_system NAME                     # Optional DAOS system name
--daos_mount_path PATH                 # dfuse mount used for setup, validation, and cleanup
--daos_object_class NAME               # DAOS object class for newly created files
--daos_object_class_hint HINT           # DAOS DFS object-class hint
--daos_chunk_size BYTES                # DFS chunk size for newly created files (default: 0)
--daos_oclass_id ID                    # Numeric DAOS object-class ID (default: 0)
--daos_num_event_queues NUM            # Independent DAOS EQ/progress workers (default: 1)
--daos_max_inflight_per_queue NUM      # Maximum in-flight I/O per EQ (default: 1024)
--daos_submission_batch_size NUM       # Operations submitted per worker pass (default: 32)
--daos_completion_batch_size NUM       # Completions reaped per progress call (default: 128)
--daos_progress_cpu_affinity LIST       # Comma-separated CPUs, one entry per progress worker
```

**GUSLI Backend:**
```
--device_list LIST                     # Device specs in format 'id:type:path' (e.g., '11:F:./store0.bin,27:K:/dev/nvme0n1')
                                       # Type: F (file), K (kernel device), N (networked server with t/u prefix)
--gusli_client_name NAME               # Client identifier (default: NIXLBench)
--gusli_max_simultaneous_requests NUM  # Concurrent request limit (default: 32)
--gusli_device_security LIST           # Comma-separated security flags per device (e.g., 'sec=0x3,sec=0x71')
--gusli_device_byte_offsets LIST       # Comma-separated LBA offset in bytes per device (default: 1048576)
--gusli_config_file CONTENT            # Custom config file content (auto-generated if not provided)
--gusli_try_use_uring                  # Try to use io_uring engine in GUSLI backend (default: false)

Note: storage_enable_direct is automatically enabled for GUSLI backend
```

**INFINIA Backend:**
```
No INFINIA-specific command-line options. The plugin is configured through
RED_* environment variables or NIXL's common TOML configuration (NIXL_CONFIG_FILE).

  Environment / top-level TOML keys:
    RED_CLUSTER=NAME                   # Infinia cluster name
    RED_TENANT=NAME[/SUBTENANT]        # Tenant name, optionally with subtenant
    RED_DATASET=NAME                   # Dataset name

  [infinia] TOML table (optional tuning):
    sthreads = NUM                     # Number of service threads (default: 8)
    num_buffers = NUM                  # Pre-allocated deferred operation buffers for async ops (default: 512)
    num_ring_entries = NUM             # Depth of the asynchronous I/O ring buffer (default: 512)
    coremasks = "VALUE"                # CPU affinity: hex ("0x0F") or list ("0-3,8") (default: "0x2")
    use_dmabuf = BOOL                  # Use DMA-BUF for GPU memory registration (default: true)
    max_retries = NUM                  # BatchTask retry limit (default: library default)
    batch_size = NUM                   # Async operations per batch (default: library default)

See src/plugins/infinia/infinia_example.conf for a complete example.
```

### Configuration File

The name of a config file can be specified using the `--config_file` command line parameter. The config file is in TOML format.

Each existing command-line parameter can also be placed in the global scope (no sections) of the configuration file, so the following invocations (with `/mnt/test` an existing directory):

```
nixlbench --backend POSIX --filepath /mnt/test --posix_api_type AIO --max_block_size 2097152
```
and

```
nixlbench --config_file /tmp/nixlbench.config
```

where `/tmp/nixlbench.config` contains:

```toml
backend="POSIX"
filepath="/mnt/test"
posix_api_type="AIO"
max_block_size=2097152
```

are identical.

If a parameter exists in the config file and is also explicitly specified on the command line, the latter takes precedence.

### Using ETCD for Coordination

NIXLBench can also use an ETCD key-value store for coordination between benchmark workers. Use ETCD when you need ETCD-backed rank assignment or coordination beyond the two-instance ASIO runtime.

**ETCD Requirements:**
- **Optional**: Two-instance UCX, GPUNETIO, Mooncake, and Libfabric runs can use `--runtime_type ASIO` instead.
- **Required**: Network backends when using `--runtime_type ETCD`.
- **Optional**: Storage backends (GDS, GDS_MT, AIS, POSIX, HF3FS, OBJ, GUSLI, DAOS) running as single instances.
- **Required**: Storage backends when ETCD coordination is explicitly requested with `--etcd_endpoints`.

For non-storage backends using `--runtime_type ETCD`, NIXLBench defaults to `http://localhost:2379` when `--etcd_endpoints` is not provided. In that case, an ETCD server must be running on `localhost:2379`; otherwise, provide `--etcd_endpoints` explicitly to point to a custom ETCD server.

**Start ETCD server:**

```bash
# Option 1: Using Docker
docker run -d --name etcd-server \
  -p 2379:2379 -p 2380:2380 \
  quay.io/coreos/etcd:v3.5.18 \
  /usr/local/bin/etcd \
  --data-dir=/etcd-data \
  --listen-client-urls=http://0.0.0.0:2379 \
  --advertise-client-urls=http://0.0.0.0:2379 \
  --listen-peer-urls=http://0.0.0.0:2380 \
  --initial-advertise-peer-urls=http://0.0.0.0:2380 \
  --initial-cluster=default=http://0.0.0.0:2380

# Option 2: Native installation
sudo apt-get install -y etcd-server etcd-client
sudo systemctl start etcd && sudo systemctl enable etcd
```

**For ETCD-backed multi-node benchmarks:**

1. Ensure an ETCD server is running.
2. Launch multiple nixlbench instances pointing to the same ETCD server
3. Multiple instances should be launched within the barrier timeout of 180 seconds, which does not depend on `--etcd_barrier_poll_ms`.

**For single-instance storage benchmarks:**

```bash
# No ETCD needed - just run directly
./nixlbench --backend GDS --filepath /mnt/storage/testdir

# Or with explicit ETCD if coordination is needed
./nixlbench --etcd_endpoints http://etcd-server:2379 --backend GDS --filepath /mnt/storage/testdir
```

**For ETCD-backed multi-instance benchmarks:**

```bash
# On host 1
./nixlbench --runtime_type ETCD --etcd_endpoints http://etcd-server:2379 \
  --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM

# On host 2
./nixlbench --runtime_type ETCD --etcd_endpoints http://etcd-server:2379 \
  --backend UCX --initiator_seg_type VRAM --target_seg_type VRAM
```
The workers automatically coordinate ranks through ETCD as they connect. Note, the second nixlbench should be started within the barrier timeout above, otherwise the first instance will stop with an error in the barrier.

### Backend-Specific Examples

#### Network Backends

**UCX Backend (Default)**

```bash
# Basic two-node UCX benchmark. Run on both nodes with the same ASIO address
# and port; start the initiator before the target.
./nixlbench --runtime_type ASIO --asio_address <initiator-node-ip> --asio_port 23456 \
  --backend UCX

# UCX with one explicit device per rank.
./nixlbench --runtime_type ASIO --asio_address <initiator-node-ip> --asio_port 23456 \
  --backend UCX --device_list <ucx-device>
```

For pairwise UCX runs, `--device_list` must match the configured initiator and target device counts. For UCX multi-rail experiments, keep `--device_list all` and use UCX environment variables such as `NIXL_UCX_NET_DEVICES` to constrain NIC selection. NIXL reads `NIXL_UCX_<X>` before falling back to `UCX_<X>`; the prefixed form does not affect other UCX users in the same process, such as MPI.

**GPUNETIO Backend:**

```bash
# DOCA GPUNetIO with specific GPU devices
./nixlbench --runtime_type ASIO --asio_address <initiator-node-ip> --asio_port 23456 \
  --backend GPUNETIO --gpunetio_device_list 0,1

# GET from a GPU kernel while host READs run through the same backend
./nixlbench --runtime_type ASIO --asio_address <initiator-node-ip> --asio_port 23456 \
  --backend GPUNETIO --op_type READ --initiator_seg_type VRAM --target_seg_type VRAM \
  --use_device_api --num_threads 64 --device_channel_num 2 --device_api_mixed
```

With `--use_device_api`, a GPU kernel issues the GETs (READ only, VRAM on both sides).
`--num_threads` is its block size, and `--device_channel_num` sets the device GET QPs per peer,
which must match on both peers. `--device_api_mixed` also posts host READs with notifications
from a CPU thread, on their own buffers, while the kernel runs. The table row reports the device
GET; a "Host READs next to device GET" line above it reports the host READs.
`--check_consistency` checks the buffers of both.

**Note**: If two local GPUNETIO workers share one physical GPU, their persistent
kernels may be time-sliced, causing high latency and low bandwidth. Use one GPU
per worker, or [CUDA MPS](https://docs.nvidia.com/deploy/mps/index.html) if only
one GPU is available.

### Storage Backends

The examples below write their files into `/mnt/storage/testdir`. Create it on
the device you want to measure first: `mkdir -p /mnt/storage/testdir`.

**DOCA_MEMOS object keys:**

DOCA_MEMOS uses a fresh random 128-bit object key for each registered thread/device/batch
entry. Keys are supplied through `metaInfo` as 32 hexadecimal characters, which the backend
decodes into 16 binary bytes. The descriptor `dev_id` remains a local numeric identifier;
it is not used as the object key. This avoids small-integer keys with mostly constant bytes
and gives independent clients independent object sets, with negligible collision probability.

Keys are generated from OS entropy during registration, independently of
`randomize_location_mode_seed`. The same registered keys are reused for READ prepopulation,
verification, and timed iterations; separate runs generate new keys. This does not add a
hash-library dependency or change the DOCA_MEMOS backend. Confirm placement with per-target
counters when measuring a distributed deployment; random keys alone do not verify routing.

**GDS (GPU Direct Storage):**
```bash
# Basic GDS benchmark (no ETCD needed for single instance)
./nixlbench --backend GDS --filepath /mnt/storage/testdir --storage_enable_direct

# GDS with ETCD coordination
./nixlbench --etcd_endpoints http://etcd-server:2379 --backend GDS --filepath /mnt/storage/testdir --storage_enable_direct

# GDS with custom batch settings
./nixlbench --backend GDS --filepath /mnt/storage/testdir --gds_batch_pool_size 64 --gds_batch_limit 256
```

**GDS_MT (Multi-threaded GDS):**
```bash
# Multi-threaded GDS (no ETCD needed for single instance)
./nixlbench --backend GDS_MT --filepath /mnt/storage/testdir --gds_mt_num_threads 8
```

**AIS (AMD Infinity Storage, multi-threaded `mt` mode):**
```bash
# Requires NIXL built with AIS; --filepath is a directory prefix (test files
# are created under it). Use a hipFile-capable path (see plugin docs).
./nixlbench --backend AIS --filepath /mnt/storage/ais-dir --initiator_seg_type VRAM --gds_mt_num_threads 8
```

For a containerized AMD GPU + NVMe directory + `ais-stats` workflow, see
[`contrib/run-ais-amd-gpu-test.sh`](contrib/run-ais-amd-gpu-test.sh) and
[`docs/rocm-ci.md`](../../docs/rocm-ci.md) (AIS on AMD GPU section).

**POSIX Backend:**
```bash
# POSIX with AIO (no ETCD needed for single instance)
./nixlbench --backend POSIX --filepath /mnt/storage/testdir --posix_api_type AIO

# POSIX with io_uring
./nixlbench --backend POSIX --filepath /mnt/storage/testdir --posix_api_type URING --storage_enable_direct
```

For a raw block device, pass the device path directly with `--filenames`.
Replace `/dev/nvmeXnY` with an **unmounted device dedicated to testing**.
NIXLBench overwrites data during setup even with `--op_type=READ`.
Ensure the device can accommodate `--total_buffer_size` (default 8 GiB).

```bash
device=/dev/nvmeXnY
test -b "$device" && ./nixlbench --backend POSIX --filenames="$device" \
    --posix_api_type AIO --storage_enable_direct
```

**GUSLI Backend (G3+ User Space Access Library):**

GUSLI provides direct user-space access to block storage devices, supporting local files, kernel block devices, and networked GUSLI servers.

**Note**: Direct I/O is automatically enabled when GUSLI backend is selected (no need to specify `--storage_enable_direct`).

```bash
# Basic GUSLI benchmark - single file device
./nixlbench --backend=GUSLI \
           --device_list="11:F:./store0.bin" \
           --num_initiator_dev=1 \
           --num_target_dev=1 \
           --op_type=WRITE

# NVMe device with custom security
./nixlbench --backend=GUSLI \
           --device_list="27:K:/dev/nvme0n1" \
           --gusli_device_security="sec=0x7" \
           --num_initiator_dev=1 \
           --num_target_dev=1 \
           --op_type=READ

# Multi-device configuration
./nixlbench --backend=GUSLI \
           --device_list="11:F:./store0.bin,14:K:/dev/zero,27:K:/dev/nvme0n1" \
           --gusli_device_security="sec=0x3,sec=0x71,sec=0x7" \
           --num_initiator_dev=3 \
           --num_target_dev=3 \
           --op_type=WRITE

# Networked GUSLI server (TCP)
./nixlbench --backend=GUSLI \
           --device_list="20:N:t192.168.1.100" \
           --gusli_device_security="sec=0x10" \
           --num_initiator_dev=1 \
           --num_target_dev=1 \
           --op_type=WRITE

# High concurrency with multiple threads
./nixlbench --backend=GUSLI \
           --device_list="27:K:/dev/nvme0n1" \
           --gusli_max_simultaneous_requests=128 \
           --num_threads=8 \
           --total_buffer_size=$((16*1024*1024*1024)) \
           --op_type=WRITE
```

**GUSLI Device Types:**
- `F`: File-backed storage (e.g., `11:F:./store0.bin`)
- `K`: Kernel block device (e.g., `27:K:/dev/nvme0n1`, `14:K:/dev/zero`)
- `N`: Networked GUSLI server with protocol prefix (e.g., `20:N:t192.168.1.100` for TCP, `21:N:u10.0.0.5` for UDP)

**GUSLI-Specific Parameters:**
- `--gusli_client_name`: Client identifier (default: "NIXLBench")
- `--gusli_max_simultaneous_requests`: Concurrent request limit (default: 32)
- `--gusli_device_security`: Comma-separated security flags per device (default: "sec=0x3" for each device)
- `--gusli_device_byte_offsets`: Comma-separated LBA offset in bytes per device (default: 1MB for each device)
- `--gusli_config_file`: Custom config file content override
- `--gusli_try_use_uring`: Try to use io_uring engine (default: false); can also be set via `--config_file` as `gusli_try_use_uring=true`

**Notes**:
- Number of devices in `--device_list` must match `--num_initiator_dev` and `--num_target_dev`
- Direct I/O is automatically enabled for GUSLI (no need to specify `--storage_enable_direct`)

**INFINIA Backend:**

INFINIA reads its settings from `RED_*` environment variables or from NIXL's common TOML configuration file pointed to by `NIXL_CONFIG_FILE`.

```bash
# Step 1: Create a NIXL TOML config file for the INFINIA plugin (nixl-infinia.toml)
cat > nixl-infinia.toml << EOF
RED_CLUSTER = "my_cluster"
RED_TENANT = "my_tenant"
RED_DATASET = "my_dataset"

[infinia]
sthreads = 8
num_buffers = 512
num_ring_entries = 512
EOF
export NIXL_CONFIG_FILE=$PWD/nixl-infinia.toml

# Step 2: Run basic INFINIA benchmark (no ETCD needed for single instance)
./nixlbench --backend INFINIA

# Step 3: Or use a nixlbench TOML config file
cat > nixlbench.toml << EOF
backend = "INFINIA"
initiator_seg_type = "DRAM"
target_seg_type = "DRAM"
total_buffer_size = 67108864
num_iter = 16
EOF

./nixlbench --config_file nixlbench.toml

# Command-line only approach
./nixlbench \
  --backend INFINIA \
  --initiator_seg_type DRAM \
  --target_seg_type DRAM \
  --num_iter 16
```

### Worker Types

**NVSHMEM Worker:**
```bash
# NVSHMEM (GPU-only, VRAM required)
./nixlbench --etcd_endpoints http://etcd-server:2379 --worker_type nvshmem --initiator_seg_type VRAM --target_seg_type VRAM
```

### WQS storage backend

WQS transfers complete objects between DRAM and a local wqsd. Build NIXL with
WQS enabled, then build nixlbench against that NIXL installation. The benchmark
uses NIXL APIs for object preparation and verification; it does not link directly
against the WQS SDK or use an external storage CLI. See the
[WQS backend prerequisites and mock SDK instructions](../../src/plugins/wqs/README.md).

```bash
# WRITE with read-back verification, sweeping object and batch sizes
./nixlbench --backend WQS --op_type WRITE --check_consistency \
  --use_hugepages \
  --wqs_unix_path /var/run/wds/wqs \
  --wqs_staging_pool_bytes 536870912 \
  --total_buffer_size 16777216 \
  --start_block_size 4096 --max_block_size 1048576 \
  --start_batch_size 1 --max_batch_size 8

# READ; objects are populated before timing starts
./nixlbench --backend WQS --op_type READ --check_consistency \
  --use_hugepages \
  --wqs_unix_path /var/run/wds/wqs \
  --wqs_staging_pool_bytes 536870912 \
  --total_buffer_size 16777216 \
  --start_block_size 4096 --max_block_size 1048576 \
  --start_batch_size 1 --max_batch_size 8 --enable_pt
```

| Option | Default | WQS backend parameter |
| --- | --- | --- |
| `--wqs_unix_path` | `/var/run/wds/wqs` | `unix_path` |
| `--wqs_staging_pool_bytes` | `1073741824` | `staging_pool_bytes` |
| `--wqs_max_inflight` | `64` | `max_inflight` |
| `--wqs_max_batch_entries` | `64` | `max_batch_entries` |
| `--wqs_payload_bytes` | `8192` | `payload_bytes` |
| `--wqs_key_prefix` | empty | `key_prefix` |
| `--use_hugepages` | `false` | `use_hugepages`; production WQS requires `true` |

The same option names can be set in the TOML configuration file. Parameters are
passed through NIXL's standard backend parameter map. No ETCD service is needed
for a standalone storage run. Use DRAM initiator buffers; VRAM and byte-aligned
partial-object randomization are unsupported. Block-aligned randomization,
multiple threads, pipelining, and prepared transfer lists are supported.

Each sweep entry gets fresh keys and exact object lengths. READ setup writes the
target pattern and resets the caller buffers before measurement. With
`--check_consistency`, WRITE results are read back after measurement. Object
preparation and verification are excluded from reported transfer timings.
Objects remain in WQS for storage eviction after their NIXL registrations are
released; use a benchmark-specific key prefix and account for this storage use.
The public mock SDK validates correctness only and does not measure WQS storage
performance.

The opt-in WQS integration tests require that mock SDK. Ordinary-memory cases
run without reserved hugepages; hugepage cases skip when the required pages are
unavailable. With a debug benchmark build and tests enabled, run:

```bash
NIXLBENCH_WQS_MOCK_TEST=1 meson test -C build-bench --suite nixlbench --print-errorlogs
```

### DAOS Backend

The timed transfers use the DAOS plugin's native asynchronous `libdfs` path. A dfuse mount is
used only to create input objects for READ tests, verify WRITE results, and remove benchmark
objects; it is not part of the measured data path. Set `NIXL_PLUGIN_DIR` to the directory that
contains `libplugin_DAOS.so` before running either test.

First run the focused real-cluster correctness test:

```bash
export NIXL_PLUGIN_DIR="$PWD/build-daos-tests/src/plugins/daos"
./build-daos-tests/test/unit/plugins/daos/nixl_daos_test \
  nixl_pool nixl_cont 1048576 32 10
```

Then run a verified write benchmark. This example uses four event queues and pins their progress
workers to CPUs 4 through 7:

```bash
./build-nixlbench/nixlbench \
  --backend DAOS \
  --daos_pool nixl_pool \
  --daos_container nixl_cont \
  --daos_mount_path /home/rladmin/daos/mnt \
  --op_type WRITE \
  --check_consistency \
  --max_block_size $((16 * 1024 * 1024)) \
  --start_block_size $((1 * 1024 * 1024)) \
  --num_threads 4 \
  --pipeline_depth 8 \
  --enable_pt \
  --num_iter 100 \
  --warmup_iter 10 \
  --daos_num_event_queues 4 \
  --daos_progress_cpu_affinity 4,5,6,7
```

For a READ benchmark, use the same command with `--op_type READ`. NIXLBench creates the source
objects through the supplied dfuse mount before starting the timed reads. A WRITE run without
`--check_consistency` may omit `--daos_mount_path`, but NIXLBench then cannot remove the generated
objects and prints their names so they can be cleaned up separately.

### S3 Object Storage Backend

For OBJ plugin benchmarking, ETCD is optional for single instances.

```bash
# Basic S3 benchmark using environment variables (no ETCD needed)
AWS_ACCESS_KEY_ID=<access_key> AWS_SECRET_ACCESS_KEY=<secret_key> AWS_DEFAULT_REGION=<region> \
./nixlbench --backend OBJ --obj_bucket_name <bucket_name>

# S3 benchmark using command line flags (no ETCD needed)
./nixlbench --backend OBJ \
  --obj_access_key <access_key> \
  --obj_secret_key <secret_key> \
  --obj_region <region> \
  --obj_bucket_name <bucket_name>

# S3 benchmark with ETCD coordination (if needed)
./nixlbench --etcd_endpoints http://etcd-server:2379 --backend OBJ --obj_bucket_name <bucket_name>
```

**Performance Considerations:**
Transfer times are higher than local storage, so consider reducing iterations:

```bash
./nixlbench --backend OBJ \
  --obj_bucket_name test-bucket \
  --warmup_iter 32 --num_iter 32 --large_blk_iter_ftr 2
```

**Testing Options:**
- Test read operations: `--op_type READ`
- Validate data consistency: `--check_consistency`

### Azure Blob Storage Backend
For AZURE_BLOB plugin benchmarking, ETCD is optional for single instances.
```bash
# Login using Azure CLI to access default azure credentials which is used by nixlbench and the backend
az login

# Azure Blob benchmark using command line flags (no ETCD needed)
./nixlbench --backend AZURE_BLOB \
  --azure_blob_account_url <account_url> \
  --azure_blob_container_name <container_name>
```

From the docker container, call the `az login` command prior to running `nixlbench`.
```bash
docker run -it \
   --gpus all \
   --network host nixlbench:latest \
   bash -c "az login && nixlbench --backend AZURE_BLOB --azure_blob_account_url <account_url> --azure_blob_container_name <container_name>"
```

**Running against Azurite:**

To run `nixlbench` against [Azurite](https://learn.microsoft.com/azure/storage/common/storage-use-azurite) for local testing,
first start the Azurite server:
```bash
docker run --rm -p 10000:10000 mcr.microsoft.com/azure-storage/azurite azurite-blob --blobHost 0.0.0.0 --skipApiVersionCheck
```
And create an Azure Storage container to use for benchmarking:
```bash
# In a separate terminal, create an Azure Storage container in the running azurite instance
az storage container create \
  --name <container_name> \
  --connection-string 'DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;'
```

Then run ``nixlbench`` with the following parameters:
```bash
./nixlbench --backend AZURE_BLOB \
   --azure_blob_connection_string 'DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;' \
   --azure_blob_container_name <container_name>
```

When running from the `nixlbench` docker container, you can omit use of the `az login` command prior to running `nixlbench`:
```bash
docker run -it \
   --gpus all \
   --network host nixlbench:latest \
   nixlbench \
   --backend AZURE_BLOB \
   --azure_blob_connection_string 'DefaultEndpointsProtocol=http;AccountName=devstoreaccount1;AccountKey=Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw==;BlobEndpoint=http://127.0.0.1:10000/devstoreaccount1;' \
   --azure_blob_container_name <container_name>
```


**Testing Options:**
- Test read operations: `--op_type READ`
- Validate data consistency: `--check_consistency`

## Troubleshooting

### Common Build Issues

#### CUDA Not Found
```bash
# Ensure CUDA is in PATH
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH

# Verify installation
nvcc --version
```

#### UCX Build Failures
```bash
# Install missing dependencies
# Only required if UCX cannot detect RDMA libraries correctly
sudo apt-get reinstall -y libibverbs-dev librdmacm-dev rdma-core

# Clean and rebuild
make clean && make -j$(nproc)
```

#### etcd-cpp-api Build Issues
```bash
# If cpprestsdk errors occur
sudo apt-get install -y libcpprest-dev

# If protobuf version conflicts
sudo apt-get install -y libprotobuf-dev protobuf-compiler

# If etcd server is not available for testing
sudo systemctl start etcd && sudo systemctl enable etcd
```

#### Python Environment Issues
```bash
# Reset virtual environment
rm -rf .venv
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install --upgrade pip setuptools wheel
```

#### Docker Build Failures
```bash
# Clear Docker cache
docker system prune -a

# Build with verbose output
docker build --progress=plain --no-cache ...
```

### Runtime Issues

#### Library Not Found Errors
```bash
# Update library cache
sudo ldconfig

# Check library paths
ldd /usr/local/nixlbench/bin/nixlbench
```

#### GPU Access Issues
```bash
# Verify GPU access
nvidia-smi

# Check GPU / NIC Topology
nvidia-smi topo -m
# GPU / NIC closest to each other have PIX/PXB as the value

# Check CUDA driver
cat /proc/driver/nvidia/version
```

#### GDS Compat Mode Hangs

When running the GDS backend in cuFile compatible mode (e.g. `CUFILE_FORCE_COMPAT_MODE=true`
for comparing GDS on/off), benchmarks with large batch sizes can hang indefinitely with
no output and no error:

```bash
# Completes fine up to batch 64, hangs forever at batch 128 with the default cufile.json
CUFILE_ALLOW_COMPAT_MODE=true CUFILE_FORCE_COMPAT_MODE=true \
nixlbench --backend GDS --initiator_seg_type VRAM --filepath /mnt/storage/testdir \
  --storage_enable_direct --start_batch_size 1 --max_batch_size 128
```

In compat mode every in-flight batch entry takes a CPU bounce buffer from the cuFile
POSIX pool (`posix_pool_slab_count`, default 64 buffers for the 1MiB slab class). When
the number of concurrent batch entries exceeds the pool size, `cuFileBatchIOSubmit`
blocks forever waiting for a free buffer. To confirm, set `"logging": {"level": "DEBUG"}`
in cufile.json and look for:

```
Waiting for free buffer pool_is_full: 0 gpuid: 0 available slots 0 wait 1
```

Fix: increase the slab count for the slab class matching your block size so it covers
the maximum number of concurrent batch entries, e.g. in cufile.json:

```json
"properties": {
    "posix_pool_slab_size_kb": [4, 1024, 16384],
    "posix_pool_slab_count": [128, 256, 64]
}
```

See the [GDS plugin README](../../src/plugins/cuda_gds/README.md#cufilejson-configuration)
for the full recommended compat mode configuration.

#### Network Backend Issues
```bash
# List available devices
ibv_devices  # For RDMA devices
ibv_devinfo -v # Detailed Info on all RDMA devices

ip link show  # For Ethernet devices

# Test UCX
ucx_info -d  # List UCX devices

export UCX_LOG_LEVEL=DEBUG # Verbose UCX logging (process-wide, no NIXL_UCX_ form)

export NIXL_UCX_PROTO_INFO=y # See transport used by UCX

export NIXL_UCX_TLS=rc,cuda_copy # Restrict NIXL's UCX transports without affecting MPI/UCC
```

#### ETCD Cleanup
```bash
# If a nixlbench instance failed you need to cleanup the etcd instance before starting nixlbench again
ETCDCTL_API=3 etcdctl del "xferbench" --prefix=true
```

### Performance Tuning

#### CPU Affinity
```bash
# Bind to specific cores
taskset -c 0-7 nixlbench ...

# Use numactl for NUMA systems
numactl --cpunodebind=0 --membind=0 nixlbench ...
```

#### Network Tuning
```bash
# Increase buffer sizes
echo 'net.core.rmem_max = 134217728' | sudo tee -a /etc/sysctl.conf
echo 'net.core.wmem_max = 134217728' | sudo tee -a /etc/sysctl.conf
sudo sysctl -p
```

## Support and Resources

- **Documentation**: https://github.com/ai-dynamo/nixl/tree/main/benchmark/nixlbench
- **Issues**: https://github.com/ai-dynamo/nixl/issues
- **NVIDIA Developer Forums**: https://forums.developer.nvidia.com/
- **UCX Documentation**: https://openucx.readthedocs.io/

---

*This guide covers NIXLBench build and usage procedures as of 2025. For the latest updates, please refer to the official repository.*

### DOCA_MEMOS working-set size

By default, DOCA_MEMOS registers only `max_batch_size` keys per thread/device.
Increasing `total_buffer_size` alone does not increase the number of stored keys.
Set `--memos_keys_per_thread=2048` to vary the storage working set independently
of batch size.

With eight threads, a fixed batch size of 32, and 512 KiB values, this registers
16,384 distinct keys and exercises an 8 GiB working set. Set
`--total_buffer_size=8589934592` so each worker has sufficient local buffer space.
For other block sizes, choose a key count that is a multiple of the batch size;
for an approximately 8 GiB total working set with eight threads, use
`floor(1 GiB / block_size / batch_size) * batch_size` keys per thread.

The benchmark prepares one transfer request per batch of keys and cycles through
those requests in order at `pipeline_depth=1`. With `--pipeline_depth=N`, each
worker keeps up to N batches in flight, replacing each completed batch independently
and selecting a free bank from the pool. Banks still in flight are never reused.
The last batches drain before returning; iteration counts and existing statistics
retain their usual meaning. This is batch-level replenishment, not FIO's
per-I/O replenishment: batch size 32 with depth 2 allows up to 64 operations per
worker (512 across eight workers). READ prepopulation and its retrieval-success
check visit every key before warmup and measurement. Each phase starts at the first
batch; a short measurement may visit only part of the pool. The retrieval check
is not a data-integrity checksum. Request preparation is still included in the
existing execution-loop timing; larger pools create more request handles.

The option accepts integers from 0 through 1,000,000. Zero selects the default key count. It requires the
NIXL worker, DOCA_MEMOS READ or WRITE, DRAM, one device per side, SG/pairwise mode,
a positive `pipeline_depth` no larger than `keys_per_thread / batch_size`, and a
fixed batch size. Request recreation, memory reregistration, QUERY, and location
randomization are unsupported and rejected.
By default, the full pool must fit in each thread's buffer at `max_block_size`.
Set `--memos_reuse_local=true` with the key-pool option to use only
`batch_size * pipeline_depth` local value buffers per worker. For example,
8,192 keys per worker, eight workers, batch 32 and depth 2 with 512 KiB values
need 256 MiB of local buffers, while the remote working set remains 32 GiB.
Use `--total_buffer_size=268435456` for that configuration. Reuse defaults to
off and requires the key-pool mode.

Reuse requires the number of key banks to be divisible by pipeline depth.
Each lane keeps its local buffers until completion and advances through its
own key banks. Fixed per-lane iteration budgets ensure prepopulation and the
retrieval check visit every key despite out-of-order completions. At the end
of a phase, a fast lane may drain before a slower lane finishes its budget.
Native iteration counts, timing and statistics are unchanged.

Each local region must hold at least `max_block_size * batch_size * pipeline_depth`
bytes. Extra bytes, including hugepage allocation padding, are left unused:
address wrapping uses exactly `block_size * batch_size * pipeline_depth` bytes
for the current value size. Values such as 508 and 1020 KiB retain their exact
sizes; they are not rounded to 512 or 1024 KiB. Larger buffers and block-size
sweeps use the same logical slot mapping.

Random 128-bit object keys remain independent across threads and runs.

### Timed steady-state MEMOS measurements

Use `--warmup_seconds=1 --duration_seconds=30` with the host MEMOS key-pool
path to replace the iteration-based warmup and measurement with a continuous
pipeline. Both flags accept whole seconds from 0 through 86,400. Duration 0
retains the existing iteration mode; positive timed warmup requires positive
duration. To return to the default transfer path, omit the two timing flags and
the key-pool and reuse flags, or set `--duration_seconds=0`, `--warmup_seconds=0`,
`--memos_keys_per_thread=0`, and `--memos_reuse_local=false`. The first
implementation supports one process, host NIXL/DOCA_MEMOS,
DRAM, SG/pairwise, a fixed batch, one device per side, and the key-pool option.
Unsupported worker/backend/device/multi-process combinations are rejected.

Key prepopulation and the retrieval-success check still traverse the entire
key pool using iteration counts. Each worker then prepares its requests before
a common process-wide monotonic start. All workers use the same warmup and
measurement deadlines. Warmup flows directly into measurement without a drain,
request recreation, or equal iteration quotas: faster lanes may complete more
batches. `num_iter`, `warmup_iter`, and `large_blk_iter_ftr` do not determine the
duration-mode measurement budget.

Throughput counts batches whose successful completions are **observed** within
`[measurement_start, measurement_end)`, including warmup-issued batches that
complete inside the measurement window. Workers stop accepting new dispatches
when their dispatch check reaches the deadline, then drain outstanding requests.
A worker descheduled between that check and posting can post an accepted request
after the deadline. Later completions count only as drain work;
their bytes and drain/cleanup time are excluded from steady-state throughput.
If requests are still outstanding 10 seconds after the measurement window, the
run fails and hands those requests to the bounded cleanup path.
Transfer latency samples require an in-window dispatch check and an in-window
completion observation. Post latency samples require an in-window dispatch check
and a return from the posting call before the deadline. The transfer may complete
during drain and still contribute a post latency sample. Request preparation is
outside the window and is displayed as `n/a`. Post and transfer latency also
display `n/a` when their respective sample sets are empty.
Native `Avg Lat.` remains amortized worker time per I/O, not hardware queue
latency. Completions are timed at polling observation, not by device timestamps.

The `STEADY_STATE` record reports actual measured batches, I/Os and bytes,
window timestamps, warmup and drain completions, drain time, issued/completed
counts, worker coverage, and the sum of per-worker API batch peaks. That peak
is not an NVMe hardware queue-depth measurement. Duration mode bounds latency sample storage with
`--duration_latency_samples=65536` (per worker, separately for post and transfer
latencies; valid range 1–1,000,000). Storage and pipeline bookkeeping are
allocated and touched before the common timer starts. Every in-window
completion still counts toward throughput, even after the latency sample limit
is reached. Means and percentiles pool the first N eligible samples from each
worker; they are not a weighted or uniform sample of a longer complete window.
The `latency_samples`, `post_samples`, `latency_sample_limit`, and
`latency_samples_truncated` fields disclose this policy and any truncation.
`post_eligible_batches`, `post_samples_truncated`, and
`transfer_samples_truncated` distinguish the two latency sample streams.
Increase the limit when a longer/high-rate run needs more latency samples.
No result is emitted if the window has no completions or its worker/window/
counter accounting is inconsistent. MEMOS prepopulation also rejects an OpenMP
team smaller than requested, preventing a partial key-pool check from being
reported as complete. On exit from the transfer loop, cleanup allows up to
10 seconds for request release. If release is refused, the benchmark exits
before deregistering or freeing the buffers.
