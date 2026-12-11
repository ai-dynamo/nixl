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

ARG BASE_IMAGE="nvcr.io/nvidia/cuda-dl-base"
ARG BASE_IMAGE_TAG="26.11-cuda13.5-devel-ubuntu24.04"
# Defaults to scratch (SW-only); pass WEBRTC_IMAGE=<tag> when building with
# GPUDirect-TCPXO hardware support (ENABLE_GPUDIRECT_TCPXO_HW=true).
ARG WEBRTC_IMAGE="scratch"

# libcuobjclient dev files: the cuda-dl-base devel images ship the runtime but
# not libcuobjclient-dev, so the OBJ plugin silently loses cuObject RDMA
# acceleration. Keep pinned to the same release as BASE_IMAGE_TAG.
ARG CUOBJ_DEV_IMAGE="nvcr.io/nvidia/cuda-dl-base:26.11-cuda13.5-inference-devel-ubuntu24.04"

# UCX argument is either "upstream" (default installed in base image) or "custom" (build from source)
ARG UCX="upstream"
# UCX source for UCX=custom: cloned at UCX_REF unless build.sh --ucx passes a local tree.
ARG UCX_REPO="https://github.com/openucx/ucx.git"
ARG UCX_REF="v1.24.x"
# When overridden to a registry image, the UCX stages start from that pre-built deps
# image instead of building nixlbench_base here (CI caching). Default builds it here.
ARG nixlbench_base=nixlbench_base
ARG DEFAULT_PYTHON_VERSION="3.12"
ARG WGET_RETRY_OPTS="--tries=10 --waitretry=15 --retry-connrefused --retry-on-http-error=429,500,502,503,504 --no-http-keep-alive --timeout=30 --read-timeout=60"

FROM ${CUOBJ_DEV_IMAGE} AS cuobj_dev
RUN set -e; \
    T="$(echo "$(readlink -f /usr/local/cuda)"/targets/*-linux)"; \
    mkdir -p /cuobj/include /cuobj/lib /cuobj/pkgconfig; \
    cp -a "$T"/include/cuobj*.h /cuobj/include/; \
    cp -a "$T"/lib/libcuobjclient.so /cuobj/lib/; \
    cp -a /usr/lib/pkgconfig/cuobjclient-*.pc /cuobj/pkgconfig/; \
    basename "$(ls "$T"/lib/libcuobjclient.so.1.*)" > /cuobj/soname

# Define webrtc stage to allow copying pre-built WebRTC binaries
FROM ${WEBRTC_IMAGE} AS webrtc
# --- Stage 1: Common OS setup ---
FROM ${BASE_IMAGE}:${BASE_IMAGE_TAG} AS os_setup_stage

# Install them only when the base has a matching runtime and no dev files of
# its own, so bases that are already correct or have no cuObject are untouched.
COPY --from=cuobj_dev /cuobj /tmp/cuobj
RUN set -e; \
    CUDA_DIR="$(readlink -f /usr/local/cuda)"; \
    T="$(echo "$CUDA_DIR"/targets/*-linux)"; \
    have="$(basename "$(ls "$T"/lib/libcuobjclient.so.1.* 2>/dev/null | head -1)" 2>/dev/null)"; \
    want="$(cat /tmp/cuobj/soname)"; \
    if [ -e "$T/include/cuobjclient.h" ]; then \
        echo "cuObject: dev files already present, leaving base untouched"; \
    elif [ -z "$have" ]; then \
        echo "cuObject: no runtime in base, skipping dev files"; \
    elif [ "$have" != "$want" ]; then \
        echo "cuObject: base runtime $have != dev files $want, skipping"; \
    else \
        cp -a /tmp/cuobj/include/*.h "$T/include/"; \
        cp -a /tmp/cuobj/lib/libcuobjclient.so "$T/lib/"; \
        PC="$(ls /tmp/cuobj/pkgconfig/cuobjclient-*.pc | head -1)"; \
        mkdir -p /usr/lib/pkgconfig; \
        sed "s|^cudaroot=.*|cudaroot=$CUDA_DIR|" "$PC" > "/usr/lib/pkgconfig/$(basename "$PC")"; \
        echo "cuObject: installed dev files for $want"; \
    fi; \
    rm -rf /tmp/cuobj

# Re-declare for use in this stage
ARG ARCH="x86_64"
ARG DEFAULT_PYTHON_VERSION
ARG APT_MIRROR=""
ARG WGET_RETRY_OPTS

# Optional apt mirror override, e.g. for CI environments with an internal
# Ubuntu mirror. Empty (default) keeps the public archive/ports.ubuntu.com.
RUN if [ -n "$APT_MIRROR" ]; then \
        . /etc/os-release && \
        printf '%s\n' \
            'Types: deb' \
            "URIs: $APT_MIRROR" \
            "Suites: $VERSION_CODENAME $VERSION_CODENAME-updates $VERSION_CODENAME-backports $VERSION_CODENAME-security" \
            'Components: main restricted universe multiverse' \
            'Trusted: yes' > /etc/apt/sources.list.d/ubuntu.sources && \
        grep -rlE 'archive\.ubuntu\.com|security\.ubuntu\.com|ports\.ubuntu\.com' /etc/apt/sources.list /etc/apt/sources.list.d/ 2>/dev/null | xargs -r rm -f; \
    fi

RUN apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get -y install \
    ninja-build \
    pybind11-dev \
    libclang-dev \
    cmake \
    libgflags-dev \
    libaio-dev \
    libcpprest-dev \
    etcd-server \
    etcd-client \
    autotools-dev \
    automake \
    libtool \
    libz-dev \
    flex \
    libgtest-dev \
    hwloc \
    libhwloc-dev \
    build-essential \
    libevent-dev \
    redis-tools

# Add DOCA repo + upgrade always so the RDMA reinstall below resolves MLNX/DOCA versions.
# Skip only the DOCA SDK install when the base image already ships it.
# contrib/doca.env in the NIXL tree pins the DOCA release.
COPY --from=nixl contrib/doca.env /tmp/doca.env
RUN . /tmp/doca.env && \
    ARCH_SUFFIX=$(if [ "${ARCH}" = "aarch64" ]; then echo "arm64"; else echo "amd64"; fi) && \
    MELLANOX_OS="$(. /etc/lsb-release; echo ${DISTRIB_ID}${DISTRIB_RELEASE} | tr A-Z a-z | tr -d .)" && \
    wget ${WGET_RETRY_OPTS} --no-verbose https://www.mellanox.com/downloads/DOCA/DOCA_v${DOCA_RELEASE}/host/doca-host_${DOCA_RELEASE}-${DOCA_HOST_BUILD}-${MELLANOX_OS}_${ARCH_SUFFIX}.deb -O doca-host.deb && \
    dpkg -i doca-host.deb && \
    apt-get update && \
    apt-get upgrade -y && \
    if dpkg -s doca-sdk-gpunetio >/dev/null 2>&1; then \
        echo "DOCA SDK already installed in base image, skipping SDK install"; \
    else \
        apt-get install -y --no-install-recommends doca-sdk-gpunetio libdoca-sdk-gpunetio-dev libdoca-sdk-verbs-dev libdoca-sdk-telemetry-exporter-dev collectx-clxapidev; \
    fi

# Reinstall RDMA build deps (libfabric --enable-efa needs libibverbs-dev), required even when
# DOCA is from the base image. --reinstall because apt skips equal versions.
RUN DEBIAN_FRONTEND=noninteractive apt-get -y install \
    --reinstall libibverbs-dev rdma-core ibverbs-utils libibumad-dev \
    libnuma-dev librdmacm-dev ibverbs-providers

# Install AWS CLI
RUN curl -fL --retry 9 --retry-delay 5 --retry-connrefused --connect-timeout 30 "https://awscli.amazonaws.com/awscli-exe-linux-${ARCH}.zip" -o "awscliv2.zip" && \
    unzip awscliv2.zip && ./aws/install && rm -rf awscliv2.zip aws

# Install Azure CLI
RUN curl -sL https://aka.ms/InstallAzureCLIDeb | bash

# --- Stage 2: Dependencies (CI caches this stage as a pre-built image) ---
FROM os_setup_stage AS nixlbench_base
# Re-declare ARGs needed in this stage
ARG ARCH="x86_64"
ARG DEFAULT_PYTHON_VERSION
ARG WHL_PYTHON_VERSIONS="3.12"
ARG WHL_PLATFORM="manylinux_2_39_$ARCH"
# GLIDE RDMA requires libfabric API 2.4 or a later 2.x at runtime.
ARG LIBFABRIC_VERSION="v2.7.0"
ARG WGET_RETRY_OPTS
ARG NPROC
ARG ABSL_TAG="20260526.0"
ARG GRPC_TAG="v1.85.0"
ARG HIREDIS_VERSION="1.4.0"
ARG WQS_MOCK_REF="9c7b464a8e2c0ba9f333846cb57b578cad9294b8"
ARG WQS_SDK_DIR=""
ARG ENABLE_GPUDIRECT_TCPXO_HW="false"
ARG RXDM_DXS_INSTALL_PATH="/usr/local/lib"
ARG FASTRAK_RXDM_URI=""
ARG DXS_CLIENT_URI=""

WORKDIR /workspace

# CI supplies a github.com credential as the optional "ghconfig" build secret;
# without it these clones stay anonymous. RUN --mount needs BuildKit or podman.
ARG GIT_TERMINAL_PROMPT=0

# Build Abseil from source (required for absl/log).
RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone https://github.com/abseil/abseil-cpp.git && \
    cd abseil-cpp && \
    git fetch --depth 1 origin ${ABSL_TAG} && \
    git checkout ${ABSL_TAG} && \
    mkdir -p build && cd build && \
    cmake .. \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_STANDARD=20 \
        -DBUILD_SHARED_LIBS=ON \
        -DABSL_PROPAGATE_CXX_STD=ON \
        -DABSL_ENABLE_INSTALL=ON && \
    make -j${NPROC:-$(nproc)} && \
    make install && \
    ldconfig

# Build gRPC from source against /usr/local Abseil.
RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone --recurse-submodules -b ${GRPC_TAG} --depth 1 --shallow-submodules https://github.com/grpc/grpc && \
    cd grpc && \
    mkdir -p cmake/build && \
    cd cmake/build && \
    export CMAKE_PREFIX_PATH="/usr/local${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}" && \
    export PKG_CONFIG_PATH="/usr/local/lib/pkgconfig:/usr/local/lib/${ARCH}-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" && \
    cmake ../.. \
        -DgRPC_INSTALL=ON \
        -DgRPC_BUILD_TESTS=OFF \
        -DBUILD_SHARED_LIBS=ON \
        -DCMAKE_CXX_STANDARD=20 \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DCMAKE_PREFIX_PATH=/usr/local \
        -Dabsl_DIR=/usr/local/lib/cmake/absl \
        -DgRPC_SSL_PROVIDER=package \
        -DgRPC_ABSL_PROVIDER=package \
        -DgRPC_PROTOBUF_PROVIDER=module \
        -DgRPC_ZLIB_PROVIDER=package && \
    make -j${NPROC:-$(nproc)} && \
    make install && \
    ldconfig

# Build libfabric from source
RUN wget ${WGET_RETRY_OPTS} \
    "https://github.com/ofiwg/libfabric/releases/download/${LIBFABRIC_VERSION}/libfabric-${LIBFABRIC_VERSION#v}.tar.bz2" -O libfabric.tar.bz2 && \
    tar xjf libfabric.tar.bz2 && rm libfabric.tar.bz2 && \
    cd libfabric-* && \
    ./autogen.sh && \
    ./configure --prefix=/usr/local \
                --disable-verbs \
                --disable-psm3 \
                --disable-opx \
                --disable-usnic \
                --disable-rstream \
                --enable-efa \
                --with-cuda=/usr/local/cuda \
                --enable-cuda-dlopen \
                --with-gdrcopy \
                --enable-gdrcopy-dlopen && \
    make -j${NPROC:-$(nproc)} && \
    make install && \
    ldconfig

ARG BAZELISK_VERSION="v1.28.1"
ARG BAZELISK_SHA256="22e7d3a188699982f661cf4687137ee52d1f24fec1ec893d91a6c4d791a75de8"

COPY --from=webrtc / /usr/local/webrtc/

COPY --from=nixl contrib/gcp-rxdm-dxs/prepare_source.sh contrib/gcp-rxdm-dxs/build_rxdm.sh /workspace/contrib/gcp-rxdm-dxs/
COPY --from=nixl contrib/gcp-rxdm-dxs/tcpxo_rxdm_module.bazel \
     contrib/gcp-rxdm-dxs/rxdm.patch \
     /tmp/gcp-rxdm-dxs/
# Use POSIX positional parameters instead of bash arrays for /bin/sh (dash) compatibility.
RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig if [ "$ENABLE_GPUDIRECT_TCPXO_HW" = "true" ]; then \
        wget ${WGET_RETRY_OPTS} -O /usr/local/bin/bazel \
            "https://github.com/bazelbuild/bazelisk/releases/download/${BAZELISK_VERSION}/bazelisk-linux-amd64" && \
        echo "${BAZELISK_SHA256}  /usr/local/bin/bazel" | sha256sum -c - && \
        chmod +x /usr/local/bin/bazel && \
        set -- -o /workspace/gcp-rxdm-dxs -f /tmp/gcp-rxdm-dxs -s /workspace/contrib/gcp-rxdm-dxs -a "$ABSL_TAG" && \
        if [ -n "$FASTRAK_RXDM_URI" ]; then set -- "$@" -r "$FASTRAK_RXDM_URI"; fi && \
        if [ -n "$DXS_CLIENT_URI" ]; then set -- "$@" -d "$DXS_CLIENT_URI"; fi && \
        /workspace/contrib/gcp-rxdm-dxs/prepare_source.sh "$@" && \
        /workspace/gcp-rxdm-dxs/build_rxdm.sh -d "$RXDM_DXS_INSTALL_PATH" -j "${NPROC:-$(nproc)}"; \
    fi && \
    rm -rf /tmp/gcp-rxdm-dxs

ENV PKG_CONFIG_PATH=/usr/local/lib/pkgconfig:$PKG_CONFIG_PATH

RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone --depth 1 https://github.com/etcd-cpp-apiv3/etcd-cpp-apiv3.git && \
    cd etcd-cpp-apiv3 && \
    sed -i '/^find_dependency(cpprestsdk)$/d' etcd-cpp-api-config.in.cmake && \
    sed -i 's/find_dependency(Protobuf)/find_dependency(Protobuf CONFIG)/' etcd-cpp-api-config.in.cmake && \
    mkdir build && cd build && \
    cmake .. -DBUILD_ETCD_CORE_ONLY=ON -DCMAKE_BUILD_TYPE=Release -DETCD_CMAKE_CXX_STANDARD=20 -DCMAKE_CXX_STANDARD=20 -DCMAKE_PREFIX_PATH=/usr/local && \
    make -j${NPROC:-$(nproc)} && make install

# Build hiredis from source via cmake (make is avoided: LIBRARY_PATH set by the CUDA base image
# contaminates the Makefile's pkgconfig install path).
RUN wget -q ${WGET_RETRY_OPTS} "https://github.com/redis/hiredis/archive/refs/tags/v${HIREDIS_VERSION}.tar.gz" \
        -O "/tmp/hiredis-${HIREDIS_VERSION}.tar.gz" && \
    tar -xzf "/tmp/hiredis-${HIREDIS_VERSION}.tar.gz" -C /tmp && \
    mkdir -p "/tmp/hiredis-${HIREDIS_VERSION}/build" && \
    cd "/tmp/hiredis-${HIREDIS_VERSION}/build" && \
    cmake .. \
        -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DCMAKE_INSTALL_LIBDIR=lib \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS=ON && \
    make -j"${NPROC:-$(nproc)}" && \
    make install && \
    ldconfig && \
    PKG_CONFIG_PATH=/usr/local/lib/pkgconfig pkg-config --atleast-version=1.0.1 hiredis && \
    rm -rf "/tmp/hiredis-${HIREDIS_VERSION}" "/tmp/hiredis-${HIREDIS_VERSION}.tar.gz"

# Fallback WQS SDK: build the WQS mock (in-process libwqs_store.so + shared_client.h) so the WQS plugin
# builds and its tests run without a WQS cluster. Skipped when a real SDK is supplied via WQS_SDK_DIR,
# which then takes priority. Installed to /usr/local, where meson finds it without extra options.
RUN if [ -z "${WQS_SDK_DIR}" ]; then \
        wget -q ${WGET_RETRY_OPTS} "https://github.com/expontech/wqs_mock/archive/${WQS_MOCK_REF}.tar.gz" \
            -O "/tmp/wqs_mock-${WQS_MOCK_REF}.tar.gz" && \
        tar -xzf "/tmp/wqs_mock-${WQS_MOCK_REF}.tar.gz" -C /tmp && \
        cd "/tmp/wqs_mock-${WQS_MOCK_REF}" && \
        cmake -S . -B build \
            -DCMAKE_INSTALL_PREFIX=/usr/local \
            -DCMAKE_INSTALL_LIBDIR=lib \
            -DCMAKE_BUILD_TYPE=Release \
            -DWQS_MOCK_BUILD_LEGACY=OFF && \
        cmake --build build -j"${NPROC:-$(nproc)}" && \
        ctest --test-dir build --output-on-failure && \
        cmake --install build && \
        ldconfig && \
        rm -rf "/tmp/wqs_mock-${WQS_MOCK_REF}" "/tmp/wqs_mock-${WQS_MOCK_REF}.tar.gz"; \
    fi

# Install AWS SDK C++ dependencies and build
RUN apt-get update && apt-get install -y libcurl4-openssl-dev libssl-dev uuid-dev zlib1g-dev hwloc libhwloc-dev

RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone --recurse-submodules --depth 1 --shallow-submodules https://github.com/aws/aws-sdk-cpp.git --branch 1.11.760 && \
    mkdir sdk_build && \
    cd sdk_build && \
    cmake ../aws-sdk-cpp/ -DCMAKE_BUILD_TYPE=Release -DBUILD_ONLY="s3;s3-crt" -DENABLE_TESTING=OFF -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_CXX_STANDARD=20 && \
    make -j${NPROC:-$(nproc)} && \
    make install

# Install install Azure SDK for C++ dependencies and build
RUN apt-get update && apt-get install -y libxml2-dev
RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone --depth 1 https://github.com/Azure/azure-sdk-for-cpp.git --branch azure-storage-blobs_12.15.0 && \
    cd azure-sdk-for-cpp/ && \
    mkdir build && cd build && \
    AZURE_SDK_DISABLE_AUTO_VCPKG=1 cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX=/usr/local -DDISABLE_AMQP=ON -DDISABLE_AZURE_CORE_OPENTELEMETRY=ON -DCMAKE_CXX_STANDARD=20 && \
    cmake --build . --parallel ${NPROC:-$(nproc)} --target azure-storage-blobs azure-identity && \
    cmake --install sdk/core && \
    cmake --install sdk/storage/azure-storage-common && \
    cmake --install sdk/storage/azure-storage-blobs && \
    cmake --install sdk/identity

RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone https://github.com/nvidia/gusli.git && \
    cd gusli && \
    make all BUILD_RELEASE=1 BUILD_FOR_UNITEST=0 VERBOSE=1 ALLOW_USE_URING=1 CXX="g++ -std=c++20" && \
    cd ..

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    RUST_VERSION=1.95.0 \
    RUSTARCH=${ARCH}-unknown-linux-gnu

RUN wget ${WGET_RETRY_OPTS} \
    "https://static.rust-lang.org/rustup/archive/1.28.1/${RUSTARCH}/rustup-init" \
    "https://static.rust-lang.org/rustup/archive/1.28.1/${RUSTARCH}/rustup-init.sha256" && \
    sha256sum -c rustup-init.sha256 && \
    chmod +x rustup-init && \
    ./rustup-init -y --no-modify-path --profile minimal --default-toolchain $RUST_VERSION --default-host ${RUSTARCH} && \
    rm rustup-init* && \
    chmod -R a+w $RUSTUP_HOME $CARGO_HOME

ARG GLIDE_VERSION="v2.6.0"
ENV GLIDE_PATH=/opt/glide
RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig \
    git clone --depth 1 --branch "${GLIDE_VERSION}" https://github.com/valkey-io/valkey-glide.git /tmp/valkey-glide && \
    cd /tmp/valkey-glide/ffi && \
    cargo build --locked --release --features rdma -j"${NPROC:-$(nproc)}" && \
    cargo install --locked cbindgen@0.29.4 && \
    mkdir -p "$GLIDE_PATH/lib" "$GLIDE_PATH/include" "$GLIDE_PATH/proto" && \
    cp target/release/libglide_ffi.a "$GLIDE_PATH/lib/" && \
    cbindgen --config cbindgen.toml --crate glide-ffi --lang c --output "$GLIDE_PATH/include/glide_ffi.h" && \
    cp ../glide-core/src/protobuf/connection_request.proto "$GLIDE_PATH/proto/" && \
    cd / && rm -rf /tmp/valkey-glide

ENV LD_LIBRARY_PATH=/usr/local/lib:$LD_LIBRARY_PATH

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Keep uv's cache in /workspace, not /root (some hosts mount $HOME over /root).
ENV UV_CACHE_DIR=/workspace/.cache/uv
RUN mkdir -p $UV_CACHE_DIR
# Disable build isolation, i.e. uv should not create a new virtual environment for
# building wheels.
ENV UV_NO_BUILD_ISOLATION=1
# Disable syncing, i.e. uv will not download packages outside uv pip commands.
ENV UV_NO_SYNC=1
# Allow installs into PEP 668 externally-managed system Python.
ENV UV_BREAK_SYSTEM_PACKAGES=1
# All uv pip commands target the system interpreter.
ENV UV_PYTHON=python${DEFAULT_PYTHON_VERSION}
# Build tools into system Python (no venv).
RUN uv pip install --system --upgrade \
    meson meson-python pybind11 patchelf pyYAML click tabulate auditwheel tomlkit
# Use system torch if present (>=2.7), else install it from the cu134 index: torch
# built with older CUDA makes the driver re-finalize its sm_100 kernels for sm_103
# (GB300/B300) on first use in every process, costing seconds (pytorch/pytorch#202323).
# cu134 has no Python 3.10 torch, so Python 3.10 uses cu130.
RUN if TORCH_CHECK_ERR=$(/usr/bin/python${DEFAULT_PYTHON_VERSION} -c "import torch; v=torch.__version__.split('.')[:2]; assert (int(v[0]),int(v[1])) >= (2,7)" 2>&1); then \
        echo "Using PyTorch from system site-packages"; \
    else \
        echo "System torch check failed: ${TORCH_CHECK_ERR}" >&2; \
        if [ "${DEFAULT_PYTHON_VERSION}" = "3.10" ]; then \
            torch_index=cu130; \
        else \
            torch_index=cu134; \
        fi && \
        export UV_INDEX="https://download.pytorch.org/whl/${torch_index}" && \
        uv pip install --system torch torchvision torchaudio; \
    fi
# setuptools for PEP 639 license metadata
RUN uv pip install --system --upgrade 'setuptools>=80.9.0'

# --- UCX source: a "ucx" build context (build.sh --ucx) replaces this stage ---
FROM $nixlbench_base AS ucx_clone
ARG UCX_REPO
ARG UCX_REF
ARG GIT_TERMINAL_PROMPT=0
RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone "$UCX_REPO" /ucx && \
    git -C /ucx checkout "$UCX_REF"

FROM scratch AS ucx
COPY --from=ucx_clone /ucx /

# --- Stage 3a: Represents using UCX from the base image ---
FROM $nixlbench_base AS ucx_upstream_image
RUN echo "INFO: Using UCX from base image (UCX=${UCX})."

# --- Stage 3b: Represents building UCX from source ---
FROM $nixlbench_base AS ucx_custom_image
ARG BUILD_TYPE="release"
ARG NPROC
RUN mkdir -p /workspace/ucx
COPY --from=ucx . /workspace/ucx

RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig echo "INFO: Starting custom UCX build..." && \
    apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        --reinstall autoconf automake libtool pkg-config make g++ \
        libnuma-dev librdmacm-dev ibverbs-providers libibverbs-dev rdma-core \
        ibverbs-utils libibumad-dev && \
    echo "INFO: Removing pre-existing UCX installations..." && \
    rm -rf /usr/lib/ucx /opt/hpcx/ucx && \
    cd /workspace/ucx && \
    ./autogen.sh && \
    # autogen.sh only warns if the gpunetio submodule fetch fails; gda then fails in make
    if [ -d external/gpunetio ] && [ -z "$(ls -A external/gpunetio)" ]; then \
        echo "ERROR: UCX submodule external/gpunetio could not be fetched (needed by the gda module)" >&2; \
        exit 1; \
    fi && \
    echo "INFO: Building UCX..." && \
    ./contrib/configure-release --with-cuda=/usr/local/cuda \
                                $(if [ "$BUILD_TYPE" = "debug" ]; then echo "--enable-debug"; fi) \
                                --enable-mt \
                                --without-gdrcopy \
                                --without-go && \
    make -j${NPROC:-$(nproc)} && \
    make install && \
    ldconfig && \
    cd / && \
    echo "INFO: Finished building and installing UCX."

# --- Stage 4: UCX Image Selection ---
# This stage selects the correct UCX image based on the UCX argument
FROM ucx_${UCX}_image AS ucx_image

# --- Stage 5: NIXL + nixlbench ---
# Re-declare ARGs needed in this final stage
ARG ARCH="x86_64"
ARG BUILD_TYPE="release"
ARG NPROC
ARG WQS_SDK_DIR=""
ARG GIT_TERMINAL_PROMPT=0

COPY --from=nixl . /workspace/nixl
COPY --from=nixlbench . /workspace/nixlbench

WORKDIR /workspace/nixl

# Optional real WQS SDK staged in the NIXL source tree (--nixl), with include/ and lib/ subdirectories,
# given relative to it via WQS_SDK_DIR (declared with the other ARGs above). When set, it is used instead of
# the mock built above, which meson would otherwise auto-detect in /usr/local.
RUN if [ -n "$WQS_SDK_DIR" ]; then \
        test -f "$WQS_SDK_DIR/include/shared_client.h" && \
        test -f "$WQS_SDK_DIR/lib/libwqs_store.so" && \
        mkdir -p /opt/wqs && \
        cp -a "$WQS_SDK_DIR/include" "$WQS_SDK_DIR/lib" /opt/wqs/ && \
        printf '%s\n' /opt/wqs/lib > /etc/ld.so.conf.d/wqs.conf && \
        ldconfig; \
    fi

# meson setup clones the taskflow and prometheus-cpp [wrap-git] subprojects from github.com.
RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig rm -rf build && \
    mkdir build && \
    WQS_FLAGS="" && \
    if [ -n "$WQS_SDK_DIR" ]; then \
        WQS_FLAGS="-Dwqs_inc_path=/opt/wqs/include -Dwqs_lib_path=/opt/wqs/lib"; \
    fi && \
    meson setup build -Dglide_path="$GLIDE_PATH" --prefix=/usr/local/nixl --buildtype=$BUILD_TYPE $WQS_FLAGS && \
    cd build && \
    ninja -j${NPROC:-$(nproc)} && \
    ninja install || { cat /workspace/nixl/build/meson-logs/meson-log.txt || true; exit 1; }

RUN test -n "$(find /usr/local/nixl -name libplugin_VALKEY.so -print -quit)"

# Fail the build if cuObject acceleration did not make it into the plugin.
RUN set -e; \
    T="$(echo "$(readlink -f /usr/local/cuda)"/targets/*-linux)"; \
    if ! ls "$T"/lib/libcuobjclient.so.1.* >/dev/null 2>&1; then \
        echo "cuObject: no runtime in base, skipping OBJ plugin check"; \
    else \
        P="$(find /usr/local/nixl -name libplugin_OBJ.so -print -quit)"; \
        test -n "$P" || { echo "ERROR: libplugin_OBJ.so not found" >&2; exit 1; }; \
        readelf -d "$P" | grep -q libcuobjclient || { \
            echo "ERROR: libplugin_OBJ.so is missing libcuobjclient; S3 acceleration is not compiled in" >&2; \
            exit 1; }; \
        echo "cuObject: libplugin_OBJ.so links libcuobjclient"; \
    fi

RUN echo "/usr/local/nixl/lib/$ARCH-linux-gnu" > /etc/ld.so.conf.d/nixl.conf && \
    echo "/usr/local/nixl/lib/$ARCH-linux-gnu/plugins" >> /etc/ld.so.conf.d/nixl.conf && \
    ldconfig

# The python package is a separate meson build (own build dir), so give it the staged real SDK's paths too;
# the mock in /usr/local needs no options.
RUN ./contrib/tomlutil.py --wheel-name nixl-cu13 pyproject.toml && \
    WQS_SETUP_ARGS="" && \
    if [ -n "$WQS_SDK_DIR" ]; then \
        WQS_SETUP_ARGS="-Csetup-args=-Dwqs_inc_path=/opt/wqs/include -Csetup-args=-Dwqs_lib_path=/opt/wqs/lib"; \
    fi && \
    uv pip install --system -Csetup-args=-Dglide_path="$GLIDE_PATH" $WQS_SETUP_ARGS . && \
    uv pip install --system \
        build/src/bindings/python/nixl-meta/nixl-*.whl

WORKDIR /workspace/nixlbench

RUN ls /usr/local/lib
RUN echo $LD_LIBRARY_PATH
RUN ldconfig

RUN ls -ll /workspace/nixlbench

RUN rm -rf build && \
    mkdir build && \
    meson setup build -Dnixl_path=/usr/local/nixl/ -Dprefix=/usr/local/nixlbench --buildtype=$BUILD_TYPE && \
    cd build && ninja -j${NPROC:-$(nproc)} && ninja install

WORKDIR /workspace/nixl

RUN ls -ll benchmark/kvbench

# Install dependencies for benchmarks
RUN uv pip install --system -e benchmark/kvbench

ENV PATH=/usr/local/nixlbench/bin:/usr/local/nixl/bin:$PATH
ENV LD_LIBRARY_PATH=/usr/local/nixlbench/lib:$LD_LIBRARY_PATH
ENV PYTHONPATH=/usr/local/nixlbench/lib/python3/dist-packages/nixlbench/

# Fix for etcd proto dependencies
ENV PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
WORKDIR /workspace/nixl/benchmark/kvbench
