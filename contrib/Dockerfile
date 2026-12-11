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
ARG OS
ARG APT_MIRROR=""
# 3FS revision to build the client library from.
ARG HF3FS_REF="22fca04564c7cc230fd8b9523b8b92864e1dad47"
# libcuobjclient dev image used by the cuobj_dev stage below.
ARG CUOBJ_DEV_IMAGE="nvcr.io/nvidia/cuda-dl-base:26.11-cuda13.5-inference-devel-ubuntu24.04"
# When overridden to a registry image, the NIXL stage starts from that pre-built deps
# image instead of building nixl_base here (CI caching). Default builds nixl_base here.
ARG nixl_base=nixl_base

# Builder stage: build the 3FS client library (libhf3fs_api_shared.so + hf3fs_usrbio.h)
# from source. The artifacts are copied into the final stage so the HF3FS plugin
# gets compiled and link-checked by CI. The heavy build deps (boost, clang-14,
# folly transitive prereqs) stay confined to this stage.
FROM ${BASE_IMAGE}:${BASE_IMAGE_TAG} AS hf3fs-builder
ARG HF3FS_REF
ARG APT_MIRROR

# Apply the same optional Ubuntu mirror used by the final build stage before
# installing the 3FS build dependencies.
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
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      git ca-certificates build-essential cmake ninja-build pkg-config \
      gcc-12 g++-12 libstdc++-12-dev \
      clang-14 clang-format-14 clang-tidy-14 lld-14 libclang-rt-14-dev \
      libuv1-dev liblz4-dev liblzma-dev libdouble-conversion-dev \
      libdwarf-dev libunwind-dev libaio-dev \
      libgflags-dev libgoogle-glog-dev libgtest-dev libgmock-dev \
      libgoogle-perftools-dev google-perftools \
      libssl-dev libboost-all-dev && \
    rm -rf /var/lib/apt/lists/*

# cuda-dl-base ships libibverbs-dev as dpkg-installed but strips the
# unversioned `libibverbs.so` dev symlink. 3FS's hf3fs_api_shared link
# step (`-libverbs`) needs it, and apt --reinstall can't recreate it
# (the installed 56.0-1 isn't in any configured repo). Recreate it by
# hand so the hf3fs_api_shared link step succeeds.
RUN ln -sf libibverbs.so.1 /usr/lib/$(dpkg-architecture -q DEB_HOST_MULTIARCH)/libibverbs.so

# Ubuntu 24.04 ships gcc-13 as the default toolchain. clang-14 paired with
# gcc-13's libstdc++ fails on folly's <chrono> users (consteval). Expose a
# gcc-toolchain dir that only contains gcc-12 so clang-14 selects that one.
RUN MULTIARCH=$(dpkg-architecture -q DEB_HOST_MULTIARCH) && \
    mkdir -p /opt/gcc12-only/lib/gcc/${MULTIARCH} && \
    ln -sfn /usr/lib/gcc/${MULTIARCH}/12 /opt/gcc12-only/lib/gcc/${MULTIARCH}/12

WORKDIR /build
RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone https://github.com/deepseek-ai/3FS.git && \
    cd 3FS && \
    git checkout ${HF3FS_REF} && \
    git submodule update --init --recursive && \
    ./patches/apply.sh

RUN cd /build/3FS && \
    cmake -S . -B build \
      -DCMAKE_C_COMPILER=clang-14 -DCMAKE_CXX_COMPILER=clang++-14 \
      -DCMAKE_C_FLAGS=--gcc-toolchain=/opt/gcc12-only \
      -DCMAKE_CXX_FLAGS=--gcc-toolchain=/opt/gcc12-only \
      -DCMAKE_EXE_LINKER_FLAGS=--gcc-toolchain=/opt/gcc12-only \
      -DCMAKE_SHARED_LINKER_FLAGS=--gcc-toolchain=/opt/gcc12-only \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DSHUFFLE_METHOD=stdshuffle && \
    cmake --build build --target hf3fs_api_shared -j"$(nproc)"

# libcuobjclient dev files: the cuda-dl-base devel images ship the runtime but
# not libcuobjclient-dev, so the OBJ plugin silently loses cuObject RDMA
# acceleration. Keep pinned to the same release as BASE_IMAGE_TAG.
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
FROM ${BASE_IMAGE}:${BASE_IMAGE_TAG} AS nixl_base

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

# Set default OS if not provided
ARG OS=${OS:-ubuntu24}
ARG ARCH="x86_64"
ARG DEFAULT_PYTHON_VERSION="3.12"
ARG UCX_REPO="https://github.com/openucx/ucx.git"
ARG UCX_REF="v1.24.x"
ARG UCX_SONAME_SUFFIX=""
ARG BUILD_NIXL_EP="true"
ARG BUILD_NIXL_EP_RUNTIME="false"
ARG UCX_PREFIX="/usr"
ARG NPROC
ARG WHL_DEFAULT_PYTHON_VERSIONS="3.12"
# GLIDE RDMA requires libfabric API 2.4 or a later 2.x at runtime.
ARG LIBFABRIC_VERSION="v2.7.0"
ARG LIBFABRIC_INSTALL_PATH="/usr/local"
ARG ABSL_TAG="20260526.0"
ARG GRPC_TAG="v1.85.0"
ARG HIREDIS_VERSION="1.4.0"
ARG WQS_MOCK_REF="9c7b464a8e2c0ba9f333846cb57b578cad9294b8"
ARG WQS_SDK_DIR=""
ARG APT_MIRROR=""
ARG WGET_RETRY_OPTS="--tries=10 --waitretry=15 --retry-connrefused --retry-on-http-error=429,500,502,503,504 --no-http-keep-alive --timeout=30 --read-timeout=60"

ARG ENABLE_GPUDIRECT_TCPXO_HW="false"
ARG RXDM_DXS_INSTALL_PATH="/usr/local/lib"
ARG FASTRAK_RXDM_URI=""
ARG DXS_CLIENT_URI=""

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

# Install build dependencies from Ubuntu repository
RUN apt-get update -y && \
    apt-get install -y ubuntu-keyring && \
    apt-get update -y && \
    DEBIAN_FRONTEND=noninteractive apt-get -y install \
    ninja-build \
    libclang-dev \
    cmake \
    libgflags-dev \
    libaio-dev \
    libcpprest-dev \
    etcd-server \
    etcd-client \
    redis-server \
    libevent-dev \
    autotools-dev \
    automake \
    libtool \
    libz-dev \
    flex \
    libgtest-dev \
    build-essential \
    redis-tools \
    python3-dev \
    libpython3-dev \
    pybind11-dev \
    clang \
    hwloc \
    libhwloc-dev \
    pkg-config \
    wget \
    xz-utils \
    git \
    # aws-sdk-cpp dependencies
    libcurl4-openssl-dev libssl-dev uuid-dev zlib1g-dev \
    # azure-sdk-for-cpp dependencies
    libxml2-dev

# CUDA 13 nvCOMP developer files, pinned to NVIDIA's redistrib manifest.
ENV NVCOMP_HOME=/opt/nvcomp
RUN set -eu; \
    case "$ARCH" in \
        x86_64) nvcomp_arch=linux-x86_64; sha256=6ae05e27ccab303fdb29009605a6ddf5abfc64be7fd95ae43c5e615bf69d3376 ;; \
        aarch64|arm64) nvcomp_arch=linux-sbsa; sha256=ffb28bb76a1524f86de44bb2ed16b45841677d925326cd9199e3a017dacdd324 ;; \
        *) echo "Unsupported nvCOMP architecture: $ARCH" >&2; exit 1 ;; \
    esac; \
    archive="$(mktemp)"; \
    wget -q ${WGET_RETRY_OPTS} -O "$archive" \
        "https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp/$nvcomp_arch/nvcomp-$nvcomp_arch-6.1.0.15_cuda13-archive.tar.xz"; \
    printf '%s  %s\n' "$sha256" "$archive" | sha256sum -c -; \
    mkdir -p "$NVCOMP_HOME"; \
    tar -xJf "$archive" --strip-components=1 -C "$NVCOMP_HOME"; \
    rm -f "$archive"

# Add DOCA repo + upgrade always so the RDMA reinstall below resolves MLNX/DOCA versions.
# Skip only the DOCA SDK install when the base image already ships it.
# contrib/doca.env pins the DOCA release.
COPY contrib/doca.env /tmp/doca.env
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

# Runtime libraries needed by libhf3fs_api_shared.so (copied in below from the
# hf3fs-builder stage). libnuma/libgflags/libssl/libz are already present via
# the build-deps apt block above; the rest are HF3FS-specific.
RUN DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    libboost-context1.83.0 libboost-filesystem1.83.0 libboost-program-options1.83.0 \
    libboost-regex1.83.0 libboost-system1.83.0 libboost-thread1.83.0 libboost-atomic1.83.0 \
    libdouble-conversion3 libgoogle-glog0v6t64 libevent-2.1-7t64 libdwarf1 libgoogle-perftools4t64

# Install the HF3FS client artifacts at the paths NIXL's meson build expects.
# This must happen before the meson setup step below so the HF3FS plugin is
# detected. Skipping the install (e.g. if the builder stage is omitted) makes
# meson silently disable the plugin via cc.find_library(required: false).
COPY --from=hf3fs-builder /build/3FS/build/src/lib/api/libhf3fs_api_shared.so /usr/lib/
COPY --from=hf3fs-builder /build/3FS/src/lib/api/hf3fs_usrbio.h /usr/include/hf3fs/hf3fs_usrbio.h
RUN ldconfig

WORKDIR /workspace

# Force CMake to always copy files in install directives, rather than skip based on file modification timestamp.
# File modification timestamp check in CMake uses 1 second resolution.
# This causes problems for fast builds that install, patch then reinstall the same file, as the final install step
# may be incorrectly skipped.
# Seen in CI as flaky ASAN failure due to inconsistent Azure SDK headers causing memory corruption.
ENV CMAKE_INSTALL_ALWAYS=1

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

# Copy pre-built WebRTC from webrtc stage.
COPY --from=webrtc / /usr/local/webrtc/

ENV PKG_CONFIG_PATH=/usr/local/lib/pkgconfig:$PKG_CONFIG_PATH

# Build gRPC from source against system/install-prefix Abseil.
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

RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone --recurse-submodules --depth 1 --shallow-submodules https://github.com/aws/aws-sdk-cpp.git --branch 1.11.760 && \
    mkdir aws_sdk_build && cd aws_sdk_build && \
    cmake ../aws-sdk-cpp/ -DCMAKE_BUILD_TYPE=Release -DBUILD_ONLY="s3;s3-crt" -DENABLE_TESTING=OFF -DCMAKE_INSTALL_PREFIX=/usr/local -DCMAKE_CXX_STANDARD=20 && \
    make -j${NPROC:-$(nproc)} && make install

RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone https://github.com/nvidia/gusli.git && \
     cd gusli && \
     make all BUILD_RELEASE=1 BUILD_FOR_UNITEST=0 VERBOSE=1 ALLOW_USE_URING=1 CXX="g++ -std=c++20" && \
     cd ..

RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig git clone --depth 1 https://github.com/Azure/azure-sdk-for-cpp.git --branch azure-storage-blobs_12.15.0 && \
    cd azure-sdk-for-cpp/ && \
    mkdir build && cd build && \
    AZURE_SDK_DISABLE_AUTO_VCPKG=1 cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX=/usr/local -DDISABLE_AMQP=ON -DDISABLE_AZURE_CORE_OPENTELEMETRY=ON -DCMAKE_CXX_STANDARD=20 && \
    cmake --build . --parallel ${NPROC:-$(nproc)} --target azure-storage-blobs azure-identity && \
    cmake --install sdk/core && \
    cmake --install sdk/storage/azure-storage-common && \
    cmake --install sdk/storage/azure-storage-blobs && \
    cmake --install sdk/identity

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    RUST_VERSION=1.95.0 \
    RUSTARCH=${ARCH}-unknown-linux-gnu

# Download rustup-init and its checksum for the target architecture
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

RUN rm -rf /usr/lib/ucx /opt/hpcx/ucx

RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig cd /usr/local/src && \
     git clone "$UCX_REPO" ucx && \
     cd ucx && \
     echo "=== Using UCX_REF=$UCX_REF ===" && \
     git checkout $UCX_REF && \
     EXPERIMENTAL_API_PARAM="" && \
     if [ "$BUILD_NIXL_EP" = "true" ] || [ "$BUILD_NIXL_EP_RUNTIME" = "true" ]; then \
         EXPERIMENTAL_API_PARAM="--enable-experimental-api"; \
     fi && \
     ./autogen.sh && \
     if [ -n "$UCX_SONAME_SUFFIX" ]; then \
         if ./configure --help | grep -q -- "--with-soname-suffix"; then \
             UCX_SONAME_PARAM="--with-soname-suffix=$UCX_SONAME_SUFFIX"; \
         else \
             echo "UCX_REF=$UCX_REF does not support --with-soname-suffix" >&2; \
             exit 1; \
         fi; \
         if ./configure --help | grep -q -- "--enable-module-deepbind"; then \
             UCX_MODULE_DEEPBIND_PARAM="--enable-module-deepbind"; \
         else \
             echo "UCX_REF=$UCX_REF does not support --enable-module-deepbind" >&2; \
             exit 1; \
         fi; \
     else \
         UCX_SONAME_PARAM=""; \
         UCX_MODULE_DEEPBIND_PARAM=""; \
     fi && \
     ./contrib/configure-release-mt  \
         --prefix=$UCX_PREFIX        \
         --enable-shared             \
         --disable-static            \
         --disable-doxygen-doc       \
         --enable-optimizations      \
         --without-avx               \
         --enable-cma                \
         --enable-devel-headers      \
         $EXPERIMENTAL_API_PARAM      \
         --with-cuda=/usr/local/cuda \
         --with-verbs                \
         --with-dm                   \
         --without-gdrcopy           \
         --with-efa                  \
         $UCX_SONAME_PARAM           \
         $UCX_MODULE_DEEPBIND_PARAM && \
     make -j${NPROC:-$(nproc)} &&                \
     make -j${NPROC:-$(nproc)} install-strip &&  \
     ldconfig

RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig cd /tmp && \
     git clone --depth 1 https://github.com/google/gtest-parallel.git && \
     mkdir -p /usr/local/bin && \
     cp gtest-parallel/gtest-parallel gtest-parallel/gtest_parallel.py /usr/local/bin/
ENV PATH=/usr/local/bin:$PATH

# Build libfabric from source
RUN wget ${WGET_RETRY_OPTS} \
    "https://github.com/ofiwg/libfabric/releases/download/${LIBFABRIC_VERSION}/libfabric-${LIBFABRIC_VERSION#v}.tar.bz2" -O libfabric.tar.bz2 && \
    tar xjf libfabric.tar.bz2 && rm libfabric.tar.bz2 && \
    cd libfabric-* && \
    ./autogen.sh && \
    if [ "${OS}" = "ubuntu22" ] || grep -q "Ubuntu 22.04" /etc/os-release 2>/dev/null; then \
        GDRCOPY_FLAGS=""; \
    else \
        GDRCOPY_FLAGS="--with-gdrcopy --enable-gdrcopy-dlopen"; \
    fi && \
    ./configure --prefix="${LIBFABRIC_INSTALL_PATH}" \
                --disable-verbs \
                --disable-psm3 \
                --disable-opx \
                --disable-usnic \
                --disable-rstream \
                --enable-efa \
                --with-cuda=/usr/local/cuda \
                --enable-cuda-dlopen \
                ${GDRCOPY_FLAGS} && \
    make -j${NPROC:-$(nproc)} && \
    make install && \
    ldconfig

# Keep uv's cache in /workspace, not /root (some hosts mount $HOME over /root).
ENV UV_CACHE_DIR=/workspace/.cache/uv
# Disable build isolation, i.e. uv should not create a new virtual environment for
# building wheels. This is faster as it skips installing dependencies twice.
ENV UV_NO_BUILD_ISOLATION=1
# Disable syncing, i.e. uv will not download packages outside uv pip commands.
ENV UV_NO_SYNC=1
# Allow installs into PEP 668 externally-managed system Python.
ENV UV_BREAK_SYSTEM_PACKAGES=1
# All uv pip commands target the system interpreter.
ENV UV_PYTHON=python${DEFAULT_PYTHON_VERSION}
# Build tools into system Python (no venv).
RUN mkdir -p $UV_CACHE_DIR && uv pip install --system --upgrade \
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

ARG BAZELISK_VERSION="v1.28.1"
ARG BAZELISK_SHA256="22e7d3a188699982f661cf4687137ee52d1f24fec1ec893d91a6c4d791a75de8"

COPY contrib/gcp-rxdm-dxs/prepare_source.sh contrib/gcp-rxdm-dxs/build_rxdm.sh /workspace/contrib/gcp-rxdm-dxs/
COPY contrib/gcp-rxdm-dxs/tcpxo_rxdm_module.bazel \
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

FROM $nixl_base

# Re-declare args needed inside this stage (args do not carry across FROM).
ARG ARCH="x86_64"
ARG BUILD_NIXL_EP="true"
ARG BUILD_NIXL_EP_RUNTIME="false"
ARG RDMA_CORE_PREFIX="/usr"
ARG UCX_PREFIX="/usr"
ARG UCX_PLUGIN_DIR="$UCX_PREFIX/lib/ucx"
ARG DOCA_PREFIX="/opt/mellanox/doca"
ARG NIXL_PREFIX="/usr/local/nixl"
ARG NIXL_PLUGIN_DIR="$NIXL_PREFIX/lib/$ARCH-linux-gnu/plugins"
ARG NPROC
ARG LIBFABRIC_INSTALL_PATH="/usr/local"
ARG BUILD_TYPE="release"
ARG WQS_SDK_DIR=""
ARG GIT_TERMINAL_PROMPT=0

WORKDIR /workspace/nixl
COPY . /workspace/nixl

ENV LD_LIBRARY_PATH=/usr/local/lib:$LIBFABRIC_INSTALL_PATH/lib:$RDMA_CORE_PREFIX/lib:$LD_LIBRARY_PATH

# Opt-in: build the internal ucx-spcx-plugin against the UCX built above and
# install it into the UCX plugins dir, where UCX loads it like any other module.
# The plugin source is cloned into the build context (ucx-spcx-plugin-src/) by
# build-container.sh --build-ucx-spcx-plugin, so this must come after the
# `COPY . /workspace/nixl` above.
# FlexIO SDK + dpacc (build-time dependencies of the plugin's DPA transport) come
# from the doca-host repo added above; libflexio is compile-against only — at
# runtime it comes from the target machine's DOCA/FlexIO installation.
# ac_cv_prog_cc_c23=no: on toolchains defaulting to C23, AC_PROG_CC resolves CC to
# "gcc -std=gnu23". The plugin's src/gdp/Makefile.am passes the compiler through
# unsplit as -hostcc=$(CC), so dpacc receives a bare -std=gnu23 and rejects it.
# Drop this once the plugin splits the compiler from its flags.
ARG BUILD_UCX_SPCX_PLUGIN=false
RUN if [ "$BUILD_UCX_SPCX_PLUGIN" = "true" ]; then \
        apt-get update -y && \
        DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
            flexio-sdk dpacc && \
        ldconfig && \
        cd ucx-spcx-plugin-src && \
        export ACLOCAL_PATH="/usr/share/aclocal${ACLOCAL_PATH:+:$ACLOCAL_PATH}" && \
        export ac_cv_prog_cc_c23=no && \
        ./autogen.sh /usr/local/src/ucx && \
        ./configure --prefix=$UCX_PREFIX --libdir=$UCX_PREFIX/lib \
            --enable-shared --disable-static \
            --with-ucx-src=/usr/local/src/ucx \
            --with-ucx-build=/usr/local/src/ucx \
            --with-cuda=/usr/local/cuda \
            --with-flexio=/opt/mellanox/flexio \
            --with-dpacc=$DOCA_PREFIX/tools/dpacc \
            LDFLAGS="-L$UCX_PLUGIN_DIR -L$UCX_PREFIX/lib" && \
        make -j${NPROC:-$(nproc)} && \
        make install && \
        ldconfig && \
        cd /workspace/nixl && rm -rf ucx-spcx-plugin-src; \
    fi

# Opt-in: place the pre-staged DDN Infinia libs (from infinia-libs/ in the build
# context, populated by build-container.sh --build-infinia) into /opt/ddn/red, the
# infinia_path meson default, so meson auto-detects red_client and builds
# libplugin_INFINIA.so. No registry pull here: the libs arrive via the COPY above.
# uuid/uuid.h, included by the DDN red_client headers, comes from the uuid-dev
# installed with the aws-sdk-cpp deps above.
ARG BUILD_INFINIA=false
RUN if [ "$BUILD_INFINIA" = "true" ]; then \
        if [ -z "$(ls -A /workspace/nixl/infinia-libs 2>/dev/null)" ]; then \
            echo "ERROR: BUILD_INFINIA=true but /workspace/nixl/infinia-libs is empty (staging failed?)" >&2; \
            exit 1; \
        fi; \
        mkdir -p /opt/ddn/red && \
        cp -a /workspace/nixl/infinia-libs/. /opt/ddn/red/; \
    fi

# Optional SDK staged in the build context, with include/ and lib/ subdirectories (WQS_SDK_DIR is declared with the other ARGs above).
RUN if [ -n "$WQS_SDK_DIR" ]; then \
        test -f "$WQS_SDK_DIR/include/shared_client.h" && \
        test -f "$WQS_SDK_DIR/lib/libwqs_store.so" && \
        mkdir -p /opt/wqs && \
        cp -a "$WQS_SDK_DIR/include" "$WQS_SDK_DIR/lib" /opt/wqs/ && \
        printf '%s\n' /opt/wqs/lib > /etc/ld.so.conf.d/wqs.conf && \
        ldconfig; \
    fi

# Set PKG_CONFIG_PATH for NIXL EP dependencies (rdma-core, UCX, DOCA)
ENV PKG_CONFIG_PATH=/usr/local/lib/pkgconfig:/usr/local/lib/$ARCH-linux-gnu/pkgconfig
ENV PKG_CONFIG_PATH=$PKG_CONFIG_PATH:$RDMA_CORE_PREFIX/lib/$ARCH-linux-gnu/pkgconfig:$UCX_PREFIX/lib/pkgconfig:$DOCA_PREFIX/lib/$ARCH-linux-gnu/pkgconfig

ENV NIXL_PREFIX=$NIXL_PREFIX
# meson setup clones the taskflow and prometheus-cpp [wrap-git] subprojects from github.com.
RUN --mount=type=secret,id=ghconfig,target=/root/.gitconfig rm -rf build && \
    mkdir build && \
    GPUNETIO_DEVICE_API_FLAG="" && \
    if pkg-config --atleast-version=3.5 doca-gpunetio 2>/dev/null; then \
        GPUNETIO_DEVICE_API_FLAG="-Dgpunetio_device_api=enabled"; \
    fi && \
    WQS_FLAGS="" && \
    if [ -n "$WQS_SDK_DIR" ]; then \
        WQS_FLAGS="-Dwqs_inc_path=/opt/wqs/include -Dwqs_lib_path=/opt/wqs/lib"; \
    fi && \
    meson setup -Dglide_path="$GLIDE_PATH" -Ducx_path=$UCX_PREFIX -Dlibfabric_path=$LIBFABRIC_INSTALL_PATH -Dnvcomp_path="$NVCOMP_HOME" \
        -Dbuild_nixl_ep="$BUILD_NIXL_EP" \
        -Dbuild_nixl_ep_runtime="$BUILD_NIXL_EP_RUNTIME" $GPUNETIO_DEVICE_API_FLAG $WQS_FLAGS build/ --prefix=$NIXL_PREFIX --buildtype=$BUILD_TYPE && \
    cd build && \
    ninja -j${NPROC:-$(nproc)} && \
    ninja install || { cat /workspace/nixl/build/meson-logs/meson-log.txt || true; exit 1; }

RUN test -n "$(find "$NIXL_PREFIX" -name libplugin_VALKEY.so -print -quit)"

# Fail the build if cuObject acceleration did not make it into the plugin.
RUN set -e; \
    T="$(echo "$(readlink -f /usr/local/cuda)"/targets/*-linux)"; \
    if ! ls "$T"/lib/libcuobjclient.so.1.* >/dev/null 2>&1; then \
        echo "cuObject: no runtime in base, skipping OBJ plugin check"; \
    else \
        P="$(find "$NIXL_PREFIX" -name libplugin_OBJ.so -print -quit)"; \
        test -n "$P" || { echo "ERROR: libplugin_OBJ.so not found" >&2; exit 1; }; \
        readelf -d "$P" | grep -q libcuobjclient || { \
            echo "ERROR: libplugin_OBJ.so is missing libcuobjclient; S3 acceleration is not compiled in" >&2; \
            exit 1; }; \
        echo "cuObject: libplugin_OBJ.so links libcuobjclient"; \
    fi

# Require the dynamically linked NVCOMP plugin in the native installation.
RUN set -e; \
    plugin="$(find "$NIXL_PREFIX" -name libplugin_NVCOMP.so -print -quit)"; \
    test -n "$plugin" || { echo "ERROR: libplugin_NVCOMP.so not found" >&2; exit 1; }; \
    LC_ALL=C readelf -d "$plugin" | grep -F 'Shared library: [libnvcomp.so.6]'

RUN echo "$NIXL_PREFIX/lib/$ARCH-linux-gnu" > /etc/ld.so.conf.d/nixl.conf && \
    echo "$NIXL_PLUGIN_DIR" >> /etc/ld.so.conf.d/nixl.conf && \
    ldconfig

# Set environment variables for NIXL EP
ENV NIXL_PLUGIN_DIR=$NIXL_PLUGIN_DIR
ENV PYTHONPATH=/workspace/nixl/build/examples/device/ep

RUN cd src/bindings/rust && cargo build --release --locked

# Install the python bindings from source, built against the container's own
# torch - works on any base, no dependency on public torch wheels.
# Redistributable wheels are produced by the wheel CI pipelines, not here.
# This is a separate meson build (own build dir), so it gets the staged real SDK's paths too; the mock in
# /usr/local needs no options.
RUN ./contrib/tomlutil.py --wheel-name nixl-cu13 --build-nixl-ep-runtime "$BUILD_NIXL_EP_RUNTIME" pyproject.toml && \
    WQS_SETUP_ARGS="" && \
    if [ -n "$WQS_SDK_DIR" ]; then \
        WQS_SETUP_ARGS="-Csetup-args=-Dwqs_inc_path=/opt/wqs/include -Csetup-args=-Dwqs_lib_path=/opt/wqs/lib"; \
    fi && \
    uv pip install --system --no-build-isolation -Csetup-args=-Dbuild_nixl_ep="$BUILD_NIXL_EP" \
        -Csetup-args=-Dbuild_nixl_ep_runtime="$BUILD_NIXL_EP_RUNTIME" \
        -Csetup-args=-Dglide_path="$GLIDE_PATH" \
        -Csetup-args=-Dnvcomp_path="$NVCOMP_HOME" $WQS_SETUP_ARGS . && \
    uv pip install --system build/src/bindings/python/nixl-meta/nixl-*.whl
