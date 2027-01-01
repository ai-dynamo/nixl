#!/bin/bash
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

# shellcheck disable=SC1091
. "$(dirname "$0")/../.ci/scripts/common.sh"

set -e
set -x
set -o pipefail

# Force CMake to always copy files in install directives, rather than skip based on file modification timestamp.
# File modification timestamp check in CMake uses 1 second resolution.
# This causes problems for fast builds that install, patch then reinstall the same file, as the final install step
# may be incorrectly skipped.
# Seen in CI as flaky ASAN failure due to inconsistent Azure SDK headers causing memory corruption.
export CMAKE_INSTALL_ALWAYS=1

# Parse commandline arguments with first argument being the install directory
# and second argument being the UCX installation directory.
INSTALL_DIR=$1
UCX_INSTALL_DIR=$2
EXTRA_BUILD_ARGS=${3:-""}
NIXL_BUILD_DIR=${NIXL_BUILD_DIR:-nixl_build}
NIXLBENCH_BUILD_DIR=${NIXLBENCH_BUILD_DIR:-nixlbench_build}
# UCX_VERSION is the version of UCX to build override default with env variable.
UCX_VERSION=${UCX_VERSION:-v1.24.x}
# LIBFABRIC_VERSION is the version of libfabric to build override default with env variable.
LIBFABRIC_VERSION=${LIBFABRIC_VERSION:-v2.7.0}
# Abseil and gRPC versions for consistent toolchain build.
ABSL_TAG=${ABSL_TAG:-lts_2025_08_14}
GRPC_TAG=${GRPC_TAG:-v1.73.0}
# LIBFABRIC_INSTALL_DIR can be set via environment variable, defaults to INSTALL_DIR
LIBFABRIC_INSTALL_DIR=${LIBFABRIC_INSTALL_DIR:-$INSTALL_DIR}
# NVCOMP_VERSION is the version of nvCOMP to download override default with env variable.
NVCOMP_VERSION=${NVCOMP_VERSION:-6.1.0.15}
NVCOMP_INSTALL_DIR=${NVCOMP_INSTALL_DIR:-/opt/nvcomp}
# UCCL_COMMIT_SHA is the commit SHA of UCCL.
UCCL_COMMIT_SHA="da914a2054c29725464803e379bb3b98de90dfa1"
AZURITE_VER="3.35.0"
# DOCA_RELEASE, DOCA_HOST_BUILD and DOCA_SDK_VERSION, shared with the Dockerfiles.
# shellcheck disable=SC1091
. "$(dirname "$0")/../contrib/doca.env"
BUILD_TMP=$(mktemp -d)

# DEPS_SANITIZE, when set (e.g. "address"), builds the C++ dependency stack that
# shares Abseil's ABI with NIXL (abseil, protobuf/gRPC, etcd-cpp) using the
# matching -fsanitize flags. Required for AddressSanitizer: Abseil changes its
# SwissTable layout under ASan, so a prebuilt non-instrumented Abseil would
# mismatch NIXL's instrumented one at runtime (new-delete-type-mismatch during
# gRPC static init). Only ASan changes ABI (UBSan/TSan do not), so callers pass
# DEPS_SANITIZE=address. The array expands to nothing when unset.
DEPS_SANITIZE=${DEPS_SANITIZE:-""}
DEPS_SANITIZE_CMAKE_ARGS=()
if [ -n "$DEPS_SANITIZE" ]; then
    _deps_san_cxxflags="-fsanitize=${DEPS_SANITIZE}"
    case ",${DEPS_SANITIZE}," in
        # Abseil's headers hit a GCC constexpr bug under UBSan's null checks
        # (GCC #71962); drop those sub-checks if undefined is requested.
        *,undefined,*) _deps_san_cxxflags="${_deps_san_cxxflags} -fno-sanitize=null,nonnull-attribute,returns-nonnull-attribute" ;;
    esac
    DEPS_SANITIZE_CMAKE_ARGS=(
        "-DCMAKE_C_FLAGS=-fsanitize=${DEPS_SANITIZE}"
        "-DCMAKE_CXX_FLAGS=${_deps_san_cxxflags}"
        "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=${DEPS_SANITIZE}"
        "-DCMAKE_SHARED_LINKER_FLAGS=-fsanitize=${DEPS_SANITIZE}"
    )
fi

if [ -z "$INSTALL_DIR" ]; then
    echo "Usage: $0 <install_dir> <ucx_install_dir>"
    exit 1
fi

if [ -z "$UCX_INSTALL_DIR" ]; then
    UCX_INSTALL_DIR=$INSTALL_DIR
fi


# For running as user - check if running as root, if not set sudo variable
if [ "$(id -u)" -ne 0 ]; then
    SUDO=sudo
else
    SUDO=""
fi

# Install prefixes may live under a root-owned parent (e.g. /opt). Create and
# own them once up front so the builds below install without sudo; sudo-created
# dirs would otherwise be root-owned and break later non-sudo steps.
_prefixes=("$INSTALL_DIR" "$LIBFABRIC_INSTALL_DIR")
# A pre-installed UCX is not rebuilt, so its prefix is left untouched.
[ -z "$PRE_INSTALLED_UCX_ENV" ] && _prefixes+=("$UCX_INSTALL_DIR")
for _prefix in "${_prefixes[@]}"; do
    $SUDO mkdir -p "$_prefix" && $SUDO chown -R "$(id -u):$(id -g)" "$_prefix"
done

ARCH=$(uname -m)
[ "$ARCH" = "arm64" ] && ARCH="aarch64"

export LD_LIBRARY_PATH="${INSTALL_DIR}/lib:${INSTALL_DIR}/lib/$ARCH-linux-gnu:${INSTALL_DIR}/lib64:$LD_LIBRARY_PATH:${LIBFABRIC_INSTALL_DIR}/lib"
export CPATH="${INSTALL_DIR}/include:${LIBFABRIC_INSTALL_DIR}/include:$CPATH"
export PATH="${INSTALL_DIR}/bin:$HOME/.local/bin:/usr/local/bin:$HOME/.cargo/bin:$PATH"
export PKG_CONFIG_PATH="${INSTALL_DIR}/lib/pkgconfig:${INSTALL_DIR}/lib64/pkgconfig:${INSTALL_DIR}:${LIBFABRIC_INSTALL_DIR}/lib/pkgconfig:$PKG_CONFIG_PATH"
export NIXL_PLUGIN_DIR="${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins"
export CMAKE_PREFIX_PATH="${INSTALL_DIR}:${CMAKE_PREFIX_PATH}"

if [ -n "$PRE_INSTALLED_ENV" ]; then
    echo "PRE_INSTALLED_ENV is set, skipping package installation"
else
    # Some docker images are with broken installations:
    $SUDO rm -rf /usr/lib/cmake/grpc /usr/lib/cmake/protobuf

    $SUDO apt-get -qq update
    $SUDO apt-get -qq install -y python3-dev \
                                 python3-pip \
                                 curl \
                                 wget \
                                 xz-utils \
                                 libnuma-dev \
                                 numactl \
                                 autotools-dev \
                                 automake \
                                 git \
                                 libtool \
                                 libz-dev \
                                 libiberty-dev \
                                 flex \
                                 build-essential \
                                 cmake \
                                 libgoogle-glog-dev \
                                 libgtest-dev \
                                 libgmock-dev \
                                 libjsoncpp-dev \
                                 libpython3-dev \
                                 libssl-dev \
                                 libprotobuf-dev \
                                 libcpprest-dev \
                                 libaio-dev \
                                 libelf-dev \
                                 libgflags-dev \
                                 patchelf \
                                 meson \
                                 ninja-build \
                                 parallel \
                                 pkg-config \
                                 protobuf-compiler-grpc \
                                 pybind11-dev \
                                 etcd-server \
                                 redis-server \
                                 redis-tools \
                                 libevent-dev \
                                 net-tools \
                                 iproute2 \
                                 pciutils \
                                 libpci-dev \
                                 uuid-dev \
                                 libibmad-dev \
                                 doxygen \
                                 clang \
                                 hwloc \
                                 libhwloc-dev \
                                 libxml2-dev \
                                 libcurl4-openssl-dev zlib1g-dev # aws-sdk-cpp dependencies
    $SUDO apt-mark hold liburing2 liburing-dev

    # Ubuntu 22.04 specific setup
    if grep -q "Ubuntu 22.04" /etc/os-release 2>/dev/null; then
        # Upgrade pip for '--break-system-packages' support
        $SUDO pip3 install --upgrade pip
    fi

    # Build hiredis from source (apt ships 0.14.x on Ubuntu 22.04 and 1.2.0 on
    # Ubuntu 24.04; build a consistent version everywhere to match contrib/Dockerfile).
    $SUDO apt-get remove -y libhiredis-dev 2>/dev/null || true
    HIREDIS_VERSION="1.4.0"
    ( \
      cd "${BUILD_TMP}" && \
      wget -q --tries=3 "https://github.com/redis/hiredis/archive/refs/tags/v${HIREDIS_VERSION}.tar.gz" \
          -O "hiredis-${HIREDIS_VERSION}.tar.gz" && \
      tar -xzf "hiredis-${HIREDIS_VERSION}.tar.gz" && \
      mkdir -p "hiredis-${HIREDIS_VERSION}/build" && \
      cd "hiredis-${HIREDIS_VERSION}/build" && \
      cmake .. \
          "${DEPS_SANITIZE_CMAKE_ARGS[@]}" \
          -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
          -DCMAKE_INSTALL_LIBDIR=lib \
          -DCMAKE_BUILD_TYPE=Release \
          -DBUILD_SHARED_LIBS=ON && \
      make -j"$NPROC" && \
      make install && \
      $SUDO ldconfig && \
      pkg-config --atleast-version=1.0.1 hiredis && \
      cd "${BUILD_TMP}" && \
      rm -rf "hiredis-${HIREDIS_VERSION}" "hiredis-${HIREDIS_VERSION}.tar.gz" \
    )

    # Build the public WQS mock SDK (libwqs_store.so + shared_client.h): an in-process stand-in
    # for the WQS SharedClient SDK that lets the WQS plugin be built and tested without a WQS
    # cluster. Pinned for reproducibility; the legacy KVCache mock is not needed.
    WQS_MOCK_REF="9c7b464a8e2c0ba9f333846cb57b578cad9294b8"
    # Skipped when a real SDK is supplied via WQS_INC_PATH/WQS_LIB_PATH, which then takes priority.
    if [ -z "${WQS_INC_PATH}${WQS_LIB_PATH}" ]; then
    ( \
      cd "${BUILD_TMP}" && \
      wget -q --tries=3 "https://github.com/expontech/wqs_mock/archive/${WQS_MOCK_REF}.tar.gz" \
          -O "wqs_mock-${WQS_MOCK_REF}.tar.gz" && \
      tar -xzf "wqs_mock-${WQS_MOCK_REF}.tar.gz" && \
      cd "wqs_mock-${WQS_MOCK_REF}" && \
      cmake -S . -B build \
          "${DEPS_SANITIZE_CMAKE_ARGS[@]}" \
          -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
          -DCMAKE_INSTALL_LIBDIR=lib \
          -DCMAKE_BUILD_TYPE=Release \
          -DWQS_MOCK_BUILD_LEGACY=OFF && \
      cmake --build build -j"$NPROC" && \
      ctest --test-dir build --output-on-failure && \
      cmake --install build && \
      $SUDO ldconfig && \
      cd "${BUILD_TMP}" && \
      rm -rf "wqs_mock-${WQS_MOCK_REF}" "wqs_mock-${WQS_MOCK_REF}.tar.gz" \
    )
    fi

    # Install python dependencies and upgrade to latest version
    $SUDO pip3 --no-cache-dir install --break-system-packages \
        meson meson-python pybind11 patchelf \
        click tabulate auditwheel tomlkit \
        pytest pytest-timeout zmq \
        mpmath typing-extensions sympy numpy \
        networkx MarkupSafe fsspec filelock jinja2 nanobind

    # Use system torch if present (>=2.7), else install it from the PyTorch
    # index; the nvcr.io/nvidia/pytorch base ships torch.
    if _torch_check_err=$(python3 -c "import torch; v=torch.__version__.split('.')[:2]; assert (int(v[0]),int(v[1])) >= (2,7)" 2>&1); then
        echo "Using PyTorch from system site-packages"
    else
        echo "System torch check failed: ${_torch_check_err}" >&2
        torch_cu_tag="cu130"
        $SUDO pip3 --no-cache-dir install --break-system-packages \
            --index-url "https://download.pytorch.org/whl/${torch_cu_tag}" torch
    fi

    # DOCA + RDMA build dependencies.
    #  - AWS EFA environments (TEST_LIBFABRIC=true): install the distro RDMA
    #    packages directly. The DOCA host repo's ibverbs-providers package only
    #    ships mlx5.driver and strips /etc/libibverbs.d/efa.driver, hiding EFA
    #    devices from ibv_devinfo, libfabric, and UCX.
    #  - Bases without the DOCA SDK headers or with older ones: add the pinned DOCA
    #    host repo (wget below), install the SDK + headers, then reinstall the RDMA
    #    packages to repair cuda-dl-base's broken libibverbs-dev. That covers
    #    cuda-dl-base, nvidia/cuda and ubuntu22.04, which have no DOCA, and
    #    nvcr.io/nvidia/pytorch:26.08, which has only DOCA 3.5.0 runtime packages.
    #    Every DOCA SDK package the base already has moves to the pinned version too:
    #    libdoca_common has a single SONAME, so no older DOCA library may stay behind.
    #  - Bases whose DOCA SDK headers are the pinned version or newer: use that stack
    #    as-is. Adding the pinned repo would only downgrade or mix it, so skip the
    #    repo add, SDK install and RDMA reinstall.
    DOCA_BASE_VERSION=$(dpkg-query -W -f='${db:Status-Abbrev}${Version}' libdoca-sdk-gpunetio-dev 2>/dev/null | sed -n 's/^ii *//p' || true)
    if [ "${TEST_LIBFABRIC}" = "true" ]; then
        echo "TEST_LIBFABRIC=true; installing distro RDMA packages (preserving efa.driver) and skipping DOCA repo"
        $SUDO apt-get -qq -y install \
            --reinstall libibverbs-dev rdma-core ibverbs-utils libibumad-dev \
            libnuma-dev librdmacm-dev ibverbs-providers
    elif [ -n "${DOCA_BASE_VERSION}" ] && dpkg --compare-versions "${DOCA_BASE_VERSION}" ge "${DOCA_SDK_VERSION}"; then
        echo "DOCA ${DOCA_BASE_VERSION} provided by base image; skipping DOCA repo add, SDK install, and RDMA reinstall"
    else
        if [ -n "${DOCA_BASE_VERSION}" ]; then
            echo "Base image ships DOCA ${DOCA_BASE_VERSION}, older than the pinned ${DOCA_SDK_VERSION}; upgrading it"
        fi
        # DOCA SDK packages already installed (none on a base without DOCA). They are
        # named in the SDK install below, so all of them move to the pinned version.
        DOCA_BASE_PKGS=$(dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' | awk '$1 == "ii" && $2 ~ /^(lib)?doca-sdk-/ {print $2}')
        ARCH_SUFFIX=$(if [ "${ARCH}" = "aarch64" ]; then echo "arm64"; else echo "amd64"; fi)
        MELLANOX_OS="$(. /etc/lsb-release; echo ${DISTRIB_ID}${DISTRIB_RELEASE} | tr A-Z a-z | tr -d .)"
        wget --tries=3 --waitretry=5 --no-verbose https://www.mellanox.com/downloads/DOCA/DOCA_v${DOCA_RELEASE}/host/doca-host_${DOCA_RELEASE}-${DOCA_HOST_BUILD}-${MELLANOX_OS}_${ARCH_SUFFIX}.deb -O ${BUILD_TMP}/doca-host.deb
        $SUDO dpkg -i ${BUILD_TMP}/doca-host.deb
        $SUDO apt-get update
        $SUDO apt-get upgrade -y
        $SUDO apt-get install -y --no-install-recommends doca-sdk-gpunetio libdoca-sdk-gpunetio-dev libdoca-sdk-verbs-dev libdoca-sdk-telemetry-exporter-dev collectx-clxapidev ${DOCA_BASE_PKGS}

        # Force reinstall of RDMA packages from DOCA repository
        # Reinstall needed to fix broken libibverbs-dev, which may lead to lack of Infiniband support.
        # Upgrade is not sufficient if the version is the same since apt skips the installation.
        $SUDO apt-get -qq -y install \
            --reinstall libibverbs-dev rdma-core ibverbs-utils libibumad-dev \
            libnuma-dev librdmacm-dev ibverbs-providers

        DOCA_SDK_VERSIONS=$(dpkg-query -W -f='${db:Status-Abbrev} ${Package} ${Version}\n' | awk '$1 == "ii" && $2 ~ /^(lib)?doca-sdk-/ {print $3}' | sort -u)
        if [ "${DOCA_SDK_VERSIONS}" != "${DOCA_SDK_VERSION}" ]; then
            echo "ERROR: the DOCA SDK packages are not all at ${DOCA_SDK_VERSION}:" ${DOCA_SDK_VERSIONS} >&2
            exit 1
        fi
    fi

    wget --tries=3 --waitretry=5 https://static.rust-lang.org/rustup/dist/${ARCH}-unknown-linux-gnu/rustup-init -O ${BUILD_TMP}/rustup-init
    chmod +x ${BUILD_TMP}/rustup-init
    ${BUILD_TMP}/rustup-init -y --default-toolchain 1.95.0

    wget --tries=3 --waitretry=5 "https://astral.sh/uv/install.sh" -O ${BUILD_TMP}/install_uv.sh
    chmod +x ${BUILD_TMP}/install_uv.sh
    ${BUILD_TMP}/install_uv.sh

    # Install Node Version Manager then Nodejs to install Azurite
    wget --tries=3 --waitretry=5 "https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.4/install.sh" -O ${BUILD_TMP}/install_nvm.sh
    chmod +x ${BUILD_TMP}/install_nvm.sh
    ${BUILD_TMP}/install_nvm.sh
    export NVM_DIR=${HOME}/.nvm
    [ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"
    nvm install --lts  # install nodejs
    # npm's fetch-retries don't cover a connection dropped mid-download
    for i in {1..3}; do
        npm install -g "azurite@${AZURITE_VER}" && break
        if [ "$i" = 3 ]; then
            echo "ERROR: failed to install azurite@${AZURITE_VER}" >&2
            exit 1
        fi
        echo "npm install azurite failed (attempt $i), retrying..." >&2
        sleep $((10 * i))
    done

    wget --tries=3 --waitretry=5 -O "${BUILD_TMP}/libfabric-${LIBFABRIC_VERSION#v}.tar.bz2" "https://github.com/ofiwg/libfabric/releases/download/${LIBFABRIC_VERSION}/libfabric-${LIBFABRIC_VERSION#v}.tar.bz2"
    tar xjf "${BUILD_TMP}/libfabric-${LIBFABRIC_VERSION#v}.tar.bz2" -C ${BUILD_TMP}
    rm "${BUILD_TMP}/libfabric-${LIBFABRIC_VERSION#v}.tar.bz2"
    ( \
      cd ${BUILD_TMP}/libfabric-* && \
      ./autogen.sh && \
      ./configure --prefix="${LIBFABRIC_INSTALL_DIR}" \
                  --disable-verbs \
                  --disable-psm3 \
                  --disable-opx \
                  --disable-usnic \
                  --disable-rstream \
                  --enable-efa && \
      make -j"$NPROC" && \
      make install && \
      $SUDO ldconfig && \
      cd .. && \
      rm -rf libfabric-*
    )

    NVCOMP_ARCH=$([ "$ARCH" = "aarch64" ] && echo linux-sbsa || echo linux-x86_64)
    $SUDO mkdir -p "${NVCOMP_INSTALL_DIR}"
    wget --tries=3 --waitretry=5 -O- "https://developer.download.nvidia.com/compute/nvcomp/redist/nvcomp/${NVCOMP_ARCH}/nvcomp-${NVCOMP_ARCH}-${NVCOMP_VERSION}_cuda13-archive.tar.xz" | $SUDO tar -xJ --strip-components=1 -C "${NVCOMP_INSTALL_DIR}"
    echo "${NVCOMP_INSTALL_DIR}/lib" | $SUDO tee /etc/ld.so.conf.d/nvcomp.conf
    $SUDO ldconfig

    ( \
      cd ${BUILD_TMP} && \
      git clone https://github.com/abseil/abseil-cpp.git && \
      cd abseil-cpp && \
      git fetch --depth 1 origin "${ABSL_TAG}" && \
      git checkout "${ABSL_TAG}" && \
      mkdir -p build && cd build && \
      cmake .. \
          "${DEPS_SANITIZE_CMAKE_ARGS[@]}" \
          -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
          -DCMAKE_INSTALL_LIBDIR=lib \
          -DCMAKE_BUILD_TYPE=Release \
          -DBUILD_SHARED_LIBS=ON \
          -DCMAKE_CXX_STANDARD=20 \
          -DABSL_PROPAGATE_CXX_STD=ON \
          -DABSL_ENABLE_INSTALL=ON && \
      make -j"$NPROC" && \
      make install && \
      $SUDO ldconfig && \
      cd ${BUILD_TMP} && \
      rm -rf abseil-cpp \
    )

    ( \
      cd ${BUILD_TMP} && \
      git clone --recurse-submodules -b "${GRPC_TAG}" --depth 1 --shallow-submodules https://github.com/grpc/grpc && \
      cd grpc && \
      mkdir -p cmake/build && \
      cd cmake/build && \
      cmake ../.. \
          "${DEPS_SANITIZE_CMAKE_ARGS[@]}" \
          -DgRPC_INSTALL=ON \
          -DgRPC_BUILD_TESTS=OFF \
          -DBUILD_SHARED_LIBS=ON \
          -DCMAKE_CXX_STANDARD=20 \
          -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
          -DCMAKE_INSTALL_LIBDIR=lib \
          -DCMAKE_PREFIX_PATH="${INSTALL_DIR}" \
          -Dabsl_DIR="${INSTALL_DIR}/lib/cmake/absl" \
          -DgRPC_SSL_PROVIDER=package \
          -DgRPC_ABSL_PROVIDER=package \
          -DgRPC_PROTOBUF_PROVIDER=module \
          -DgRPC_ZLIB_PROVIDER=package && \
      make -j"$NPROC" && \
      make install && \
      $SUDO ldconfig && \
      cd ${BUILD_TMP} && \
      rm -rf grpc \
    )

    ( \
      cd ${BUILD_TMP} && \
      git clone --depth 1 https://github.com/etcd-cpp-apiv3/etcd-cpp-apiv3.git && \
      cd etcd-cpp-apiv3 && \
      sed -i '/^find_dependency(cpprestsdk)$/d' etcd-cpp-api-config.in.cmake && \
      mkdir build && cd build && \
      cmake .. \
          "${DEPS_SANITIZE_CMAKE_ARGS[@]}" \
          -DBUILD_ETCD_CORE_ONLY=ON \
          -DCMAKE_BUILD_TYPE=Release \
          -DETCD_CMAKE_CXX_STANDARD=20 \
          -DCMAKE_CXX_STANDARD=20 \
          -DCMAKE_INSTALL_PREFIX="${INSTALL_DIR}" \
          -DCMAKE_INSTALL_LIBDIR=lib \
          -DCMAKE_PREFIX_PATH="${INSTALL_DIR}" && \
      make -j"$NPROC" && \
      make install && \
      $SUDO ldconfig \
    )

    ( \
      cd ${BUILD_TMP} && \
      git clone --recurse-submodules --depth 1 --shallow-submodules https://github.com/aws/aws-sdk-cpp.git --branch 1.11.760 && \
      mkdir aws_sdk_build && \
      cd aws_sdk_build && \
      cmake ../aws-sdk-cpp/ -DCMAKE_BUILD_TYPE=Release -DBUILD_ONLY="s3;s3-crt" -DENABLE_TESTING=OFF -DCMAKE_CXX_STANDARD=20 -DCMAKE_INSTALL_PREFIX=/usr/local && \
      make -j"$NPROC" && \
      $SUDO make install && \
      cd .. && \
      rm -rf aws_sdk_build aws-sdk-cpp
    )

    ( \
      cd ${BUILD_TMP} && \
      git clone https://github.com/nvidia/gusli.git && \
      cd gusli && \
      $SUDO make all CXX="g++ -std=c++20" BUILD_RELEASE=1 BUILD_FOR_UNITEST=0 VERBOSE=1 ALLOW_USE_URING=1 && \
      $SUDO ldconfig && \
      cd .. && \
      $SUDO rm -rf gusli
    )

    ( \
      cd ${BUILD_TMP} && \
      MOONCAKE_VERSION="${MOONCAKE_VERSION:-v0.3.14}" && \
      echo "MOONCAKE_VERSION: ${MOONCAKE_VERSION}" && \
      git clone --depth 1 --branch "${MOONCAKE_VERSION}" https://github.com/kvcache-ai/Mooncake.git && \
      cd Mooncake && \
      sed -i '/liburing-dev/d' dependencies.sh && \
      sed -i 's/^\([[:space:]]*\)install_go$/\1true/' dependencies.sh && \
      $SUDO bash dependencies.sh -y && \
      mkdir build && cd build && \
      cmake .. -DBUILD_SHARED_LIBS=ON -DWITH_STORE=OFF -DWITH_STORE_RUST=OFF -G Ninja && \
      ninja -j"$NPROC" && \
      $SUDO ninja install && \
      $SUDO ldconfig && \
      cd .. && \
      rm -rf Mooncake &&
      # Mooncake's dependencies.sh pulls libboost-mpi and openmpi, which conflict
      # with the MPI/UCX from the base image. Remove them after the mooncake build.
      ($SUDO apt-get purge -y 'libopenmpi*' 'libboost-mpi*' 'libboost-graph-parallel*' \
        openmpi-bin openmpi-common libcoarrays-openmpi-dev libcaf-openmpi-3t64 || true) &&
      $SUDO ldconfig
    )

    ( \
      cd ${BUILD_TMP} &&
      git clone --depth 1 https://github.com/google/gtest-parallel.git &&
      mkdir -p ${INSTALL_DIR}/bin &&
      cp ${BUILD_TMP}/gtest-parallel/* ${INSTALL_DIR}/bin/
    )

    ( \
      cd ${BUILD_TMP} && \
      df -h && \
      curl -sL https://aka.ms/InstallAzureCLIDeb | $SUDO bash && \
      git clone --depth 1 https://github.com/Azure/azure-sdk-for-cpp.git --branch  azure-storage-blobs_12.15.0 && \
      cd azure-sdk-for-cpp/ && \
      mkdir build && cd build && \
      AZURE_SDK_DISABLE_AUTO_VCPKG=1 cmake .. -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX=/usr/local -DDISABLE_AMQP=ON -DDISABLE_AZURE_CORE_OPENTELEMETRY=ON -DCMAKE_CXX_STANDARD=20 && \
      cmake --build . --parallel "$NPROC" --target azure-storage-blobs azure-identity && \
      $SUDO cmake --install sdk/core && \
      $SUDO cmake --install sdk/storage/azure-storage-common && \
      $SUDO cmake --install sdk/storage/azure-storage-blobs && \
      $SUDO cmake --install sdk/identity
    )
fi # PRE_INSTALLED_ENV end

if [ -n "$PRE_INSTALLED_UCX_ENV" ]; then
    echo "PRE_INSTALLED_UCX_ENV is set, skipping UCX compilation"
else
    if $HAS_GPU && test -d "$CUDA_HOME"; then
       ( \
        cd ${BUILD_TMP} && \
        git clone https://github.com/uccl-project/uccl.git && \
        cd uccl && git checkout -q "${UCCL_COMMIT_SHA}" && \
        cd p2p && \
        make -j"$NPROC" && \
        $SUDO make install && \
        $SUDO ldconfig
        )
    else
        echo "No NVIDIA GPU(s) detected. Skipping UCCL installation."
    fi
    git clone https://github.com/openucx/ucx.git ${BUILD_TMP}/ucx
    ( \
    cd ${BUILD_TMP}/ucx && \
    git checkout "${UCX_VERSION}" && \
    ./autogen.sh && \
    ./contrib/configure-release-mt \
            --prefix="${UCX_INSTALL_DIR}" \
            --enable-shared \
            --disable-static \
            --disable-doxygen-doc \
            --enable-optimizations \
            --without-avx \
            --enable-cma \
            --enable-devel-headers \
            --with-verbs \
            --with-dm \
            --without-gdrcopy \
            --with-efa \
            ${UCX_CUDA_BUILD_ARGS} && \
          make -j"$NPROC" && \
          make -j install-strip && \
          if awk -F'[ .]+' 'BEGIN { ok = 0 } /^Version:/ { ok = ($2 > 1 || ($2 == 1 && $3 >= 24)) } END { exit !ok }' ucx.pc; then \
              test -f "${UCX_INSTALL_DIR}/etc/ucx/ucx.conf" && \
              printf '\n[NIXL]\nUCX_MEM_EVENTS=n\nUCX_MEMTYPE_CACHE=y\n' >> "${UCX_INSTALL_DIR}/etc/ucx/ucx.conf"; \
          fi && \
          $SUDO ldconfig \
    )
fi # PRE_INSTALLED_UCX_ENV end

if [ -n "$DOCA_KV_ENV" ]; then
    echo "DOCA_KV_ENV is set, installing DOCA KV"
    # libb2 is a DOCA_MEMOS plugin dependency. liburing is held for the meson wrap;
    # DOCA KV needs the system one.
    $SUDO apt-get -qq install -y --no-install-recommends --allow-change-held-packages liburing2 liburing-dev libb2-dev
    # DOCA 3.6 is the first release with the doca_kv_* API the plugin uses. Every DOCA
    # SDK package moves to it, so no 3.5 library is left to link against 3.6's doca-common.
    DOCA_OS=$(. /etc/os-release && echo "${ID}${VERSION_ID}")
    DOCA_REPO_ARCH=$([ "$ARCH" = "aarch64" ] && echo arm64-sbsa || echo x86_64)
    DOCA_REPO="https://artifactory.nvidia.com/artifactory/sw-ete-infra-mlnx-repo-remote/doca/${DOCA_RELEASE}/${DOCA_OS}/${DOCA_REPO_ARCH}"
    curl -fsSL --retry 3 "${DOCA_REPO}/doca_keyring.gpg" | $SUDO tee /usr/share/keyrings/doca-3.6.gpg >/dev/null
    echo "deb [signed-by=/usr/share/keyrings/doca-3.6.gpg] ${DOCA_REPO} ./" | $SUDO tee /etc/apt/sources.list.d/doca-3.6.list
    $SUDO apt-get -qq update
    DOCA_PKGS=$(dpkg-query -W -f='${db:Status-Abbrev} ${Package}\n' | awk '$1 == "ii" && $2 ~ /^(lib)?doca-sdk-/ {print $2}')
    $SUDO apt-get -qq install -y --no-install-recommends --allow-change-held-packages libdoca-sdk-kv-dev ${DOCA_PKGS}
    DOCA_VERSIONS=$(pkg-config --modversion doca-common doca-kv doca-gpunetio doca-verbs doca-telemetry-exporter | sort -u)
    if [ "$(echo "${DOCA_VERSIONS}" | wc -l)" != 1 ]; then
        echo "ERROR: the DOCA libraries resolve to different versions:" ${DOCA_VERSIONS} >&2
        exit 1
    fi
fi

$SUDO rm -rf ${BUILD_TMP}

# Disabling CUDA IPC not to use NVLINK, as it slows down local
# UCX transfers and can cause contention with local collectives.
export UCX_TLS=^cuda_ipc

if [ -n "$PRE_INSTALLED_NIXL_ENV" ]; then
    echo "PRE_INSTALLED_NIXL_ENV is set, skipping compilation"
else
    if [ "${BUILD_NIXL_EP}" = "true" ]; then
        EXTRA_BUILD_ARGS="${EXTRA_BUILD_ARGS} -Dbuild_nixl_ep=true"
    fi
    # Build the GPUNETIO device API with DOCA 3.5+, so CI compiles it and nixlbench runs it.
    if pkg-config --atleast-version=3.5 doca-gpunetio 2>/dev/null; then
        EXTRA_BUILD_ARGS="${EXTRA_BUILD_ARGS} -Dgpunetio_device_api=enabled"
    fi
    if [ "${BUILD_NIXL_EP_RUNTIME:-false}" = "true" ]; then
        EXTRA_BUILD_ARGS="${EXTRA_BUILD_ARGS} -Dbuild_nixl_ep_runtime=true"
    fi
    EXTRA_BUILD_ARGS="${EXTRA_BUILD_ARGS} -Denable_gpudirect_tcpxo_hw=false"
    # When NIXL_PYTHON is set (currently only by test-dl-ep-matrix.yaml), build and
    # install NIXL EP against vLLM's Python/Torch venv to prevent ABI mismatches.
    # Only NIXL's Meson build uses this venv; dependency builds keep system Python.
    # Other jobs leave NIXL_PYTHON_ARGS empty and keep the existing build behavior.
    NIXL_PYTHON_ARGS=()
    NIXL_PYTHON_NATIVE_FILE=""
    if [ -n "${NIXL_PYTHON:-}" ]; then
        if [ ! -x "${NIXL_PYTHON}" ]; then
            echo "ERROR: NIXL_PYTHON is not executable: ${NIXL_PYTHON}" >&2
            exit 1
        fi
        NIXL_PYTHON_NATIVE_FILE=$(mktemp)
        printf "[binaries]\npython = '%s'\n" "${NIXL_PYTHON}" > "${NIXL_PYTHON_NATIVE_FILE}"
        NIXL_PYTHON_ARGS=(--native-file "${NIXL_PYTHON_NATIVE_FILE}" -Dpython.install_env=venv)
    fi
    # WQS SDK: a real one given by WQS_INC_PATH/WQS_LIB_PATH takes priority; otherwise the wqs_mock
    # built above into INSTALL_DIR. Flags are always passed, so a broken mock install fails the
    # build instead of silently skipping the plugin.
    if [ -n "${WQS_INC_PATH}${WQS_LIB_PATH}" ]; then
        WQS_BUILD_ARGS="-Dwqs_inc_path=${WQS_INC_PATH} -Dwqs_lib_path=${WQS_LIB_PATH}"
    else
        WQS_BUILD_ARGS="-Dwqs_inc_path=${INSTALL_DIR}/include -Dwqs_lib_path=${INSTALL_DIR}/lib"
    fi
    # shellcheck disable=SC2086
    meson setup "${NIXL_PYTHON_ARGS[@]}" ${NIXL_BUILD_DIR} --prefix=${INSTALL_DIR} -Ducx_path=${UCX_INSTALL_DIR} -Dbuild_docs=true -Drust=false ${EXTRA_BUILD_ARGS} ${WQS_BUILD_ARGS} -Dlibfabric_path="${LIBFABRIC_INSTALL_DIR}" -Dnvcomp_path="${NVCOMP_INSTALL_DIR}" --buildtype=debug
    ninja -j"$NPROC" -C ${NIXL_BUILD_DIR} && ninja -j"$NPROC" -C ${NIXL_BUILD_DIR} install
    if [ -n "${NIXL_PYTHON_NATIVE_FILE}" ]; then
        rm -f "${NIXL_PYTHON_NATIVE_FILE}"
    fi
    mkdir -p dist && cp ${NIXL_BUILD_DIR}/src/bindings/python/nixl-meta/nixl-*.whl dist/

    # TODO(kapila): Copy the nixl.pc file to the install directory if needed.
    # cp ${BUILD_DIR}/nixl.pc ${INSTALL_DIR}/lib/pkgconfig/nixl.pc

    cd benchmark/nixlbench
    if ! meson setup ${NIXLBENCH_BUILD_DIR} -Dnixl_path=${INSTALL_DIR} -Dprefix=${INSTALL_DIR}; then
        cat "${NIXLBENCH_BUILD_DIR}/meson-logs/meson-log.txt"
        exit 1
    fi
    # GPU CI expects the device GET path when DOCA is available. Keep failures visible:
    # a failed optional compiler probe otherwise only disables the feature in the summary.
    if $HAS_GPU && pkg-config --atleast-version=3.5 doca-gpunetio 2>/dev/null; then
        if ! meson introspect --targets "${NIXLBENCH_BUILD_DIR}" | grep -F -- '-DNIXLBENCH_GPUNETIO_DEVICE_API' >/dev/null; then
            cat "${NIXLBENCH_BUILD_DIR}/meson-logs/meson-log.txt"
            echo "GPUNETIO Device API compiler probe failed; see the compiler output above" >&2
            exit 1
        fi
    fi
    ninja -j"$NPROC" -C ${NIXLBENCH_BUILD_DIR} && ninja -j"$NPROC" -C ${NIXLBENCH_BUILD_DIR} install

    # nixlbench's meson.build skips tests/ in release builds. Build the WQS mock integration test
    # (tests/wqs_integration_test.cpp) from a separate debug build dir and install only its binary,
    # so the release nixlbench installed above is the one the test drives.
    if [ -f tests/wqs_integration_test.cpp ]; then
        meson setup ${NIXLBENCH_BUILD_DIR}_tests -Dnixl_path=${INSTALL_DIR} -Dprefix=${INSTALL_DIR} --buildtype=debug
        # The target exists only when GoogleTest was found; a compile error still fails the build.
        nixlbench_targets=$(meson introspect --targets ${NIXLBENCH_BUILD_DIR}_tests)
        if grep -Eq '"name": ?"nixlbench_tests"' <<< "${nixlbench_targets}"; then
            ninja -j"$NPROC" -C ${NIXLBENCH_BUILD_DIR}_tests tests/nixlbench_tests
            cp ${NIXLBENCH_BUILD_DIR}_tests/tests/nixlbench_tests ${INSTALL_DIR}/bin/
        else
            echo "nixlbench_tests target not defined (GoogleTest missing?); skipping WQS integration test build"
        fi
    fi
fi
