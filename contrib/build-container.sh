#!/bin/bash

# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

SOURCE_DIR=$(dirname "$(readlink -f "$0")")
BUILD_CONTEXT=$(dirname "$(readlink -f "$SOURCE_DIR")")
DOCKER_FILE="${SOURCE_DIR}/Dockerfile"
WEBRTC_DOCKER_FILE="${SOURCE_DIR}/Dockerfile.webrtc"
commit_id=$(git rev-parse --short HEAD)

# Get latest TAG and add COMMIT_ID for dev
latest_tag=$(git describe --tags --abbrev=0 $(git rev-list --tags --max-count=1 main) | sed 's/^v//') || true
if [[ -z ${latest_tag} ]]; then
    latest_tag="0.0.1"
    echo "No git release tag found, setting to unknown version: ${latest_tag}"
fi
VERSION=v$latest_tag.dev.$commit_id

# Unset by default (not a generic fallback): different Dockerfiles declare
# their own BASE_IMAGE/BASE_IMAGE_TAG ARG defaults (e.g. Dockerfile.manylinux
# needs an el8/ubi8 image for cuObject support), and those must win when the
# caller doesn't override them with --base-image/--base-image-tag.
BASE_IMAGE=${BASE_IMAGE:-}
BASE_IMAGE_TAG=${BASE_IMAGE_TAG:-}
MANYLINUX_IMAGE=quay.io/pypa/manylinux_2_28
MANYLINUX_IMAGE_TAG=2026.06.06-1
WEBRTC_DEFAULT_IMAGE_REF="webrtc:ubuntu22"
ARCH=$(uname -m)
[ "$ARCH" = "arm64" ] && ARCH="aarch64"
WHL_BASE=manylinux_2_39
WHL_PLATFORM=${WHL_BASE}_${ARCH}
WHL_PYTHON_VERSIONS=""
UCX_REPO=${UCX_REPO:-https://github.com/openucx/ucx.git}
UCX_REF=${UCX_REF:-v1.24.x}
UCX_SONAME_SUFFIX=${UCX_SONAME_SUFFIX:-}
PRIVATE_UCX_SONAME_SUFFIX="nixl"
BUILD_NIXL_EP=${BUILD_NIXL_EP:-true}
BUILD_NIXL_EP_RUNTIME=${BUILD_NIXL_EP_RUNTIME:-false}
BUILD_NIXL_EP_SET="false"
OS="ubuntu24"
NPROC=${NPROC:-$(nproc)}
GRPC_NPROC=${GRPC_NPROC:-$(nproc)}
BUILD_TYPE="release"
# ROCm X.Y.Z for the manylinux wheel build. Setting it builds a ROCm wheel
# instead of a CUDA one, for that ROCm release only: the backend package is
# named nixl_rocm<X>_<Y>.
ROCM_VERSION=""
WHL_BASE_SET="false"
PROXY_CA_CERT=""
WHEEL_OUTPUT_DIR=""
BUILD_INFINIA="false"
INFINIA_LIBS_IMAGE="il.artifactory.nvidia.com/sw-nbu-swx-nixl-docker-local/static/infinia-libs:v2.5.0-rcx.1"
APT_MIRROR=""
BUILD_UCX_SPCX_PLUGIN="false"
UCX_SPCX_PLUGIN_REF="v0.4.x"
UCX_SPCX_PLUGIN_INSTALL=""
BUILD_OPTIONS_FILE=""

ENABLE_GPUDIRECT_TCPXO_HW="false"
FASTRAK_RXDM_URI=""
DXS_CLIENT_URI=""

get_options() {
    while :; do
        case $1 in
        -h | -\? | --help)
            show_help
            exit
            ;;
        --base-image)
            if [ "$2" ]; then
                BASE_IMAGE="$2"
                shift
            else
                missing_requirement $1
            fi
        ;;
        --base-image-tag)
            if [ "$2" ]; then
                BASE_IMAGE_TAG=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --wheel-base)
            if [ "$2" ]; then
                WHL_BASE=$2
                WHL_BASE_SET="true"
                shift
            else
                missing_requirement $1
            fi
            ;;
        --os)
            if [ "$2" ]; then
                OS=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --apt-mirror)
            if [ "$2" ]; then
                APT_MIRROR=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --no-cache)
            NO_CACHE=" --no-cache"
            ;;
        --build-type)
            if [ "$2" ]; then
                BUILD_TYPE=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --tag)
            if [ "$2" ]; then
                TAG="--tag $2"
                shift
            else
                missing_requirement $1
            fi
            ;;
        --webrtc-tag)
            if [ "$2" ]; then
                WEBRTC_IMAGE_REF="$2"
                WEBRTC_TAG=("--tag" "$2")
                shift
            else
                missing_requirement $1
            fi
            ;;
        --dockerfile)
            if [ "$2" ]; then
                DOCKER_FILE="$2"
                shift
            else
                missing_requirement $1
            fi
            ;;
        --python-versions)
            if [ "$2" ]; then
                WHL_PYTHON_VERSIONS=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --torch-versions)
            if [ "$2" ]; then
                WHL_TORCH_VERSIONS=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --rocm-version)
            if [ "$2" ]; then
                ROCM_VERSION=$2
                shift
            else
                missing_requirement "$1"
            fi
            ;;
        --proxy-ca-cert)
            if [ "$2" ]; then
                PROXY_CA_CERT=$2
                shift
            else
                missing_requirement "$1"
            fi
            ;;
        --wheel-output-dir)
            if [ "$2" ]; then
                WHEEL_OUTPUT_DIR=$2
                shift
            else
                missing_requirement "$1"
            fi
            ;;
        --manylinux-image)
            if [ "$2" ]; then
                MANYLINUX_IMAGE=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --manylinux-image-tag)
            if [ "$2" ]; then
                MANYLINUX_IMAGE_TAG=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --ucx-repo)
            if [ "$2" ]; then
                UCX_REPO=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --ucx-ref)
            if [ "$2" ]; then
                UCX_REF=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --ucx-soname-suffix)
            if [ "$2" ]; then
                UCX_SONAME_SUFFIX=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --private-ucx)
            UCX_SONAME_SUFFIX=${UCX_SONAME_SUFFIX:-$PRIVATE_UCX_SONAME_SUFFIX}
            ;;
        --build-nixl-ep)
            BUILD_NIXL_EP=true
            BUILD_NIXL_EP_SET="true"
            ;;
        --build-nixl-ep-runtime)
            BUILD_NIXL_EP_RUNTIME=true
            BUILD_NIXL_EP_SET="true"
            ;;
        --disable-device-apis)
            BUILD_NIXL_EP=false
            BUILD_NIXL_EP_RUNTIME=false
            ;;
        --build-ucx-spcx-plugin)
            BUILD_UCX_SPCX_PLUGIN="true"
            ;;
        --ucx-spcx-plugin-ref)
            if [ "$2" ]; then
                UCX_SPCX_PLUGIN_REF=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --ucx-spcx-plugin-install)
            if [ "$2" ]; then
                UCX_SPCX_PLUGIN_INSTALL=$2
                BUILD_UCX_SPCX_PLUGIN="true"
                shift
            else
                missing_requirement $1
            fi
            ;;
        --arch)
            if [ "$2" ]; then
                ARCH=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --wheel-base-image)
            if [ "$2" ]; then
                WHEEL_BASE_IMAGE=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --build-infinia)
            BUILD_INFINIA="true"
            ;;
        --infinia-image)
            if [ "$2" ]; then
                INFINIA_LIBS_IMAGE=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --build-options-file)
            if [ "$2" ]; then
                BUILD_OPTIONS_FILE=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --enable-gpudirect-tcpxo-hw)
            if [[ "${2:-}" == "true" || "${2:-}" == "false" ]]; then
                ENABLE_GPUDIRECT_TCPXO_HW="$2"
                shift
            else
                ENABLE_GPUDIRECT_TCPXO_HW="true"
            fi
            ;;
        --rxdm-uri)
            if [ "$2" ]; then
                FASTRAK_RXDM_URI=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --dxs-uri)
            if [ "$2" ]; then
                DXS_CLIENT_URI=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --)
            shift
            break
            ;;
         -?*)
            error 'ERROR: Unknown option: ' $1
            ;;
         ?*)
            error 'ERROR: Unknown option: ' $1
            ;;
        *)
            break
            ;;
        esac
        shift
    done

    if [[ $OS == "ubuntu22" ]]; then
        BASE_IMAGE=nvidia/cuda
        BASE_IMAGE_TAG=13.5.1-devel-ubuntu22.04
        WHL_BASE=${WHL_BASE:-manylinux_2_34}
        DEFAULT_PYTHON_VERSION="3.10"
        WHL_PYTHON_VERSIONS="${WHL_PYTHON_VERSIONS:-3.10}"
    fi

    if [ "$ARCH" != "x86_64" ] && [ "$ENABLE_GPUDIRECT_TCPXO_HW" = "true" ]; then
        echo "WARNING: GPUDirect-TCPXO hardware support (RxDM/DXS + CUDA) is only supported on x86_64; forcing --enable-gpudirect-tcpxo-hw false on ${ARCH}" >&2
        ENABLE_GPUDIRECT_TCPXO_HW="false"
    fi

    WHL_PYTHON_VERSIONS="${WHL_PYTHON_VERSIONS:-3.12}"
    WHL_PLATFORM=${WHL_BASE}_${ARCH}

    if [ -z "$TAG" ]; then
        TAG="--tag nixl:${VERSION}"
    fi
    # A pre-built wheel_base already contains WebRTC.
    if [ "$ENABLE_GPUDIRECT_TCPXO_HW" != "true" ] || [ -n "$WHEEL_BASE_IMAGE" ]; then
        WEBRTC_IMAGE_REF="scratch"
    elif [ "${#WEBRTC_TAG[@]}" -eq 0 ]; then
        WEBRTC_IMAGE_REF="${WEBRTC_DEFAULT_IMAGE_REF}"
        WEBRTC_TAG=("--tag" "${WEBRTC_IMAGE_REF}")
    fi
}

show_build_options() {
    echo ""
    echo "Building NIXL Image"
    echo "Image Tag: ${TAG}"
    echo "Build Context: ${BUILD_CONTEXT}"
    # Each component is overridden independently; whichever is unset comes
    # from the Dockerfile's own ARG default.
    echo "Base Image: ${BASE_IMAGE:-<Dockerfile default>}:${BASE_IMAGE_TAG:-<Dockerfile default>}"
    echo "Container arch: ${ARCH}"
    echo "Python Versions for wheel build: ${WHL_PYTHON_VERSIONS}"
    echo "Wheel Platform: ${WHL_PLATFORM}"
    if [ -n "$ROCM_VERSION" ]; then
        echo "GPU stack: ROCm ${ROCM_VERSION}"
    fi
    echo "UCX Repo: ${UCX_REPO}"
    echo "UCX Ref: ${UCX_REF}"
    if [ -n "$UCX_SONAME_SUFFIX" ]; then
        echo "UCX SONAME suffix: ${UCX_SONAME_SUFFIX}"
        echo "UCX module deepbind: Enabled"
    else
        echo "UCX SONAME suffix: Disabled"
        echo "UCX module deepbind: Disabled"
    fi
    echo "Build NIXL EP v1: $BUILD_NIXL_EP"
    echo "Build NIXL EP runtime: $BUILD_NIXL_EP_RUNTIME"
    if [ "$BUILD_INFINIA" = "true" ]; then
        echo "Infinia DDN plugin: Enabled (image: ${INFINIA_LIBS_IMAGE})"
    else
        echo "Infinia DDN plugin: Disabled"
    fi
    if [ "$BUILD_UCX_SPCX_PLUGIN" = "true" ]; then
        echo "UCX spcx plugin: Enabled (ref: ${UCX_SPCX_PLUGIN_REF})"
    else
        echo "UCX spcx plugin: Disabled"
    fi
    echo "Build Type: ${BUILD_TYPE}"
    echo "GPUDirect-TCPXO HW enabled: ${ENABLE_GPUDIRECT_TCPXO_HW}"
}

# UCX_REF is often a floating branch/tag (e.g. v1.22.x), so the same ref can
# resolve to a different commit on different days. Resolve it to the exact
# commit for the options file; the Docker build itself still clones UCX_REF
# as-is and re-resolves it independently.
resolve_ucx_sha() {
    local sha
    if [[ "$UCX_REF" =~ ^[a-f0-9]{8,40}$ ]]; then
        sha="${UCX_REF:0:8}"
    else
        # ^{} (last line) peels annotated tags down to the commit they point at.
        sha="$(timeout 30 git ls-remote "$UCX_REPO" "$UCX_REF" "$UCX_REF^{}" | tail -n1 | cut -c1-8)"
    fi
    [ -n "$sha" ] || error "ERROR:" "cannot resolve UCX_REF=$UCX_REF against $UCX_REPO"
    echo "$sha"
}

# Machine-readable counterpart to show_build_options(), written only when
# --build-options-file is passed. Consumed by CI to attach the resolved
# build config (base image, UCX ref, plugin flags, ...) as Artifactory
# properties on the published wheels.
write_build_options_file() {
    local ucx_sha
    ucx_sha="$(resolve_ucx_sha)" || exit 1
    cat > "$BUILD_OPTIONS_FILE" <<EOF
BASE_IMAGE="${BASE_IMAGE}"
BASE_IMAGE_TAG="${BASE_IMAGE_TAG}"
ARCH="${ARCH}"
UCX_REPO="${UCX_REPO}"
UCX_REF="${UCX_REF}"
UCX_SHA="${ucx_sha}"
UCX_SONAME_SUFFIX="${UCX_SONAME_SUFFIX}"
BUILD_NIXL_EP="${BUILD_NIXL_EP}"
BUILD_NIXL_EP_RUNTIME="${BUILD_NIXL_EP_RUNTIME}"
BUILD_INFINIA="${BUILD_INFINIA}"
INFINIA_LIBS_IMAGE="${INFINIA_LIBS_IMAGE}"
BUILD_UCX_SPCX_PLUGIN="${BUILD_UCX_SPCX_PLUGIN}"
UCX_SPCX_PLUGIN_REF="${UCX_SPCX_PLUGIN_REF}"
BUILD_TYPE="${BUILD_TYPE}"
ENABLE_GPUDIRECT_TCPXO_HW="${ENABLE_GPUDIRECT_TCPXO_HW}"
WHL_PYTHON_VERSIONS="${WHL_PYTHON_VERSIONS}"
WHL_PLATFORM="${WHL_PLATFORM}"
TAG="${TAG}"
EOF
    if [ -n "$ROCM_VERSION" ]; then
        cat >> "$BUILD_OPTIONS_FILE" <<EOF
GPU_STACK="rocm"
ROCM_VERSION="${ROCM_VERSION}"
EOF
    fi
}

show_help() {
    echo "usage: build-container.sh"
    echo "  [--base base image]"
    echo "  [--base-image-tag base image tag]"
    echo "  [--wheel-base base platform for wheel builds]"
    echo "  [--no-cache disable docker build cache]"
    echo "  [--os [ubuntu24|ubuntu22] to select Ubuntu version]"
    echo "  [--build-type [debug|release] to select build type (default: release)]"
    echo "  [--tag tag for image]"
    echo "  [--webrtc-tag tag for the intermediate WebRTC image (default: ${WEBRTC_DEFAULT_IMAGE_REF})]"
    echo "  [--python-versions python versions to build for, comma separated]"
    echo "  [--ucx-repo ucx git repository URL]"
    echo "  [--ucx-ref ucx git reference (branch, tag, or sha)]"
    echo "  [--ucx-soname-suffix suffix to pass to UCX --with-soname-suffix]"
    echo "  [--private-ucx shortcut for --ucx-soname-suffix ${PRIVATE_UCX_SONAME_SUFFIX}; requires a UCX ref with --with-soname-suffix and --enable-module-deepbind]"
    echo "  [--build-nixl-ep build NIXL EP v1 (default: enabled; set BUILD_NIXL_EP=false or pass --disable-device-apis to disable)]"
    echo "  [--build-nixl-ep-runtime build the NIXL EP v2 runtime (requires CUDA 13; default: disabled)]"
    echo "  [--disable-device-apis disable device API Python/EP builds (NIXL EP v1 and NIXL EP v2 runtime)]"
    echo "  [--build-ucx-spcx-plugin build the UCX spcx external plugin (requires NIXL_SPCX_PLUGIN_REPO_URL in the environment and git access to it) (requires --dockerfile contrib/Dockerfile or contrib/Dockerfile.manylinux; bundled into the wheel only on the manylinux path)]"
    echo "  [--ucx-spcx-plugin-ref git ref of ucx-spcx-plugin to build (default: ${UCX_SPCX_PLUGIN_REF})]"
    echo "  [--ucx-spcx-plugin-install directory holding a pre-built plugin module to install instead of building one (implies --build-ucx-spcx-plugin; no gitlab credentials needed)]"
    echo "  [--arch [x86_64|aarch64] to select target architecture]"
    echo "  [--dockerfile path to a dockerfile to use]"
    echo "  [--torch-versions torch versions to build for, comma separated (default: uses Dockerfile ARG default)]"
    echo "  [--rocm-version ROCm X.Y.Z, e.g. 10.1.0: build the manylinux wheel for that ROCm release instead of for CUDA; x86_64 only, and defaults --wheel-base to manylinux_2_28]
  [--proxy-ca-cert optional root CA certificate (PEM file) of a TLS-intercepting proxy, passed to the manylinux wheel build as the proxy_ca secret; the build is unchanged without it]
  [--wheel-output-dir directory to write the manylinux wheels to instead of creating an image (BuildKit local output)]
  [--manylinux-image PyPA manylinux image prefix (default: ${MANYLINUX_IMAGE})]
  [--manylinux-image-tag pinned PyPA manylinux image tag (default: ${MANYLINUX_IMAGE_TAG})]"
    echo "  [--wheel-base-image pre-built wheel base image URL; skips wheel_base stage and builds only the wheel stage; must contain WebRTC for --enable-gpudirect-tcpxo-hw]"
    echo "  [--build-infinia build and bundle the Infinia DDN plugin (requires --dockerfile contrib/Dockerfile.manylinux; il.artifactory.nvidia.com must be reachable)]"
    echo "  [--infinia-image full image reference for infinia-libs (default: ${INFINIA_LIBS_IMAGE})]"
    echo "  [--apt-mirror base URL of an apt mirror to use instead of the public Ubuntu archive]"
    echo "  [--build-options-file path to write the resolved build options as KEY=VALUE lines]"
    echo "  [DOCKER_BUILD_EXTRA_ARGS env var: extra arguments passed through to docker build, e.g. --secret id=ghconfig,src=<file>; word-split, so paths with spaces are not supported]"
    echo "  [--enable-gpudirect-tcpxo-hw [true|false] build GPUDirect-TCPXO with hardware support (RxDM/DXS + WebRTC + CUDA) (default: ${ENABLE_GPUDIRECT_TCPXO_HW})]"
    echo "  [--rxdm-uri URI to fastrak-rxdm]"
    echo "  [--dxs-uri URI to dxs-client]"
    exit 0
}

missing_requirement() {
    error "ERROR: $1 requires an argument."
}

error() {
    printf '%s %s\n' "$1" "$2" >&2
    exit 1
}

WEBRTC_TAG=()
get_options "$@"

if [ -d "$NIXL_DIR/build" ]; then
    echo "Please delete the build directory before creating container"
    exit 1
fi

if [ -n "$ROCM_VERSION" ]; then
    # Ask the dockerfile itself rather than matching paths, as for the spcx flag.
    if ! grep -q '^ARG GPU_STACK' "$DOCKER_FILE"; then
        error "ERROR:" "--rocm-version requires a dockerfile that supports ROCm (contrib/Dockerfile.manylinux); $DOCKER_FILE does not"
    fi
    if [ "$ARCH" != "x86_64" ]; then
        error "ERROR:" "--rocm-version is only supported on x86_64 (requested arch: $ARCH)"
    fi
    if ! [[ "$ROCM_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
        error "ERROR:" "invalid --rocm-version '$ROCM_VERSION' (expected X.Y.Z)"
    fi
    if [ -n "$WHL_TORCH_VERSIONS" ]; then
        error "ERROR:" "--torch-versions cannot be used with --rocm-version (it selects the PyTorch versions nixl_ep is built against, and nixl_ep is CUDA-only)"
    fi
    if [ "$BUILD_NIXL_EP_SET" = "true" ]; then
        error "ERROR:" "--build-nixl-ep and --build-nixl-ep-runtime cannot be used with --rocm-version (nixl_ep is CUDA-only)"
    fi
    # On by default for CUDA.
    BUILD_NIXL_EP="false"
    BUILD_NIXL_EP_RUNTIME="false"
    # ROCm supports distributions with glibc older than 2.39 (EL9, Ubuntu 22.04).
    if [ "$WHL_BASE_SET" = "false" ]; then
        WHL_BASE=manylinux_2_28
        WHL_PLATFORM=${WHL_BASE}_${ARCH}
    fi
fi

# Options of docker build that hold a path of the caller's. An array, unlike
# BUILD_ARGS, keeps a path with spaces in it one argument.
DOCKER_PATH_ARGS=()

if [ -n "$PROXY_CA_CERT" ]; then
    if [ ! -f "$PROXY_CA_CERT" ] || [ ! -r "$PROXY_CA_CERT" ]; then
        error "ERROR:" "--proxy-ca-cert file not found or not readable: $PROXY_CA_CERT"
    fi
    if ! grep -q 'id=proxy_ca' "$DOCKER_FILE"; then
        error "ERROR:" "--proxy-ca-cert requires a dockerfile that consumes the proxy_ca secret (contrib/Dockerfile.manylinux); $DOCKER_FILE does not"
    fi
    DOCKER_PATH_ARGS+=(--secret "id=proxy_ca,src=$(readlink -f "$PROXY_CA_CERT")")
    BUILD_ARGS+=" --build-arg PROXY_CA_SHA256=$(sha256sum < "$PROXY_CA_CERT" | cut -d' ' -f1)"
fi

BUILD_ARGS+="${BASE_IMAGE:+ --build-arg BASE_IMAGE=$BASE_IMAGE}"
BUILD_ARGS+="${BASE_IMAGE_TAG:+ --build-arg BASE_IMAGE_TAG=$BASE_IMAGE_TAG}"
BUILD_ARGS+=" --build-arg WEBRTC_IMAGE=$WEBRTC_IMAGE_REF"
BUILD_ARGS+=" --build-arg MANYLINUX_IMAGE=$MANYLINUX_IMAGE --build-arg MANYLINUX_IMAGE_TAG=$MANYLINUX_IMAGE_TAG"
BUILD_ARGS+=" --build-arg WHL_PYTHON_VERSIONS=$WHL_PYTHON_VERSIONS"
BUILD_ARGS+="${DEFAULT_PYTHON_VERSION:+ --build-arg DEFAULT_PYTHON_VERSION=$DEFAULT_PYTHON_VERSION}"
BUILD_ARGS+="${WHL_TORCH_VERSIONS:+ --build-arg WHL_TORCH_VERSIONS=$WHL_TORCH_VERSIONS}"
if [ -n "$ROCM_VERSION" ]; then
    BUILD_ARGS+=" --build-arg GPU_STACK=rocm --build-arg ROCM_VERSION=$ROCM_VERSION"
fi
BUILD_ARGS+=" --build-arg WHL_PLATFORM=$WHL_PLATFORM"
BUILD_ARGS+=" --build-arg ARCH=$ARCH"
BUILD_ARGS+=" --build-arg UCX_REPO=$UCX_REPO"
BUILD_ARGS+=" --build-arg UCX_REF=$UCX_REF"
BUILD_ARGS+=" --build-arg UCX_SONAME_SUFFIX=$UCX_SONAME_SUFFIX"
BUILD_ARGS+=" --build-arg BUILD_NIXL_EP=$BUILD_NIXL_EP"
BUILD_ARGS+=" --build-arg BUILD_NIXL_EP_RUNTIME=$BUILD_NIXL_EP_RUNTIME"
BUILD_ARGS+=" --build-arg NPROC=$NPROC"
BUILD_ARGS+=" --build-arg GRPC_NPROC=$GRPC_NPROC"
BUILD_ARGS+=" --build-arg OS=$OS"
BUILD_ARGS+=" --build-arg BUILD_TYPE=$BUILD_TYPE"
BUILD_ARGS+=" --build-arg BUILD_INFINIA=$BUILD_INFINIA"
BUILD_ARGS+="${APT_MIRROR:+ --build-arg APT_MIRROR=$APT_MIRROR}"
BUILD_ARGS+=" --build-arg BUILD_UCX_SPCX_PLUGIN=$BUILD_UCX_SPCX_PLUGIN"
BUILD_ARGS+=" --build-arg ENABLE_GPUDIRECT_TCPXO_HW=$ENABLE_GPUDIRECT_TCPXO_HW"
BUILD_ARGS+="${FASTRAK_RXDM_URI:+ --build-arg FASTRAK_RXDM_URI=$FASTRAK_RXDM_URI}"
BUILD_ARGS+="${DXS_CLIENT_URI:+ --build-arg DXS_CLIENT_URI=$DXS_CLIENT_URI}"

# The plugin source is fetched on the host and placed inside the build
# context (ucx-spcx-plugin-src/), where the Dockerfile's plugin RUN builds
# it from the copied context. This keeps credentials and BuildKit-specific
# syntax out of the Dockerfile entirely, so the default build works with
# any docker builder. The token stays out of URLs and argv (git credential
# helper reading the environment) so git errors cannot leak it.
SPCX_SRC_DIR="$BUILD_CONTEXT/ucx-spcx-plugin-src"
SPCX_INSTALL_DIR="$BUILD_CONTEXT/ucx-spcx-plugin-install"

# Checked before the staging dirs are cleaned below: they live in the build
# context, so a caller pointing --ucx-spcx-plugin-install at one would have it
# deleted out from under them.
if [ -n "$UCX_SPCX_PLUGIN_INSTALL" ]; then
    if [ -z "$(ls -A "$UCX_SPCX_PLUGIN_INSTALL" 2>/dev/null)" ]; then
        error "ERROR:" "--ucx-spcx-plugin-install directory is empty or missing: $UCX_SPCX_PLUGIN_INSTALL"
    fi
    spcx_install_real=$(cd "$UCX_SPCX_PLUGIN_INSTALL" && pwd -P)
    for staging in "$SPCX_SRC_DIR" "$SPCX_INSTALL_DIR"; do
        staging_real="$(cd "$(dirname "$staging")" && pwd -P)/$(basename "$staging")"
        case "$spcx_install_real" in
            "$staging_real"|"$staging_real"/*)
                error "ERROR:" "--ucx-spcx-plugin-install must be outside the build context staging dir ($staging_real); it is cleaned before the build"
                ;;
        esac
    done
fi

rm -rf "$SPCX_SRC_DIR" "$SPCX_INSTALL_DIR"

# Pre-built plugin: the module was compiled elsewhere (nixl-ci-compile-ucx-plugin,
# or by hand) and is staged into the context for the Dockerfile to install. No
# clone, so no gitlab credentials and no plugin source in the build context.
if [ -n "$UCX_SPCX_PLUGIN_INSTALL" ]; then
    trap 'rm -rf "$SPCX_INSTALL_DIR"' EXIT
    mkdir -p "$SPCX_INSTALL_DIR"
    cp -a "$UCX_SPCX_PLUGIN_INSTALL/." "$SPCX_INSTALL_DIR/"
    echo "ucx-spcx-plugin: using pre-built module from $UCX_SPCX_PLUGIN_INSTALL"
elif [ "$BUILD_UCX_SPCX_PLUGIN" = "true" ]; then
    # Ask the dockerfile itself rather than matching paths: only the ones with
    # the plugin build block declare the ARG, so this cannot drift.
    if ! grep -q '^ARG BUILD_UCX_SPCX_PLUGIN' "$DOCKER_FILE"; then
        error "ERROR:" "--build-ucx-spcx-plugin requires a dockerfile that consumes it (contrib/Dockerfile or contrib/Dockerfile.manylinux); $DOCKER_FILE does not"
    fi
    # The manylinux path installs a pre-built module and no longer compiles one,
    # so staging source there would silently produce a plugin-less wheel.
    if grep -q 'ucx-spcx-plugin-install' "$DOCKER_FILE"; then
        error "ERROR:" "$DOCKER_FILE installs a pre-built plugin module; use --ucx-spcx-plugin-install <dir> instead of --build-ucx-spcx-plugin"
    fi
    if [ -z "${NIXL_SPCX_PLUGIN_REPO_URL:-}" ]; then
        error "ERROR:" "--build-ucx-spcx-plugin requires the NIXL_SPCX_PLUGIN_REPO_URL environment variable"
    fi
    SPCX_SHA_FILE=$(mktemp)
    trap 'rm -rf "$SPCX_SRC_DIR"' EXIT
    mkdir -p "$SPCX_SRC_DIR"
    (
        set -e
        cd "$SPCX_SRC_DIR"
        git init -q
        git remote add origin "$NIXL_SPCX_PLUGIN_REPO_URL"
        GIT_TERMINAL_PROMPT=0 git fetch -q --depth 1 origin "$UCX_SPCX_PLUGIN_REF"
        git checkout -q FETCH_HEAD
        echo "ucx-spcx-plugin ref ${UCX_SPCX_PLUGIN_REF} -> commit $(git rev-parse HEAD)"
        git rev-parse HEAD > "$SPCX_SHA_FILE"
        rm -rf .git
    ) || error "ERROR:" "failed to fetch ucx-spcx-plugin at ref ${UCX_SPCX_PLUGIN_REF}"
    BUILD_ARGS+=" --build-arg UCX_SPCX_PLUGIN_VERSION=$(cat "$SPCX_SHA_FILE")"
    rm -f "$SPCX_SHA_FILE"
fi

if [ -n "$WHEEL_BASE_IMAGE" ]; then
    BUILD_ARGS+=" --build-arg wheel_base=$WHEEL_BASE_IMAGE"
    # Not named BUILD_TARGET: Jenkins exports a BUILD_TARGET job parameter
    # (nixl/nixlbench) that would leak into the docker command line.
    DOCKER_BUILD_TARGET="--target wheel"
fi

if [ -n "$WHEEL_OUTPUT_DIR" ]; then
    if ! grep -q '^FROM .* AS wheel_dist$' "$DOCKER_FILE"; then
        error "ERROR:" "--wheel-output-dir requires a dockerfile with a wheel_dist stage (contrib/Dockerfile.manylinux); $DOCKER_FILE has none"
    fi
    DOCKER_BUILD_TARGET="--target wheel_dist"
    DOCKER_PATH_ARGS+=(--output "type=local,dest=$WHEEL_OUTPUT_DIR")
fi

# Infinia DDN libs: pre-pulled from Artifactory on the host and placed flat into
# infinia-libs/ in the build context. The Dockerfile's BUILD_INFINIA RUN block
# copies them to /opt/ddn/red/ — no registry reference in the Dockerfile. The whole
# block is guarded so external docker build runs are unaffected when
# BUILD_INFINIA=false (default): no filesystem writes and no EXIT trap installed.
if [ "$BUILD_INFINIA" = "true" ]; then
    # Ask the dockerfile itself rather than matching paths, as for the spcx flag.
    if ! grep -q '^ARG BUILD_INFINIA' "$DOCKER_FILE"; then
        error "ERROR:" "--build-infinia requires a dockerfile that consumes it (contrib/Dockerfile or contrib/Dockerfile.manylinux); $DOCKER_FILE does not"
    fi
    INFINIA_LIBS_DIR="$BUILD_CONTEXT/infinia-libs"
    rm -rf "$INFINIA_LIBS_DIR"
    mkdir -p "$INFINIA_LIBS_DIR"
    trap 'rm -rf "$INFINIA_LIBS_DIR"' EXIT
    (
        set -e
        echo "Pulling Infinia libs image: ${INFINIA_LIBS_IMAGE}"
        docker pull "$INFINIA_LIBS_IMAGE"
        cid=$(docker create "$INFINIA_LIBS_IMAGE")
        trap 'docker rm -f "$cid" >/dev/null 2>&1 || true' EXIT
        docker cp "$cid:/infinia/$ARCH/." "$INFINIA_LIBS_DIR/"
        echo "Infinia libs staged from ${INFINIA_LIBS_IMAGE} (arch: ${ARCH})"
    ) || error "ERROR:" "failed to stage Infinia libs from ${INFINIA_LIBS_IMAGE}"
    # Fail fast on an empty extraction (wrong $ARCH, misconfigured image): otherwise
    # the wheel would silently build without libplugin_INFINIA.so.
    [ -n "$(ls -A "$INFINIA_LIBS_DIR")" ] || \
        error "ERROR:" "no Infinia libs found for arch $ARCH in ${INFINIA_LIBS_IMAGE}"
    INFINIA_PLUGIN_VERSION="${INFINIA_LIBS_IMAGE##*:}"
    infinia_digest=$(docker image inspect --format '{{index .RepoDigests 0}}' \
        "$INFINIA_LIBS_IMAGE" 2>/dev/null | sed -n 's/.*@//p')
    [ -n "$infinia_digest" ] && \
        INFINIA_PLUGIN_VERSION="${INFINIA_PLUGIN_VERSION}@${infinia_digest}"
    BUILD_ARGS+=" --build-arg INFINIA_PLUGIN_VERSION=$INFINIA_PLUGIN_VERSION"
fi

show_build_options
[ -n "$BUILD_OPTIONS_FILE" ] && write_build_options_file

if [ "$WEBRTC_IMAGE_REF" != "scratch" ]; then
    echo "Building WebRTC tagged: ${WEBRTC_TAG[*]}"
    WEBRTC_BUILD_ARGS=(--build-arg "NPROC=$NPROC")
    if [ -n "$APT_MIRROR" ]; then
        WEBRTC_BUILD_ARGS+=(--build-arg "APT_MIRROR=$APT_MIRROR")
    fi
    docker build --platform linux/$ARCH -f "$WEBRTC_DOCKER_FILE" "${WEBRTC_BUILD_ARGS[@]}" "${WEBRTC_TAG[@]}" $NO_CACHE "$BUILD_CONTEXT" || exit $?
fi

# The Dockerfiles use RUN --mount, which the legacy builder rejects. Default to
# BuildKit for Docker releases that do not already (pre-23); podman ignores this.
export DOCKER_BUILDKIT=${DOCKER_BUILDKIT:-1}
docker build --platform linux/$ARCH -f $DOCKER_FILE $BUILD_ARGS ${DOCKER_BUILD_EXTRA_ARGS:-} "${DOCKER_PATH_ARGS[@]}" $TAG $NO_CACHE ${DOCKER_BUILD_TARGET:-} $BUILD_CONTEXT || exit $?
