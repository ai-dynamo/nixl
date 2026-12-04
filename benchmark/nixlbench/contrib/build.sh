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

SOURCE_DIR=$(dirname "$(readlink -f "$0")")
BUILD_CONTEXT=$(dirname "$(readlink -f "$SOURCE_DIR")")
BUILD_CONTEXT_ARGS=""
NIXL_SRC=$(readlink -f "${SOURCE_DIR}/../../..")
NIXL_BUILD_CONTEXT_ARGS="--build-context nixl=$NIXL_SRC"
NIXL_BENCH_BUILD_CONTEXT_ARGS="--build-context nixlbench=$BUILD_CONTEXT/"
DOCKER_FILE="${SOURCE_DIR}/Dockerfile"
WEBRTC_DOCKER_FILE="${NIXL_SRC}/contrib/Dockerfile.webrtc"
UCX_SRC=""
UCX_BUILD_CONTEXT_ARGS=""
BUILD_TYPE="release"
EFA_VERSION=""
commit_id=$(git rev-parse --short HEAD)

# Get latest TAG and add COMMIT_ID for dev
latest_tag=$(git describe --tags --abbrev=0 $(git rev-list --tags --max-count=1 main) | sed 's/^v//') || true
if [ -z ${latest_tag} ]; then
    latest_tag="0.0.1"
    echo "No git release tag found, setting to unknown version: ${latest_tag}"
fi

# Empty by default and forwarded independently below, so whichever one is left
# unset comes from the Dockerfile's own ARG default rather than an empty string.
BASE_IMAGE=""
BASE_IMAGE_TAG=""
WEBRTC_DEFAULT_IMAGE_REF="webrtc:ubuntu22"
ARCH=$(uname -m)
[ "$ARCH" = "arm64" ] && ARCH="aarch64"
WHL_BASE=manylinux_2_39
WHL_PLATFORM=${WHL_BASE}_${ARCH}
WHL_PYTHON_VERSIONS="3.12"
NPROC=${NPROC:-$(nproc)}
APT_MIRROR=""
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
        --build-type)
            if [ "$2" ]; then
                BUILD_TYPE=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --aws)
            DOCKER_FILE="${SOURCE_DIR}/Dockerfile.aws-amzn2023"
            ;;
        --efa-version)
            if [ "$2" ]; then
                EFA_VERSION=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --nixl)
            if [ "$2" ]; then
                NIXL_BUILD_CONTEXT_ARGS="--build-context nixl=$2"
                NIXL_SRC=$2
                shift
            else
                missing_requirement $1
            fi
            ;;
        --nixlbench)
            if [ "$2" ]; then
                NIXL_BENCH_BUILD_CONTEXT_ARGS="--build-context nixlbench=$2"
                commit_id=$(git --git-dir=$2/.git --work-tree=$2 rev-parse --short HEAD)
                shift
            else
                missing_requirement $1
            fi
            ;;
        --no-cache)
            NO_CACHE=" --no-cache"
            ;;
        --python-versions)
            if [ "$2" ]; then
                WHL_PYTHON_VERSIONS=$2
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
        --ucx)
            if [ "$2" ]; then
                UCX_SRC=$2
                UCX_BUILD_CONTEXT_ARGS="--build-context ucx=$2 --build-arg UCX=custom"
                shift
            else
                missing_requirement $1
            fi
            ;;
        --arch)
            if [ "$2" ]; then
                ARCH=$2
                WHL_PLATFORM=${WHL_BASE}_${ARCH}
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

    if [ -z "$NIXL_BUILD_CONTEXT_ARGS" ]; then
        error "ERROR: --nixl <path to nixl source> is required"
    fi

    BUILD_CONTEXT_ARGS="$NIXL_BUILD_CONTEXT_ARGS $NIXL_BENCH_BUILD_CONTEXT_ARGS $UCX_BUILD_CONTEXT_ARGS"

    if [ "$ARCH" != "x86_64" ] && [ "$ENABLE_GPUDIRECT_TCPXO_HW" = "true" ]; then
        echo "WARNING: GPUDirect-TCPXO hardware support is only supported on x86_64; forcing --enable-gpudirect-tcpxo-hw false on ${ARCH}" >&2
        ENABLE_GPUDIRECT_TCPXO_HW="false"
    fi
    WEBRTC_DOCKER_FILE="${NIXL_SRC}/contrib/Dockerfile.webrtc"

    VERSION=v$latest_tag.dev.$commit_id
    if [ -z "$TAG" ]; then
        TAG="--tag nixlbench:${VERSION}"
        echo $TAG
    fi
    if [ "$ENABLE_GPUDIRECT_TCPXO_HW" != "true" ] || [ "$DOCKER_FILE" != "${SOURCE_DIR}/Dockerfile" ]; then
        WEBRTC_IMAGE_REF="scratch"
    elif [ "${#WEBRTC_TAG[@]}" -eq 0 ]; then
        WEBRTC_IMAGE_REF="${WEBRTC_DEFAULT_IMAGE_REF}"
        WEBRTC_TAG=("--tag" "${WEBRTC_IMAGE_REF}")
    fi
}

show_build_options() {
    echo ""
    echo "Building NIXLBench Image"
    echo "Dockerfile: ${DOCKER_FILE}"
    echo "NIXL Source: ${NIXL_SRC}"
    echo "UCX Source: ${UCX_SRC} (optional)"
    echo "Build Type: ${BUILD_TYPE}"
    echo "Image Tag: ${TAG}"
    echo "Build Context: ${BUILD_CONTEXT}"
    echo "Build Context Args: ${BUILD_CONTEXT_ARGS}"
    # Each component is overridden independently; whichever is unset comes
    # from the Dockerfile's own ARG default.
    echo "Base Image: ${BASE_IMAGE:-<Dockerfile default>}:${BASE_IMAGE_TAG:-<Dockerfile default>}"
    if [ -n "$EFA_VERSION" ]; then
        echo "EFA Version: ${EFA_VERSION}"
    fi
    echo "Container arch: ${ARCH}"
    echo "Python Versions for wheel build: ${WHL_PYTHON_VERSIONS}"
    echo "Wheel Platform: ${WHL_PLATFORM}"
    echo "GPUDirect-TCPXO HW enabled: ${ENABLE_GPUDIRECT_TCPXO_HW}"
}

show_help() {
    echo "usage: build.sh --nixl <path to nixl source>"
    echo "  [--base-image base image]"
    echo "  [--base-image-tag base image tag]"
    echo "  [--aws build with Dockerfile.aws-amzn2023]"
    echo "  [--efa-version EFA installer version]"
    echo "  [--nixlbench path/to/nixlbench/source/dir]"
    echo "  [--ucx path/to/ucx/source/dir]"
    echo "  [--build-type [debug|release] to select build type]"
    echo "  [--no-cache disable docker build cache]"
    echo "  [--python-versions python versions to build for, comma separated]"
    echo "  [--tag tag for image]"
    echo "  [--webrtc-tag tag for the intermediate WebRTC image (default: ${WEBRTC_DEFAULT_IMAGE_REF})]"
    echo "  [--arch [x86_64|aarch64] to select target architecture]"
    echo "  [--apt-mirror base URL of an apt mirror to use instead of the public Ubuntu archive]"
    echo "  [--enable-gpudirect-tcpxo-hw [true|false] build GPUDirect-TCPXO with hardware support (RxDM/DXS + WebRTC + CUDA) (default: ${ENABLE_GPUDIRECT_TCPXO_HW})]"
    echo "  [--rxdm-uri URI to fastrak-rxdm]"
    echo "  [--dxs-uri URI to dxs-client]"
    echo "  [DOCKER_BUILD_EXTRA_ARGS env var: extra arguments passed through to docker build, e.g. --secret id=ghconfig,src=<file>; word-split, so paths with spaces are not supported]"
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

BUILD_ARGS+="${BASE_IMAGE:+ --build-arg BASE_IMAGE=$BASE_IMAGE}"
BUILD_ARGS+="${BASE_IMAGE_TAG:+ --build-arg BASE_IMAGE_TAG=$BASE_IMAGE_TAG}"
BUILD_ARGS+=" --build-arg WEBRTC_IMAGE=$WEBRTC_IMAGE_REF"
BUILD_ARGS+=" --build-arg WHL_PYTHON_VERSIONS=$WHL_PYTHON_VERSIONS"
BUILD_ARGS+=" --build-arg WHL_PLATFORM=$WHL_PLATFORM"
BUILD_ARGS+=" --build-arg ARCH=$ARCH"
BUILD_ARGS+=" --build-arg BUILD_TYPE=$BUILD_TYPE"
BUILD_ARGS+=" --build-arg NPROC=$NPROC"
if [ -n "$EFA_VERSION" ]; then
    BUILD_ARGS+=" --build-arg EFA_VERSION=$EFA_VERSION"
fi
BUILD_ARGS+="${APT_MIRROR:+ --build-arg APT_MIRROR=$APT_MIRROR}"
BUILD_ARGS+=" --build-arg ENABLE_GPUDIRECT_TCPXO_HW=$ENABLE_GPUDIRECT_TCPXO_HW"
BUILD_ARGS+="${FASTRAK_RXDM_URI:+ --build-arg FASTRAK_RXDM_URI=$FASTRAK_RXDM_URI}"
BUILD_ARGS+="${DXS_CLIENT_URI:+ --build-arg DXS_CLIENT_URI=$DXS_CLIENT_URI}"

show_build_options

if [ "$WEBRTC_IMAGE_REF" != "scratch" ]; then
    WEBRTC_BUILD_ARGS=(--build-arg "NPROC=$NPROC")
    if [ -n "$APT_MIRROR" ]; then
        WEBRTC_BUILD_ARGS+=(--build-arg "APT_MIRROR=$APT_MIRROR")
    fi
    docker build --platform linux/$ARCH -f "$WEBRTC_DOCKER_FILE" "${WEBRTC_BUILD_ARGS[@]}" "${WEBRTC_TAG[@]}" $NO_CACHE "${NIXL_SRC}" --progress plain || exit $?
fi
docker build --platform linux/$ARCH -f $DOCKER_FILE $BUILD_ARGS ${DOCKER_BUILD_EXTRA_ARGS:-} $TAG $NO_CACHE $BUILD_CONTEXT_ARGS $BUILD_CONTEXT --progress plain || exit $?
