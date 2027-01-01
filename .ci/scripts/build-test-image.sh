#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

# Builds and pushes a PR test image: NIXL compiled on top of the CI base image. The
# image is shared: nixl-ci-prebuild builds it, and the GPU jobs call this script too, so
# they reuse it, or build it if it is missing (e.g. on a manual run).
#
# Usage: build-test-image.sh <nixl-ci-gpu|nixl-ci-dl-gpu|nixl-ci-dl-gpu-ep>
# Environment: arch, registry_host, registry_path, REPO_USER, REPO_PASS, CI_BASE_TAG,
#   CI_TEST_IMAGE_TAG, NIXL_INSTALL_DIR, NIXL_GITHUB_USER, NIXL_GITHUB_TOKEN, UCX_VER

set -eo pipefail

name="$1"
base="${registry_host}${registry_path}/${arch}/${name}-base:${CI_BASE_TAG}"
image="${registry_host}${registry_path}/pr/${arch}/${name}-test:${CI_TEST_IMAGE_TAG}"

manifest="https://${registry_host}/artifactory/api/storage${registry_path}/pr/${arch}/${name}-test/${CI_TEST_IMAGE_TAG}/manifest.json"
if curl -sf --retry 3 --max-time 30 -o /dev/null "$manifest"; then
    echo "Already built: $image"
    exit 0
fi
echo "Building $image"

args=(
    --build-arg BASE_IMAGE="$base"
    --build-arg PRE_INSTALLED_ENV=true
    --build-arg NIXL_INSTALL_DIR="$NIXL_INSTALL_DIR"
    --build-arg NIXL_BUILD_DIR=nixl_build
    --build-arg HAS_GPU=true
)
case "$name" in
    *-ep)
        args+=(
            --build-arg BUILD_NIXL_EP=true
            --build-arg BUILD_NIXL_EP_RUNTIME=true
            --build-arg NIXL_PYTHON=/home/svc-nixl/vllm/.venv/bin/python
        )
        ;;
esac
# Empty falls back to the Dockerfile's ARG UCX_VERSION default, so the per-branch
# default lives in one place.
if [ -n "${UCX_VER:-}" ]; then args+=(--build-arg UCX_VERSION="$UCX_VER"); fi

# github.com credential for build.sh's clones, incl. meson's [wrap-git] subprojects
# ("ghconfig" build secret). A subshell, because common.sh sets variables.
(. .ci/scripts/common.sh && write_github_gitconfig /tmp/ghconfig)

rm -f /etc/containers/storage.conf /usr/share/containers/storage.conf
printf '%s\n' "$REPO_PASS" | .ci/scripts/registry-login.sh "https://${registry_host}" "$REPO_USER"

podman build --network host "${args[@]}" \
    --secret id=ghconfig,src=/tmp/ghconfig \
    --tag "$image" \
    -f .ci/dockerfiles/Dockerfile.gpu-test .
for i in {1..6}; do
    podman push "$image" && break
    [ "$i" = 6 ] && exit 1
    sleep $((2 ** (i - 1)))
done
