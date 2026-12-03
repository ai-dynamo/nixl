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

# Build the Python backend and its matching meta wheel for the GPU under test.
set -euo pipefail
prefix=${1:?expected the UCX install prefix}
build=$(mktemp -d)
trap 'rm -rf "$build"' EXIT
export PATH="$HOME/.local/bin:$PATH"  # uv builds the meta wheel.
sm=$(python3 -c 'import torch; print("%d%d" % torch.cuda.get_device_capability())')
python3 -m pip install --break-system-packages --no-build-isolation \
    -Cbuild-dir="$build" -Ccompile-args="-j${NPROC:?}" \
    -Csetup-args=-Dbuild_cute=true -Csetup-args="-Dnixl_cuda_arch_list=$sm" \
    -Csetup-args="-Ducx_path=$prefix" -Csetup-args="-Dcudapath_inc=$CUDA_HOME/include" .
python3 -m pip install --break-system-packages --no-deps --force-reinstall \
    "$build"/src/bindings/python/nixl-meta/nixl-*.whl
python3 -m pip install --break-system-packages 'nixl[cute]'

# TCP carries UCX control messages. CUDA IPC handles the GPU transfer.
UCX_TLS=tcp,self,sm,cuda_copy,cuda_ipc PYTHONOPTIMIZE=0 \
    timeout --kill-after=10s 120s python3 -m torch.distributed.run --standalone \
    --nproc-per-node=2 examples/python/cute/compute_put.py --level warp --defer
