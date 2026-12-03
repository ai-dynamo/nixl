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

# NIXL runtime/ep CI: run the correctness tests on one node with 4 GPUs.

# shellcheck disable=SC1091
. "$(dirname "$0")/../.ci/scripts/common.sh"

set -e
set -x

INSTALL_DIR=$1

if [ -z "$INSTALL_DIR" ]; then
    echo "Usage: $0 <install_dir>"
    exit 1
fi

# NIXL runtime/ep is built against the vLLM venv's Python (NIXL_PYTHON in test-dl-ep-matrix.yaml).
EP_PYTHON="${VLLM_ELASTIC_TEST_DIR}/.venv/bin/python"

if [ ! -x "${EP_PYTHON}" ]; then
    echo "ERROR: Python environment is missing: ${EP_PYTHON}" >&2
    exit 1
fi

# UCX and NIXL libraries.
export LD_LIBRARY_PATH=${INSTALL_DIR}/lib:${INSTALL_DIR}/lib/$(uname -m)-linux-gnu:$LD_LIBRARY_PATH

# Load the source dispatcher and the backend installed in the shared venv.
export PYTHONPATH="${PWD}/src/bindings/python/nixl-meta${PYTHONPATH:+:$PYTHONPATH}"

# The container limits UCX to one Ethernet port: let UCX select the RDMA devices.
unset UCX_NET_DEVICES
unset NIXL_ETCD_ENDPOINTS NIXL_ETCD_PEER_URLS NIXL_ETCD_NAMESPACE UCX_TLS

echo "==== Show system info ===="
env
nvidia-smi topo -m || true

# The native NIXL runtime/ep implementation is not merged yet: nothing to test.
if [ ! -d runtime/ep/csrc ] && ! "${EP_PYTHON}" -c "import nixl.runtime.ep._C" 2>/dev/null; then
    echo "SKIP: Native NIXL runtime ep is not in this tree"
    exit 0
fi

echo "==== Running NIXL runtime ep tests ===="
cd runtime/ep

# run_runtime_ep_test [args...]: test_elastic_ep.py on 4 GPUs, each run on a free port.
run_runtime_ep_test() {
    local port
    port=$(get_next_tcp_port)
    timeout 600 "${EP_PYTHON}" ../../.gitlab/launch_runtime_ep.py --master-port "${port}" "$@"
}

# Tests 1-4 run on 1x4 (one NVLink domain, direct mode).

# 1. Single-domain membership patterns: the default plan
#    [[0,1,2,3],[0,1],[0,1,2,3],[0,1,2],[0,1,2,3],[1,2,3],[0,1,2,3],[1,3],[0,1,2,3],[0],[0,1,2,3]]
run_runtime_ep_test

# 2. Consecutive expansion and contraction
run_runtime_ep_test --plan '[[0],[0,1,2],[0,1,2,3],[0,1,2],[0]]' --num-topk 16 --num-tokens 8192 --num-experts 512

# 3. Short direct FP8 expansion with caller-provided Combine output
run_runtime_ep_test --plan '[[0,1],[0,1,2,3]]' --dtype fp8 --with-out

# 4. BF16 zero-copy cases and quantized zero-copy dispatch at 2048 tokens per rank
for dtype in bf16 fp8 nvfp4; do
    port=$(get_next_tcp_port)
    WORLD_SIZE=1 RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT="$port" \
        timeout 600 "${EP_PYTHON}" tests/elastic/test_zero_copy.py --dtype "$dtype"
done

# Tests 5-8 split the node into 2 emulated NVLink domains of 2 GPUs (2x2): RDMA between
# the domains, so hybrid mode runs on one node. They need RDMA (rdma_supported);
# NIXL_EP_REQUIRE_RDMA=true turns a failed check into a job failure.
HYBRID_2X2=(--max-scaleout-ranks 2 --max-scaleup-ranks 2 --emulate-nvlink-domains)
if (set +x; rdma_supported); then
    # 5. Direct/hybrid topology coverage: the default plan
    #    [[0,1,2,3],[0,1],[0,1,2,3],[0,2],[0,1,2,3],[1,3],[0,1,2,3],[2,3],[0,1,2,3],[0],[0,1,2,3]]
    run_runtime_ep_test "${HYBRID_2X2[@]}"

    # 6. Late join domain, domain replacement, mode switch with the same number of GPUs and a 1-GPU phase
    run_runtime_ep_test "${HYBRID_2X2[@]}" --plan '[[0,1],[0,1,2,3],[0,1],[2,3],[0,2],[3],[0,1]]' \
        --num-topk 6 --num-tokens 63 --num-experts 96

    # 7. Short hybrid NVFP4 expansion
    run_runtime_ep_test "${HYBRID_2X2[@]}" --plan '[[0,2],[0,1,2,3]]' --dtype nvfp4

    # 8. Short hybrid FP8 expansion
    run_runtime_ep_test "${HYBRID_2X2[@]}" --plan '[[0,2],[0,1,2,3]]' --dtype fp8
elif [ "${NIXL_EP_REQUIRE_RDMA:-false}" = true ]; then
    echo "ERROR: RDMA is required (NIXL_EP_REQUIRE_RDMA=true) but not supported on $(hostname)" >&2
    exit 1
else
    echo "Skipping the hybrid tests on $(hostname): see the RDMA check above"

    # Tests 5-6 run only without RDMA, in place of the hybrid dtype tests.
    # 5. Short direct NVFP4 expansion
    run_runtime_ep_test --plan '[[0,1],[0,1,2,3]]' --dtype nvfp4

    # 6. Short direct FP8 expansion
    run_runtime_ep_test --plan '[[0,1],[0,1,2,3]]' --dtype fp8
fi

echo "==== NIXL runtime ep tests done ===="
