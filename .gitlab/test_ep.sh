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

# NIXL EP CI: run nixl_ep native elastic.py and vLLM+nixl_ep tests.

# shellcheck disable=SC1091
. "$(dirname "$0")/../.ci/scripts/common.sh"

set -e
set -x
set -o pipefail

INSTALL_DIR=$1

if [ -z "$INSTALL_DIR" ]; then
    echo "Usage: $0 <install_dir>"
    exit 1
fi

: "${VLLM_ELASTIC_TEST_DIR:?vLLM Elastic EP test environment is not installed}"
VLLM_PYTHON="${VLLM_ELASTIC_TEST_DIR}/.venv/bin/python"

if [ ! -x "${VLLM_PYTHON}" ]; then
    echo "ERROR: vLLM Python environment is missing: ${VLLM_PYTHON}" >&2
    exit 1
fi

ARCH=$(uname -m)
[ "$ARCH" = "arm64" ] && ARCH="aarch64"

export LD_LIBRARY_PATH=${INSTALL_DIR}/lib:${INSTALL_DIR}/lib/$ARCH-linux-gnu:${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins:/usr/local/lib:$LD_LIBRARY_PATH
export CPATH=${INSTALL_DIR}/include:$CPATH
export PATH=${INSTALL_DIR}/bin:$PATH
export PKG_CONFIG_PATH=${INSTALL_DIR}/lib/pkgconfig:$PKG_CONFIG_PATH
export NIXL_PLUGIN_DIR=${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins
export NIXL_PREFIX=${INSTALL_DIR}
export NIXL_DEBUG_LOGGING=yes

# Load the source dispatcher and the backend installed in the shared venv.
export PYTHONPATH="${PWD}/src/bindings/python/nixl-meta${PYTHONPATH:+:$PYTHONPATH}"

# Run the --disable-ll-nvlink (RDMA) elastic tests only when the node has ConnectX
# ports and every one of them is active (BlueField front-end ports and smi devices
# don't count).
rdma_supported() {
    local dev port total=0 down=""
    for dev in /sys/class/infiniband/*; do
        case "${dev##*/}" in smi*) continue ;; esac
        # Keep only NVIDIA (PCI vendor 0x15b3) ConnectX-7/8/9/10 adapters (PCI device
        # 0x1021/0x1023/0x1025/0x1027); all of their ports must be active.
        [ "$(cat "$dev/device/vendor" 2>/dev/null)" = 0x15b3 ] || continue
        case "$(cat "$dev/device/device" 2>/dev/null)" in
            0x1021|0x1023|0x1025|0x1027) ;;
            *) continue ;;
        esac
        for port in "$dev"/ports/*; do
            total=$((total + 1))
            [ "$(cat "$port/state" 2>/dev/null)" = "4: ACTIVE" ] || down+=" ${dev##*/}:${port##*/}"
        done
    done
    echo "RDMA check on $(hostname): ${total} ConnectX port(s), not active:${down:- none}"
    [ "$total" -gt 0 ] && [ -z "$down" ]
}

echo "==== Show system info ===="
env
nvidia-smi topo -m || true
ibv_devinfo || true
uname -a || true
cat /sys/devices/virtual/dmi/id/product_name || true
# NIXL_EP_REQUIRE_RDMA=true (set by jobs whose nodes must support RDMA) turns a failed
# RDMA check into a job failure instead of skipping the RDMA tests.
if (set +x; rdma_supported); then
    RDMA_SUPPORTED=true
elif [ "${NIXL_EP_REQUIRE_RDMA:-false}" = true ]; then
    echo "ERROR: RDMA is required (NIXL_EP_REQUIRE_RDMA=true) but not supported on $(hostname)" >&2
    exit 1
else
    RDMA_SUPPORTED=false
fi

echo "==== Running elastic EP tests ===="
EP_SRC_DIR="examples/device/ep"
NIXL_BUILD_DIR=${NIXL_BUILD_DIR:-nixl_build}

run_elastic_test() {
    local plan_file=$1
    local extra_flags=${2:-}
    echo "---- elastic: plan=$(basename "$plan_file") flags=[$extra_flags] ----"
    (
        unset NIXL_ETCD_ENDPOINTS NIXL_ETCD_PEER_URLS NIXL_ETCD_NAMESPACE
        unset UCX_NET_DEVICES  # let UCX auto-select GPU-capable transport
        # Force NVLink-only transports.
        if [[ "$extra_flags" != *--disable-ll-nvlink* ]]; then
            export UCX_TLS=^rc_gda
        fi
        PYTHONPATH="${NIXL_BUILD_DIR}/${EP_SRC_DIR}:${EP_SRC_DIR}/tests:${EP_SRC_DIR}/tests/elastic${PYTHONPATH:+:$PYTHONPATH}" \
        timeout 300 "${VLLM_PYTHON}" ${EP_SRC_DIR}/tests/elastic/elastic.py \
            --plan "$plan_file" \
            --num-processes 4 \
            --num-experts-per-rank 32 \
            --num-topk 8 \
            --num-tokens 256 \
            --timeout-ms 10000 \
            --validate-phase-failures $extra_flags
    )
}

# NVLink (default)
run_elastic_test "${EP_SRC_DIR}/tests/elastic/no_expansion.json"
run_elastic_test "${EP_SRC_DIR}/tests/elastic/expansion_fault_contraction.json"

# RDMA (--disable-ll-nvlink), only when the capability check above passed.
if [ "$RDMA_SUPPORTED" = true ]; then
    run_elastic_test "${EP_SRC_DIR}/tests/elastic/no_expansion.json" "--disable-ll-nvlink"
    run_elastic_test "${EP_SRC_DIR}/tests/elastic/expansion_fault_contraction.json" "--disable-ll-nvlink"
else
    echo "Skipping RDMA elastic tests on $(hostname): see the RDMA check above"
fi

# The AFD reference exercises asymmetric and interleaved assignments on these four GPUs.
(
    unset UCX_NET_DEVICES
    export UCX_TLS=^rc_gda
    PYTHONPATH="${NIXL_BUILD_DIR}/${EP_SRC_DIR}${PYTHONPATH:+:$PYTHONPATH}" \
    timeout 300 "${VLLM_PYTHON}" "${EP_SRC_DIR}/tests/elastic/test_afd.py"
    PYTHONPATH="${NIXL_BUILD_DIR}/${EP_SRC_DIR}${PYTHONPATH:+:$PYTHONPATH}" \
    timeout 300 "${VLLM_PYTHON}" "${EP_SRC_DIR}/tests/elastic/test_afd_fp8.py"
    PYTHONPATH="${NIXL_BUILD_DIR}/${EP_SRC_DIR}${PYTHONPATH:+:$PYTHONPATH}" \
    timeout 300 "${VLLM_PYTHON}" "${EP_SRC_DIR}/tests/elastic/test_afd_sizing.py"
    PYTHONPATH="${NIXL_BUILD_DIR}/${EP_SRC_DIR}${PYTHONPATH:+:$PYTHONPATH}" \
    timeout 300 "${VLLM_PYTHON}" "${EP_SRC_DIR}/tests/elastic/test_afd_graph.py"
)

echo "==== nixl_ep elastic tests done ===="

echo "==== Running free-after-disconnect test ===="
(
    unset NIXL_ETCD_ENDPOINTS NIXL_ETCD_PEER_URLS NIXL_ETCD_NAMESPACE
    unset UCX_NET_DEVICES UCX_TLS
    PYTHONPATH="${NIXL_BUILD_DIR}/${EP_SRC_DIR}${PYTHONPATH:+:$PYTHONPATH}" \
    timeout 300 "${VLLM_PYTHON}" ${EP_SRC_DIR}/tests/free_after_disconnect.py
)
echo "==== free-after-disconnect test done ===="

echo "==== Running vLLM Elastic EP test ===="
(
    # Avoid SPCx loading HPC-X UCX 1.21; NIXL EP requires UCX >=1.22.
    unset NCCL_NET_PLUGIN
    unset UCX_NET_DEVICES
    # Single node: let NCCL pick a running interface; the site-pinned front-end port can be down.
    unset NCCL_SOCKET_IFNAME
    export PATH="${VLLM_ELASTIC_TEST_DIR}/.venv/bin:${PATH}"
    VLLM_LOG="${PWD}/elastic_ep_vllm_single_node.log"
    VLLM_REF="$(git -C "${VLLM_ELASTIC_TEST_DIR}" describe --tags --exact-match HEAD)"
    VLLM_COMMIT="$(git -C "${VLLM_ELASTIC_TEST_DIR}" rev-parse HEAD)"

    echo "vLLM source: VLLM_REF=${VLLM_REF} VLLM_COMMIT=${VLLM_COMMIT}"

    (
        cd "${VLLM_ELASTIC_TEST_DIR}"
        # TODO: drop VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS once VLLM_REF includes
        # the upstream fix for FlashInfer autotuning on Elastic EP process groups.
        VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=trtllm_batch_decode_mla \
        timeout 4500 "${VLLM_PYTHON}" -m pytest \
            "tests/distributed/test_elastic_ep.py::test_elastic_ep_scaling[cuda_graphs_heavy_nixl_ep]" \
            -v -s --tb=short --color=no 2>&1 | tee "${VLLM_LOG}"
    )

    if ! grep -Eq '=+ 1 passed(, [0-9]+ warnings?)? in [0-9.]+s' "${VLLM_LOG}"; then
        echo "ERROR: vLLM Elastic EP test did not pass" >&2
        exit 1
    fi

    echo "==== vLLM Elastic EP test done ===="
)
