#!/usr/bin/env bash
# Three-way operations-agent overhead test: vanilla (no codec) vs fake (identity
# codec through the operations agent) vs nvcomp, in an existing benchmark image.
#
#   STORAGE_DIR=/mnt/gds/lmcache RESULTS=$PWD/results_overhead \
#     ./run_overhead_test.sh [run_benchmark.sh args, e.g. --dry-run]
#
# Overlays onto the image, so no rebuild is needed:
#   - libplugin_FAKE.so            (built from this tree, repo root)
#   - the LMCache NIXL storage backend with nixl_marshal_mode "fake"
#   - this directory (run_benchmark.sh "overhead" arm set, generate_lmcache_config.py)
# CD4=1 also swaps in libnixl_operations/libplugin_NVCOMP built from
# exp-storage-cd4-continuous (repo root, *.cd4-continuous.so).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
IMAGE="${IMAGE:-nixl-storage-compression:wa-eaada936}"
STORAGE_DIR="${STORAGE_DIR:?set STORAGE_DIR to the GDS-capable directory}"
RESULTS="${RESULTS:-${PWD}/results_overhead}"
GPU="${GPU:-0}"
LMCACHE_SRC="${LMCACHE_SRC:-${REPO}/../lmcachenixlservice}"
PREFIX=/opt/nixl/lib/x86_64-linux-gnu
IMAGE_LMCACHE=/usr/local/lib/python3.12/dist-packages/lmcache/v1/storage_backend/nixl_storage_backend.py

mkdir -p "${RESULTS}"
mounts=(
    -v "${REPO}/libplugin_FAKE.so:${PREFIX}/plugins/libplugin_FAKE.so:ro"
    -v "${LMCACHE_SRC}/lmcache/v1/storage_backend/nixl_storage_backend.py:${IMAGE_LMCACHE}:ro"
    -v "${HERE}:/workspace/nixl/benchmark/storage_compression:ro"
)
if [[ "${CD4:-0}" == "1" ]]; then
    mounts+=(
        -v "${REPO}/libnixl_operations.cd4-continuous.so:${PREFIX}/libnixl_operations.so:ro"
        -v "${REPO}/libplugin_NVCOMP.cd4-continuous.so:${PREFIX}/plugins/libplugin_NVCOMP.so:ro"
    )
fi
devices=()
[[ -e /dev/nvidia-fs ]] && devices+=(--device /dev/nvidia-fs)

exec docker run --rm \
    --gpus "\"device=${GPU}\"" --ipc=host --cap-add SYS_ADMIN "${devices[@]}" \
    -v /run/udev:/run/udev:ro \
    -v "${STORAGE_DIR}:/opt/lmcache_storage" \
    -v "${RESULTS}:/opt/results" \
    "${mounts[@]}" \
    "${IMAGE}" \
    ./run_benchmark.sh overhead "$@"
