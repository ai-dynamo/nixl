#!/usr/bin/env bash
# Run deterministic random conversations against in-process LMCache/NIXL.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE=""
DRY_RUN="${DRY_RUN:-0}"
for arg in "$@"; do
    case "${arg}" in
        vanilla|nvcomp|kvtc|vanilla-posix|kvtc-posix|gds|posix|all)
            [[ -z "${MODE}" ]] || {
                echo "ERROR: specify exactly one mode" >&2
                exit 2
            }
            MODE="${arg}"
            ;;
        --dry-run)
            DRY_RUN=1
            ;;
        -h|--help)
            echo "Usage: $0 {gds|posix|all|vanilla|nvcomp|kvtc|vanilla-posix|kvtc-posix} [--dry-run]"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: ${arg}" >&2
            exit 2
            ;;
    esac
done
[[ -n "${MODE}" ]] || {
    echo "Usage: $0 {gds|posix|all|vanilla|nvcomp|kvtc|vanilla-posix|kvtc-posix} [--dry-run]" >&2
    exit 2
}

MODEL="${MODEL:-Qwen/Qwen3-8B}"
PORT="${PORT:-8000}"
SERVER_URL="${SERVER_URL:-http://127.0.0.1:${PORT}}"
STORAGE_PATH="${STORAGE_PATH:-/opt/lmcache_storage}"
RESULTS_PATH="${RESULTS_PATH:-/opt/results}"
NIXL_POOL_SIZE="${NIXL_POOL_SIZE:-0}"
NIXL_BUFFER_SIZE="${NIXL_BUFFER_SIZE:-8589934592}"
CPU_BUFFER_SIZE_GB="${CPU_BUFFER_SIZE_GB:-8}"
CHUNK_SIZE="${CHUNK_SIZE:-192}"
KVTC_CONFIG_PATH="${KVTC_CONFIG_PATH:-/opt/kvtc_calibration_data/kvtc_config.kvtc_opt.json}"
KVTC_RANK_ID="${KVTC_RANK_ID:-}"
KVTC_BLOCK_SIZE="${KVTC_BLOCK_SIZE:-}"
KVTC_LAYOUT="${KVTC_LAYOUT:-layer_major}"

CONTEXT_LENGTHS="${CONTEXT_LENGTHS:-8192}"
CONVERSATION_CLIENTS="${CONVERSATION_CLIENTS:-12}"
CONVERSATION_TURNS="${CONVERSATION_TURNS:-8}"
INPUT_TOKENS_MIN="${INPUT_TOKENS_MIN:-128}"
INPUT_TOKENS_MAX="${INPUT_TOKENS_MAX:-512}"
OUTPUT_TOKENS_MIN="${OUTPUT_TOKENS_MIN:-128}"
OUTPUT_TOKENS_MAX="${OUTPUT_TOKENS_MAX:-512}"
CONCURRENCY="${CONCURRENCY:-1,2,4,8}"
RANDOM_SEED="${RANDOM_SEED:-12345}"
REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-1800}"
PROGRESS_INTERVAL="${PROGRESS_INTERVAL:-15}"
WARN_GDS_COMPAT="${WARN_GDS_COMPAT:-1}"

GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_COUNT="${GPU_COUNT:-${TENSOR_PARALLEL_SIZE}}"
TPOT_STAT="${TPOT_STAT:-p90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-1800}"
HEALTH_INTERVAL="${HEALTH_INTERVAL:-5}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
VLLM_PID=""

if [[ "${DRY_RUN}" != "1" \
    && ( "${MODE}" == "kvtc" || "${MODE}" == "kvtc-posix" \
        || "${MODE}" == "gds" || "${MODE}" == "posix" || "${MODE}" == "all" ) \
    && ! -f "${KVTC_CONFIG_PATH}" ]]; then
    echo "ERROR: KVTC calibration file not found: ${KVTC_CONFIG_PATH}" >&2
    exit 1
fi

print_command() {
    printf '  '
    printf '%q ' "$@"
    printf '\n'
}

stop_server() {
    if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
        echo "Stopping vLLM (pid ${VLLM_PID})"
        kill "${VLLM_PID}" 2>/dev/null || true
        wait "${VLLM_PID}" 2>/dev/null || true
    fi
    VLLM_PID=""
}
trap stop_server EXIT INT TERM

health_ok() {
    curl --silent --show-error --fail --output /dev/null \
        "${SERVER_URL%/}/health" 2>/dev/null
}

clear_storage() {
    if [[ -z "${STORAGE_PATH}" || "${STORAGE_PATH}" == "/" ]]; then
        echo "ERROR: refusing to clear unsafe STORAGE_PATH=${STORAGE_PATH@Q}" >&2
        exit 1
    fi
    mkdir -p "${STORAGE_PATH}"
    rm -rf -- "${STORAGE_PATH:?}/"*
}

generate_config() {
    local mode="$1"
    local output="$2"
    local -a command=(
        "${PYTHON_BIN}" "${SCRIPT_DIR}/generate_lmcache_config.py"
        --mode "${mode}"
        --output "${output}"
        --storage-path "${STORAGE_PATH}"
        --pool-size "${NIXL_POOL_SIZE}"
        --buffer-size "${NIXL_BUFFER_SIZE}"
        --cpu-buffer-size-gb "${CPU_BUFFER_SIZE_GB}"
        --chunk-size "${CHUNK_SIZE}"
    )
    if [[ "${mode}" == "kvtc" || "${mode}" == "kvtc-posix" ]]; then
        command+=(
            --kvtc-config-path "${KVTC_CONFIG_PATH}"
            --kvtc-layout "${KVTC_LAYOUT}"
        )
        [[ -z "${KVTC_RANK_ID}" ]] || command+=(--kvtc-rank-id "${KVTC_RANK_ID}")
        [[ -z "${KVTC_BLOCK_SIZE}" ]] || \
            command+=(--kvtc-block-size "${KVTC_BLOCK_SIZE}")
        [[ "${DRY_RUN}" != "1" ]] || command+=(--skip-calibration-check)
    fi
    print_command "${command[@]}"
    "${command[@]}" >/dev/null
}

start_server() {
    local config_path="$1"
    local context_length="$2"
    local log_path="$3"
    local effective_max_model_len
    local -a extra_args=()

    if [[ -n "${MAX_MODEL_LEN}" ]]; then
        effective_max_model_len="${MAX_MODEL_LEN}"
    else
        effective_max_model_len=$((context_length
            + CONVERSATION_TURNS * (INPUT_TOKENS_MAX + OUTPUT_TOKENS_MAX)
            + 1024))
    fi
    if [[ -n "${VLLM_EXTRA_ARGS}" ]]; then
        read -r -a extra_args <<< "${VLLM_EXTRA_ARGS}"
    fi

    local -a command=(
        vllm serve "${MODEL}"
        --port "${PORT}"
        --max-model-len "${effective_max_model_len}"
        --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
        --tensor-parallel-size "${TENSOR_PARALLEL_SIZE}"
        --no-enable-prefix-caching
        --kv-transfer-config
        '{"kv_connector":"LMCacheConnectorV1","kv_role":"kv_both"}'
        "${extra_args[@]}"
    )

    echo "Starting vLLM; log=${log_path}"
    printf '  LMCACHE_CONFIG_FILE=%q ' "${config_path}"
    printf '%q ' "${command[@]}"
    printf '\n'
    if [[ "${DRY_RUN}" == "1" ]]; then
        return
    fi
    if health_ok; then
        echo "ERROR: ${SERVER_URL} already has a healthy server" >&2
        exit 1
    fi

    LMCACHE_CONFIG_FILE="${config_path}" \
        "${command[@]}" >"${log_path}" 2>&1 &
    VLLM_PID=$!

    local deadline=$((SECONDS + HEALTH_TIMEOUT))
    until health_ok; do
        if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
            echo "ERROR: vLLM exited during startup; see ${log_path}" >&2
            wait "${VLLM_PID}" || true
            VLLM_PID=""
            exit 1
        fi
        if (( SECONDS >= deadline )); then
            echo "ERROR: vLLM health timeout after ${HEALTH_TIMEOUT}s" >&2
            exit 1
        fi
        sleep "${HEALTH_INTERVAL}"
    done

    if [[ "${WARN_GDS_COMPAT}" == "1" ]] \
        && grep -qF "will use compat mode" "${log_path}"; then
        echo "WARNING: GDS compatibility mode detected; results are not native GDS" >&2
        echo "WARNING: see ${log_path}" >&2
    fi
}

run_cell() {
    local mode="$1"
    local config_path="$2"
    local context_length="$3"
    local concurrency_value="$4"
    local artifact_dir="${RESULTS_PATH}/${mode}/context_${context_length}/concurrency_${concurrency_value}"
    local log_path="${artifact_dir}/vllm.log"
    local -a workload=(
        "${PYTHON_BIN}" "${SCRIPT_DIR}/random_conversation.py"
        --model "${MODEL}"
        --url "${SERVER_URL}"
        --artifact-dir "${artifact_dir}"
        --clients "${CONVERSATION_CLIENTS}"
        --turns "${CONVERSATION_TURNS}"
        --initial-tokens "${context_length}"
        --input-tokens-min "${INPUT_TOKENS_MIN}"
        --input-tokens-max "${INPUT_TOKENS_MAX}"
        --output-tokens-min "${OUTPUT_TOKENS_MIN}"
        --output-tokens-max "${OUTPUT_TOKENS_MAX}"
        --concurrency "${concurrency_value}"
        --random-seed "${RANDOM_SEED}"
        --timeout "${REQUEST_TIMEOUT}"
        --progress-interval "${PROGRESS_INTERVAL}"
    )

    mkdir -p "${artifact_dir}"
    echo "Cell: mode=${mode}, context=${context_length}, concurrency=${concurrency_value}"
    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "  would clear ${STORAGE_PATH}"
    else
        clear_storage
    fi
    start_server "${config_path}" "${context_length}" "${log_path}"
    print_command "${workload[@]}"
    if [[ "${DRY_RUN}" != "1" ]]; then
        "${workload[@]}"
        stop_server
    fi
}

plot_context() {
    local context_length="$1"
    local output_dir="${RESULTS_PATH}/pareto/context_${context_length}"
    local -a command=(
        "${PYTHON_BIN}" "${SCRIPT_DIR}/plot_pareto.py"
        --context-length "${context_length}"
        --gpu-count "${GPU_COUNT}"
        --tpot-stat "${TPOT_STAT}"
        --output-json "${output_dir}/pareto.json"
        --output-png "${output_dir}/pareto.png"
    )
    local mode concurrency_value cell_dir
    for mode in "${modes[@]}"; do
        for concurrency_value in "${concurrency_values[@]}"; do
            concurrency_value="${concurrency_value//[[:space:]]/}"
            [[ -n "${concurrency_value}" ]] || continue
            cell_dir="${RESULTS_PATH}/${mode}/context_${context_length}/concurrency_${concurrency_value}"
            command+=(--profile "${mode}:${concurrency_value}:${cell_dir}")
        done
    done
    print_command "${command[@]}"
    if [[ "${DRY_RUN}" != "1" ]]; then
        "${command[@]}"
    fi
}

case "${MODE}" in
    all)
        modes=(vanilla nvcomp kvtc vanilla-posix kvtc-posix)
        ;;
    gds)
        modes=(vanilla nvcomp kvtc)
        ;;
    posix)
        modes=(vanilla-posix kvtc-posix)
        ;;
    *)
        modes=("${MODE}")
        ;;
esac

IFS=',' read -r -a context_values <<< "${CONTEXT_LENGTHS}"
IFS=',' read -r -a concurrency_values <<< "${CONCURRENCY}"

for mode in "${modes[@]}"; do
    config_path="${RESULTS_PATH}/configs/lmcache_${mode}.yaml"
    generate_config "${mode}" "${config_path}"
    for context_length in "${context_values[@]}"; do
        context_length="${context_length//[[:space:]]/}"
        [[ -n "${context_length}" ]] || continue
        for concurrency_value in "${concurrency_values[@]}"; do
            concurrency_value="${concurrency_value//[[:space:]]/}"
            [[ -n "${concurrency_value}" ]] || continue
            run_cell \
                "${mode}" "${config_path}" \
                "${context_length}" "${concurrency_value}"
        done
    done
done

for context_length in "${context_values[@]}"; do
    context_length="${context_length//[[:space:]]/}"
    [[ -n "${context_length}" ]] || continue
    plot_context "${context_length}"
done
