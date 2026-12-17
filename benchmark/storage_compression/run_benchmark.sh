#!/usr/bin/env bash
# Run deterministic random conversations against in-process LMCache/NIXL.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE=""
DRY_RUN="${DRY_RUN:-0}"
COUNTERS="${COUNTERS:-0}"
for arg in "$@"; do
    case "${arg}" in
        vanilla|nvcomp|fake|kvtc|vanilla-posix|kvtc-posix|gds|posix|overhead|all)
            [[ -z "${MODE}" ]] || {
                echo "ERROR: specify exactly one mode" >&2
                exit 2
            }
            MODE="${arg}"
            ;;
        --dry-run)
            DRY_RUN=1
            ;;
        --counters)
            COUNTERS=1
            ;;
        -h|--help)
            echo "Usage: $0 {gds|posix|overhead|all|vanilla|nvcomp|fake|kvtc|vanilla-posix|kvtc-posix} [--dry-run] [--counters]"
            exit 0
            ;;
        *)
            echo "ERROR: unknown argument: ${arg}" >&2
            exit 2
            ;;
    esac
done
[[ -n "${MODE}" ]] || {
    echo "Usage: $0 {gds|posix|overhead|all|vanilla|nvcomp|fake|kvtc|vanilla-posix|kvtc-posix} [--dry-run] [--counters]" >&2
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
COUNTERS_INTERVAL="${COUNTERS_INTERVAL:-5}"
GDS_STATS_BIN="${GDS_STATS_BIN:-}"
COUNTERS_PID=""
COUNTERS_CUFILE_JSON=""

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

# --- GDS user-space counters (--counters) -------------------------------------------
# Needs gds_stats from the gds-tools package that matches libcufile, a cufile.json with
# profile.cufile_stats=3 and CUFILE_STATS_LEVEL=3 in the vLLM environment. gds_stats must
# run as the same user as the process it inspects.
find_gds_stats() {
    local candidate
    if [[ -n "${GDS_STATS_BIN}" ]]; then
        [[ -x "${GDS_STATS_BIN}" ]] && return 0
        return 1
    fi
    for candidate in /usr/local/cuda*/gds/tools/gds_stats "$(command -v gds_stats || true)"; do
        if [[ -n "${candidate}" && -x "${candidate}" ]]; then
            GDS_STATS_BIN="${candidate}"
            return 0
        fi
    done
    return 1
}

prepare_counters() {
    [[ "${COUNTERS}" == "1" ]] || return 0
    local source="${CUFILE_ENV_PATH_JSON:-/etc/cufile.json}"
    COUNTERS_CUFILE_JSON="${RESULTS_PATH}/configs/cufile_stats.json"
    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "  --counters: would write ${COUNTERS_CUFILE_JSON} from ${source} with cufile_stats=3"
        return 0
    fi
    if ! find_gds_stats; then
        echo "WARNING: --counters needs gds_stats (package gds-tools-<cuda>); not found," \
            "counters disabled. Set GDS_STATS_BIN to override." >&2
        COUNTERS=0
        return 0
    fi
    if [[ ! -r "${source}" ]]; then
        echo "WARNING: --counters: cannot read ${source}; counters disabled" >&2
        COUNTERS=0
        return 0
    fi
    mkdir -p "$(dirname "${COUNTERS_CUFILE_JSON}")"
    sed -E 's/("cufile_stats"[[:space:]]*:[[:space:]]*)[0-9]+/\13/' "${source}" \
        >"${COUNTERS_CUFILE_JSON}"
    if ! grep -qE '"cufile_stats"[[:space:]]*:[[:space:]]*3' "${COUNTERS_CUFILE_JSON}"; then
        echo "WARNING: --counters: no \"cufile_stats\" key in ${source}; counters disabled" >&2
        COUNTERS=0
    fi
}

# libcufile keeps its stats in SysV shared memory keyed by PID, and the segments outlive the
# process. With --ipc=host, leftovers from earlier runs collide with new processes that get the
# same (container) PID, and gds_stats then reports "version found: 0". Remove this user's idle
# stats segments before each cell; segments owned by other users can only be reported.
clear_stale_stats_segments() {
    command -v ipcs >/dev/null 2>&1 || return 0
    local me_name me_id shmid owner nattch bytes others=0
    me_name="$(id -un 2>/dev/null || true)"
    me_id="$(id -u)"
    while read -r _ shmid owner _ bytes nattch _; do
        [[ "${bytes}" == "${GDS_STATS_SHM_BYTES:-31888}" && "${nattch}" == "0" ]] || continue
        if [[ "${owner}" == "${me_id}" || ( -n "${me_name}" && "${owner}" == "${me_name}" ) ]]; then
            ipcrm -m "${shmid}" 2>/dev/null || true
        else
            others=$((others + 1))
        fi
    done < <(ipcs -m | awk 'NR > 3 && NF >= 6')
    if ((others > 0)); then
        echo "WARNING: ${others} idle cuFile stats segment(s) owned by another user remain;" \
            "a new process with a colliding PID would get no counters (ipcrm -m as that user)" >&2
    fi
}

# Direct and indirect children of vLLM that have libcufile mapped (the processes doing GDS I/O).
counter_pids() {
    local root="$1" pid
    local -a queue=("${root}") found=()
    while ((${#queue[@]})); do
        pid="${queue[0]}"
        queue=("${queue[@]:1}")
        if grep -q libcufile "/proc/${pid}/maps" 2>/dev/null; then
            found+=("${pid}")
        fi
        queue+=($(pgrep -P "${pid}" 2>/dev/null || true))
    done
    echo "${found[@]:-}"
}

sample_counters() {
    local out_dir="$1" pid tmp
    [[ -n "${VLLM_PID}" ]] || return 0
    for pid in $(counter_pids "${VLLM_PID}"); do
        tmp="${out_dir}/.gds_stats_pid${pid}.tmp"
        if timeout 20 "${GDS_STATS_BIN}" -p "${pid}" -l 3 >"${tmp}" 2>&1 \
            && grep -q "STATS VERSION" "${tmp}"; then
            mv -f "${tmp}" "${out_dir}/gds_stats_pid${pid}.txt"
        else
            rm -f "${tmp}"
        fi
    done
}

start_counters() {
    local out_dir="$1"
    [[ "${COUNTERS}" == "1" && "${DRY_RUN}" != "1" ]] || return 0
    (
        while sleep "${COUNTERS_INTERVAL}"; do
            sample_counters "${out_dir}" || true
        done
    ) &
    COUNTERS_PID=$!
}

stop_counters() {
    local out_dir="$1"
    [[ "${COUNTERS}" == "1" && "${DRY_RUN}" != "1" ]] || return 0
    if [[ -n "${COUNTERS_PID}" ]]; then
        kill "${COUNTERS_PID}" 2>/dev/null || true
        wait "${COUNTERS_PID}" 2>/dev/null || true
        COUNTERS_PID=""
    fi
    sample_counters "${out_dir}" || true
    summarize_counters "${out_dir}"
}

# One line per GPU: Read.*/Write.* counters from the per-GPU lines of gds_stats.
summarize_counters() {
    local out_dir="$1" file summary="${out_dir}/gds_counters.txt"
    : >"${summary}"
    for file in "${out_dir}"/gds_stats_pid*.txt; do
        [[ -f "${file}" ]] || continue
        awk -v src="$(basename "${file}")" '
            /^GPU [0-9]+\(UUID/ {
                gpu = $2
                sub(/\(.*/, "", gpu)
                split($0, halves, " Write:")
                sub(/ BufRegister:.*/, "", halves[2])
                n = split(halves[1], r, " ")
                m = split(halves[2], w, " ")
                line = src " GPU" gpu
                for (i = 1; i <= n; i++) if (r[i] ~ /^(posix|unalign|nvfs|p2pdma|dr|err|MiB|n)=/) line = line " Read." r[i]
                for (i = 1; i <= m; i++) if (w[i] ~ /^(posix|unalign|nvfs|p2pdma|dr|err|MiB|n)=/) line = line " Write." w[i]
                print line
            }' "${file}" >>"${summary}"
    done
    if [[ -s "${summary}" ]]; then
        echo "GDS counters (${summary}):"
        sed 's/^/  /' "${summary}"
    else
        echo "WARNING: no GDS counters captured for this cell (no process with libcufile," \
            "stats not enabled, or gds_stats failed)" >&2
    fi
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

    if [[ "${COUNTERS}" == "1" ]]; then
        CUFILE_ENV_PATH_JSON="${COUNTERS_CUFILE_JSON}" CUFILE_STATS_LEVEL=3 \
            LMCACHE_CONFIG_FILE="${config_path}" \
            "${command[@]}" >"${log_path}" 2>&1 &
    else
        LMCACHE_CONFIG_FILE="${config_path}" \
            "${command[@]}" >"${log_path}" 2>&1 &
    fi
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
    if [[ "${COUNTERS}" == "1" && "${mode}" != *-posix && "${DRY_RUN}" != "1" ]]; then
        clear_stale_stats_segments
    fi
    start_server "${config_path}" "${context_length}" "${log_path}"
    print_command "${workload[@]}"
    if [[ "${DRY_RUN}" != "1" ]]; then
        local cell_counters=0
        [[ "${COUNTERS}" == "1" && "${mode}" != *-posix ]] && cell_counters=1
        [[ "${cell_counters}" == "0" ]] || start_counters "${artifact_dir}"
        "${workload[@]}"
        [[ "${cell_counters}" == "0" ]] || stop_counters "${artifact_dir}"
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
    overhead)
        modes=(vanilla fake nvcomp)
        ;;
    *)
        modes=("${MODE}")
        ;;
esac

if [[ "${COUNTERS}" == "1" ]]; then
    case "${MODE}" in
        posix|vanilla-posix|kvtc-posix)
            echo "NOTE: --counters ignored: POSIX arms do not use cuFile"
            COUNTERS=0
            ;;
        *)
            prepare_counters
            ;;
    esac
fi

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
