#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Two-host load benchmark (see benchmark/basic/README.md).
#
# Runs on a control host (bash + ssh + tar + python3, no venv needed) and
# drives two hosts over ssh: host A is the owner (disk reads, RDMA writes), host B the
# requester. The generic part (ssh/localhost, payload staging, docker run, stale + exit cleanup)
# is benchmark/common/remote.sh. Per host it stages the NIXL wheels (unpacked) +
# bench_load.py + node.py + common/discover.py + common/nixl_env.py, starts one long-lived container of PERF_IMAGE
# (PERF_EXEC=docker; `--init` is always added) and runs benchmark/basic/node.py in it:
# discovery -> fio + ib_write_bw baselines -> bench_load.py local / remote / mixed -> report.
#
# Usage: run_two_host.sh [--local]
#   --local  (PERF_LOCAL=1) functional run of both roles on THIS host over loopback, no RDMA, no
#            docker, no fio / ib_write_bw baselines: HOST_A=HOST_B=localhost, PERF_EXEC=direct,
#            one storage dir under /dev/shm, a handful of 1 MiB objects, buffered I/O, 127.0.0.1. The
#            numbers are not a performance result. Every default below can still be overridden.
#
# Required (unless --local): HOST_A, HOST_B (ssh targets; the literal `localhost` means "the
# control host itself" and is run without ssh, e.g. HOST_B=localhost when run on host B).
# Everything else has a default:
#   PERF_SSH_OPTS     ssh options                        (BatchMode, no password prompts)
#   PERF_EXEC         docker | direct                    (direct: the ssh target IS the container)
#   PERF_IMAGE        image of the containers            (REQUIRED unless PERF_EXEC=direct; no default)
#   PERF_STORAGE      storage dirs on both hosts         ("/mnt/nvme0 /mnt/nvme1 /mnt/nvme2")
#   PERF_ADDR_FAMILY  auto | ipv6 | ipv4                 (RoCE v2 GID family, auto: IPv6 first)
#   PERF_CTRL_ADDR_A / PERF_CTRL_ADDR_B   control-path addresses (default: the RDMA address)
#   PERF_PAIRS        "mlx5_2:mlx5_0,mlx5_3:mlx5_1" device pairs A:B (default: discovered)
#   PERF_DISK_GIB, PERF_OBJECTS, PERF_DURATION, PERF_BATCH, PERF_INFLIGHT, PERF_FIO_SECS,
#   PERF_FIO_GIB, PERF_IB_SECS, PERF_IB_SIZE, PERF_IB_QPS, PERF_HUGEPAGES, PERF_HTTP_PORT
#   PERF_BLOCK_NAME_B block file name of B (default <prefix>-b.blk; A and B may be one host)
#   PERF_PREFIX       name prefix of everything created  (nixl_ssd_pooling-perf)
#   PERF_WORKDIR      payload dir on the hosts           (/tmp/<prefix>-<run id>)
#   PERF_RUN_ID       id of this run, part of the names on the hosts ($$ of the script)
#   PERF_OUT          result dir on this host           (perf-out)
#   PERF_WHEEL_DIR    directory with the NIXL wheels to benchmark (nixl_cu*-*.whl with NIXL SSD Pooling and
#                     nixl-*.whl; default: dist/ of the repository root)
#   PERF_OBJECT_SIZE  object size                        (8MiB; the pairing plan assumes 8 MiB)
#   PERF_DIRECT_IO    1: O_DIRECT block files, 0: buffered (--no-direct-io; default 1, 0 with --local)
#   PERF_BASELINES    1: discovery + RDMA pairing + fio + ib_write_bw (default), 0: skip them
#   PERF_UCX_TLS      UCX_TLS of the benchmark processes  (unset: UCX decides; `tcp,shm` without RDMA)
#   PERF_BENCH_ARGS   extra bench_load.py options for the nixl_ssd_pooling runs (one string)
#   PERF_NIXL         pip | image | auto                  (pip: the NIXL/UCX of the pip nixl wheel installed for
#                     PERF_PYTHON, the shipped configuration; image: the NIXL install of the container image)
#   PERF_CLEANUP      1: remove block/fio files, payload and containers at the end (default)
#   PERF_DRY_RUN      1: print the ssh/docker commands only
#   PERF_PYTHON       python in the container            (default python3; needs the pip nixl wheel for PERF_NIXL=pip)
#   OTEL_*, NIXL_SSD_POOLING_TRACE_DETAIL  forwarded to the benchmark processes when set (telemetry,
#                     runtime/ssd_pooling/docs/telemetry.md); unset by default, and unset for reference performance runs
#   PERF_DOCKER_RUN_ARGS  `docker run` settings (default: --gpus all --shm-size=10gb --network=host
#                     --device=/dev/infiniband --ulimit memlock=-1:-1 --cap-add=IPC_LOCK
#                     --cap-add=NET_ADMIN --security-opt seccomp=unconfined; the script adds --init)
set -euo pipefail

PERF_LOCAL="${PERF_LOCAL:-0}"
for arg in "$@"; do
    case "$arg" in
        --local) PERF_LOCAL=1 ;;
        -h | --help)
            sed -n '2,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d;s/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "run_two_host: unknown argument '$arg' (usage: run_two_host.sh [--local])" >&2
            exit 2
            ;;
    esac
done

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
common="$(cd "$here/../common" && pwd)"
root="$(cd "$here/../.." && pwd)"
cd "$root"

# Loopback defaults (--local): both roles on this host, small, buffered, no RDMA baselines.
if [[ "$PERF_LOCAL" == 1 ]]; then
    HOST_A="${HOST_A:-localhost}"
    HOST_B="${HOST_B:-localhost}"
    : "${PERF_EXEC:=direct}" "${PERF_BASELINES:=0}" "${PERF_DIRECT_IO:=0}" "${PERF_HUGEPAGES:=0}"
    : "${PERF_OBJECTS:=16}" "${PERF_OBJECT_SIZE:=1MiB}" "${PERF_DISK_GIB:=1}" "${PERF_DURATION:=3}"
    : "${PERF_BATCH:=4}" "${PERF_INFLIGHT:=2}" "${PERF_STORE_TIMEOUT:=300}" "${PERF_BENCH_TIMEOUT:=300}"
    : "${PERF_CTRL_ADDR_A:=127.0.0.1}" "${PERF_CTRL_ADDR_B:=127.0.0.1}"
    : "${PERF_STORAGE:=/dev/shm/${PERF_PREFIX:-nixl_ssd_pooling-perf}-1}" # two 1 GiB block files (A, B)
fi
HOST_A="${HOST_A:-}"
HOST_B="${HOST_B:-}"
PERF_EXEC="${PERF_EXEC:-docker}"
PERF_BASELINES="${PERF_BASELINES:-1}"
PERF_DIRECT_IO="${PERF_DIRECT_IO:-1}"
PERF_OBJECT_SIZE="${PERF_OBJECT_SIZE:-8MiB}"
PERF_UCX_TLS="${PERF_UCX_TLS:-}"
PERF_BENCH_ARGS="${PERF_BENCH_ARGS:-}"
PERF_SSH_OPTS="${PERF_SSH_OPTS:--o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30}"
PERF_STORAGE="${PERF_STORAGE:-/mnt/nvme0 /mnt/nvme1 /mnt/nvme2}"
PERF_ADDR_FAMILY="${PERF_ADDR_FAMILY:-auto}"
PERF_DISK_GIB="${PERF_DISK_GIB:-64}"
PERF_FIO_GIB="${PERF_FIO_GIB:-8}"
PERF_OBJECTS="${PERF_OBJECTS:-8192}"
PERF_DURATION="${PERF_DURATION:-20}"
PERF_BATCH="${PERF_BATCH:-64}"
PERF_INFLIGHT="${PERF_INFLIGHT:-16}"
PERF_FIO_SECS="${PERF_FIO_SECS:-10}"
PERF_IB_SECS="${PERF_IB_SECS:-10}"
PERF_IB_SIZE="${PERF_IB_SIZE:-1048576}"
PERF_IB_QPS="${PERF_IB_QPS:-4}"
PERF_HUGEPAGES="${PERF_HUGEPAGES:-1}"
PERF_HTTP_PORT="${PERF_HTTP_PORT:-18080}"
PERF_HTTP_PORT_B="${PERF_HTTP_PORT_B:-$((PERF_HTTP_PORT + 1))}" # B's own control port (differs from A's when both are the same host)
PERF_STORE_TIMEOUT="${PERF_STORE_TIMEOUT:-1800}"
PERF_BENCH_TIMEOUT="${PERF_BENCH_TIMEOUT:-1800}"
# Fixed container settings (same as the reference benchmark containers); the storage dirs are
# mounted at the same path (-v <dir>:<dir>, from PERF_STORAGE) and the payload dir is added.
PERF_DOCKER_RUN_ARGS="${PERF_DOCKER_RUN_ARGS:---gpus all --shm-size=10gb --network=host --device=/dev/infiniband --ulimit memlock=-1:-1 --cap-add=IPC_LOCK --cap-add=NET_ADMIN --security-opt seccomp=unconfined}"
PERF_CLEANUP="${PERF_CLEANUP:-1}"
PERF_DRY_RUN="${PERF_DRY_RUN:-0}"
PERF_PYTHON="${PERF_PYTHON:-python3}"
PERF_NIXL="${PERF_NIXL:-$([[ "$PERF_LOCAL" == 1 ]] && echo auto || echo pip)}"
# Everything this script creates on the hosts carries this prefix (containers, labels, payload dir,
# block/fio/tmp files); stale leftovers with the prefix are removed at the start.
PERF_PREFIX="${PERF_PREFIX:-nixl_ssd_pooling-perf}"
PERF_BLOCK_NAME="${PERF_BLOCK_NAME:-$PERF_PREFIX.blk}"
PERF_BLOCK_NAME_B="${PERF_BLOCK_NAME_B:-$PERF_PREFIX-b.blk}" # B's block files (distinct: A and B may be the same host)
PERF_FIO_NAME="${PERF_FIO_NAME:-$PERF_PREFIX-fio.bin}"
run_id="${PERF_RUN_ID:-$$}"
PERF_WORKDIR="${PERF_WORKDIR:-/tmp/$PERF_PREFIX-$run_id}"
out="${PERF_OUT:-perf-out}"
[[ "$out" = /* ]] || out="$root/$out"
PERF_COMMIT="${PERF_COMMIT:-$(git -C "$root" rev-parse HEAD 2>/dev/null || echo unknown)}"
PERF_IMAGE="${PERF_IMAGE:-}"
[[ -n "$PERF_IMAGE" || "$PERF_EXEC" == direct ]] || { echo "run_two_host: no image: set PERF_IMAGE" >&2; exit 1; }
export HOST_A HOST_B PERF_EXEC PERF_STORAGE PERF_ADDR_FAMILY PERF_DISK_GIB PERF_FIO_GIB \
    PERF_OBJECTS PERF_DURATION PERF_BATCH PERF_INFLIGHT PERF_FIO_SECS PERF_IB_SECS PERF_IB_SIZE \
    PERF_IB_QPS PERF_HUGEPAGES PERF_OBJECT_SIZE PERF_DIRECT_IO PERF_BASELINES PERF_LOCAL PERF_PREFIX PERF_HTTP_PORT PERF_IMAGE PERF_COMMIT PERF_BLOCK_NAME PERF_FIO_NAME

die() { rm_die "$@"; }
step() { rm_step "$@"; }

[[ -n "$HOST_A" && -n "$HOST_B" ]] || { echo "run_two_host: HOST_A (owner) and HOST_B (requester) are REQUIRED" >&2; exit 1; }
command -v python3 >/dev/null || { echo "run_two_host: python3 is needed on this host (plan/report scripts)" >&2; exit 1; }

# Generic remote execution (benchmark/common/remote.sh), configured from the PERF_* variables.
export RM_TOOL=run_two_host RM_PREFIX="$PERF_PREFIX" RM_WORKDIR="$PERF_WORKDIR" RM_RUN_ID="$run_id" RM_EXEC="$PERF_EXEC" \
    RM_IMAGE="$PERF_IMAGE" RM_DOCKER_RUN_ARGS="$PERF_DOCKER_RUN_ARGS" RM_SSH_OPTS="$PERF_SSH_OPTS" \
    RM_CLEANUP="$PERF_CLEANUP" RM_DRY_RUN="$PERF_DRY_RUN"
# shellcheck source=../common/remote.sh
. "$common/remote.sh"
read -r -a storage <<<"$PERF_STORAGE"
RM_MOUNTS=()
for d in "${storage[@]}"; do RM_MOUNTS+=(-v "$d:$d"); done
rm_init

url_host() { if [[ "$1" == *:* ]]; then echo "[$1]"; else echo "$1"; fi; }
host_of() { if [[ "$1" == A ]]; then echo "$HOST_A"; else echo "$HOST_B"; fi; }
side_name() { echo "$1" | tr 'AB' 'ab'; } # container name suffix
q() { rm_q "$@"; }

# telemetry_env: " NAME=value ..." (shell-quoted) for every OTEL_* and NIXL_SSD_POOLING_TRACE_DETAIL variable
# set on this host; empty when none is, which keeps telemetry off (runtime/ssd_pooling/docs/telemetry.md). Reference
# performance runs leave them unset.
telemetry_env() {
    local name out=""
    while IFS= read -r name; do
        out+=" $(printf '%q' "$name=${!name}")"
    done < <(compgen -e | grep -E '^(OTEL_|NIXL_SSD_POOLING_TRACE_DETAIL$)' || true)
    printf '%s' "$out"
}

# node SIDE ARGS...: benchmark/basic/node.py on that side (in its container, or directly)
node() {
    local side="$1"
    shift
    local script
    script="p=$(printf '%q' "$PERF_PYTHON"); [ -x \"\$p\" ] || p=python3; cd $(printf '%q' "$PERF_WORKDIR") && PERF_PREFIX=$(printf '%q' "$PERF_PREFIX") NIXL_SOURCE=$(printf '%q' "$PERF_NIXL")$(telemetry_env) exec \"\$p\" node.py $(q "$@")"
    rm_in "$(host_of "$side")" "$(side_name "$side")" "$script"
}

# stage_package DIR: the NIXL wheels (backend wheel with NIXL SSD Pooling + meta wheel), unpacked as is
# (the packages plus their relative-RUNPATH library directories), from PERF_WHEEL_DIR (default:
# dist/ of the repository root). A dry run stages an empty package.
stage_package() {
    local pkg="$1" dir="${PERF_WHEEL_DIR:-$root/../../dist}" backend meta
    backend=("$dir"/nixl_cu*-*.whl)
    meta=("$dir"/nixl-*.whl)
    if [[ ! -f "${backend[0]}" || ! -f "${meta[0]}" ]]; then
        if [[ "$PERF_DRY_RUN" == 1 ]]; then
            mkdir -p "$pkg" # nothing is run in a dry run
            return
        fi
        die "no NIXL wheels (nixl_cu*-*.whl and nixl-*.whl) in $dir (set PERF_WHEEL_DIR, or provide dist/*.whl via needs: build)"
    fi
    [[ ${#backend[@]} -eq 1 && ${#meta[@]} -eq 1 ]] || die "need exactly one nixl_cu*-*.whl and one nixl-*.whl in $dir"
    python3 -m zipfile -e "${backend[0]}" "$pkg"
    python3 -m zipfile -e "${meta[0]}" "$pkg"
}

stage_payload() {
    local tmp
    tmp="$(mktemp -d)"
    stage_package "$tmp/pkg"
    cp "$here/bench_load.py" "$here/node.py" "$common/discover.py" "$common/nixl_env.py" "$tmp/"
    rm_mktar "$tmp" "$tmp.tar"
    local side
    for side in A B; do rm_stage "$(host_of "$side")" "$tmp.tar"; done
    rm -rf "$tmp" "$tmp.tar"
}

status=failed
containers_started=0
staged=0
# EXIT hook of rm_install_trap (the containers still exist): report, collect logs, stop leftovers.
# shellcheck disable=SC2317,SC2329 # runs from the EXIT trap
finish() {
    local rc=$1 side
    # shellcheck disable=SC2046
    kill $(jobs -p) 2>/dev/null || true # background baselines still running after a failure
    export PERF_STATUS="$status"
    [[ $rc -eq 0 ]] || export PERF_STATUS="FAILED (exit $rc)"
    mkdir -p "$out/raw" "$out/logs"
    if [[ "$PERF_DRY_RUN" != 1 ]]; then
        python3 "$here/plan.py" report --out "$out" >/dev/null 2>&1 || true
        for side in A B; do
            if [[ $staged -eq 1 ]]; then
                mkdir -p "$out/logs/$side"
                rm_ssh "$(host_of "$side")" "tar -C $(printf '%q' "$PERF_WORKDIR")/out -cf - . 2>/dev/null" 2>/dev/null | tar -C "$out/logs/$side" -xf - 2>/dev/null
            fi
        done
    fi
    step "cleanup (PERF_CLEANUP=$PERF_CLEANUP)"
    for side in A B; do
        # Stop leftover processes always; remove the data only when asked to.
        local remove=""
        [[ "$PERF_CLEANUP" != 1 ]] || remove="--remove $PERF_BLOCK_NAME,$PERF_BLOCK_NAME_B,$PERF_FIO_NAME"
        if [[ $staged -eq 1 ]] && [[ "$PERF_EXEC" == direct || $containers_started -eq 1 ]]; then
            # shellcheck disable=SC2086
            node "$side" cleanup --outdir "$PERF_WORKDIR/out" --storage "$PERF_STORAGE" $remove >/dev/null 2>&1
        fi
    done
    if [[ "$PERF_LOCAL" == 1 && "$PERF_CLEANUP" == 1 && "$PERF_DRY_RUN" != 1 ]]; then
        rmdir "${storage[@]}" 2>/dev/null || true # the (empty) loopback storage dirs
    fi
    [[ ! -f "$out/perf-results.txt" ]] || { echo "---- $out/perf-results.txt"; cat "$out/perf-results.txt"; }
}
rm_install_trap finish
trap 'exit 130' INT # run the EXIT hook (stops the owner, removes the files) on ^C / kill too
trap 'exit 143' TERM

mkdir -p "$out/raw" "$out/logs"
step "run_two_host: A(owner)=$HOST_A B(requester)=$HOST_B exec=$PERF_EXEC image=$PERF_IMAGE"
step "ssh reachability"
rm_check_hosts "$HOST_A" "$HOST_B"

step "remove stale $PERF_PREFIX containers/dirs of earlier runs"
rm_remove_stale "$HOST_A"
rm_remove_stale "$HOST_B"
stage_payload
staged=1
if [[ "$PERF_EXEC" == docker ]]; then
    step "start containers"
    containers_started=1
    rm_start_container "$HOST_A" a
    rm_start_container "$HOST_B" b
fi

step "remove stale block/fio files ($PERF_BLOCK_NAME, $PERF_FIO_NAME)"
for s in A B; do node "$s" cleanup --outdir "$PERF_WORKDIR/out" --storage "$PERF_STORAGE" --remove "$PERF_BLOCK_NAME,$PERF_BLOCK_NAME_B,$PERF_FIO_NAME" >/dev/null || die "cleanup failed on $s"; done

if [[ "$PERF_BASELINES" == 1 ]]; then
step "discovery"
node A discover --storage "$PERF_STORAGE" >"$out/raw/discover_A.json" &
pa=$!
node B discover --storage "$PERF_STORAGE" >"$out/raw/discover_B.json" &
pb=$!
wait "$pa" || die "discovery failed on A"
wait "$pb" || die "discovery failed on B"
if [[ "$PERF_DRY_RUN" == 1 ]]; then
    A_CTRL="<ctrl-A>" B_CTRL="<ctrl-B>" A_UCX_DEVS="<ucx-devs-A>" B_UCX_DEVS="<ucx-devs-B>" A_UCX_GID="" B_UCX_GID=""
    A_CPU_NODE="<nvme-numa-A>" B_CPU_NODE="<nvme-numa-B>"
    DISKS="$(printf '%s,' "${storage[@]/%//$PERF_BLOCK_NAME}")"
    DISKS="${DISKS%,}"
    A_URL="http://[<ctrl-A>]:$PERF_HTTP_PORT"
    echo '{"tests":[...]}' >"$out/ib_tests.json"
else
    python3 "$here/plan.py" pair --a "$out/raw/discover_A.json" --b "$out/raw/discover_B.json" --out "$out"
    cp "$out/plan.json" "$out/raw/plan.json"
    # shellcheck disable=SC1091
    . "$out/plan.env"
fi

DISKS_B="${DISKS//"$PERF_BLOCK_NAME"/"$PERF_BLOCK_NAME_B"}"

step "baseline: fio (all storage dirs, both hosts)"
fio_args=(fio --dirs "${PERF_STORAGE// /,}" --name "$PERF_FIO_NAME" --gib "$PERF_FIO_GIB" --secs "$PERF_FIO_SECS")
node A "${fio_args[@]}" >"$out/raw/fio_A.json" &
pa=$!
node B "${fio_args[@]}" >"$out/raw/fio_B.json" &
pb=$!
wait "$pa" || die "fio failed on A"
wait "$pb" || die "fio failed on B"

step "baseline: ib_write_bw A -> B ($PERF_IB_SECS s per test)"
node B ib --role server --tests - <"$out/ib_tests.json" >/dev/null &
pb=$!
sleep 2
node A ib --role client --tests - <"$out/ib_tests.json" >"$out/raw/ib.json" || { wait "$pb" || true; die "ib_write_bw failed (client)"; }
wait "$pb" || die "ib_write_bw failed (server)"
else
    step "no RDMA discovery / baselines (PERF_BASELINES=0): control path $PERF_CTRL_ADDR_A / $PERF_CTRL_ADDR_B"
    for s in A B; do node "$s" mkdirs --storage "$PERF_STORAGE" >/dev/null || die "cannot create the storage dirs on $s"; done
    A_CTRL="${PERF_CTRL_ADDR_A:-127.0.0.1}" B_CTRL="${PERF_CTRL_ADDR_B:-127.0.0.1}" A_UCX_DEVS="" B_UCX_DEVS="" A_UCX_GID="" B_UCX_GID="" A_CPU_NODE="" B_CPU_NODE=""
    DISKS="$(printf '%s,' "${storage[@]/%//$PERF_BLOCK_NAME}")"
    DISKS="${DISKS%,}"
    A_URL="http://$(url_host "$A_CTRL"):$PERF_HTTP_PORT"
    DISKS_B="${DISKS//"$PERF_BLOCK_NAME"/"$PERF_BLOCK_NAME_B"}"
fi

step "nixl_ssd_pooling: stage 1 - A serve (store $PERF_OBJECTS objects, then serve)"
common=(--pkg "$PERF_WORKDIR/pkg" --script "$PERF_WORKDIR/bench_load.py" --outdir "$PERF_WORKDIR/out"
    --disk-gib "$PERF_DISK_GIB" --objects "$PERF_OBJECTS"
    --batch "$PERF_BATCH" --inflight "$PERF_INFLIGHT" --duration "$PERF_DURATION" --verify 1
    --timeout "$PERF_BENCH_TIMEOUT" --object-size "$PERF_OBJECT_SIZE")
# further bench_load.py options (node.py takes them after `--`, so they go last on every command line)
extra=()
[[ "$PERF_DIRECT_IO" == 1 ]] || extra+=(--no-direct-io)
read -r -a bench_args <<<"$PERF_BENCH_ARGS"
extra+=("${bench_args[@]+"${bench_args[@]}"}")
[[ -z "$PERF_UCX_TLS" ]] || common+=(--env "UCX_TLS=$PERF_UCX_TLS")
[[ ${#extra[@]} -eq 0 ]] || extra=(-- "${extra[@]}")
side_args() { # SIDE -> --ctrl/--ucx/--cpu-node arguments
    local c d g n
    if [[ "$1" == A ]]; then c=$A_CTRL d=$A_UCX_DEVS g=$A_UCX_GID n=$A_CPU_NODE; else c=$B_CTRL d=$B_UCX_DEVS g=$B_UCX_GID n=$B_CPU_NODE; fi
    printf '%s\n' --ctrl "$c" --ucx-devs "$d" --ucx-gid "$g"
    [[ -z "$n" ]] || printf '%s\n' --cpu-node "$n"
}
mapfile -t a_side < <(side_args A)
mapfile -t b_side < <(side_args B)
hp=()
[[ "$PERF_HUGEPAGES" != 1 ]] || hp=(--hugepages)

node A bench --mode serve --tag serve --name perf-a --disks "$DISKS" --http-port "$PERF_HTTP_PORT" "${common[@]}" "${a_side[@]}" --detach --timeout "$PERF_STORE_TIMEOUT" "${extra[@]+"${extra[@]}"}" \
    >"$out/raw/nx_serve_start.json" || die "serve did not come up on A"

step "nixl_ssd_pooling: B local (own data set on B's disks)"
node B bench --mode local --tag local --name perf-b --disks "$DISKS_B" --http-port "$PERF_HTTP_PORT_B" "${common[@]}" "${b_side[@]}" "${hp[@]}" "${extra[@]+"${extra[@]}"}" >"$out/raw/nx_local.json" || die "local run failed"
step "nixl_ssd_pooling: B remote (loads A's objects)"
node B bench --mode remote --tag remote --name perf-b --disks "$DISKS_B" --http-port "$PERF_HTTP_PORT_B" "${common[@]}" "${b_side[@]}" "${hp[@]}" --peer-url "$A_URL" "${extra[@]+"${extra[@]}"}" >"$out/raw/nx_remote.json" || die "remote run failed"
step "nixl_ssd_pooling: B mixed (ratio 0.5, A dedicated owner)"
node B bench --mode mixed --tag mixed --name perf-b --disks "$DISKS_B" --http-port "$PERF_HTTP_PORT_B" "${common[@]}" "${b_side[@]}" "${hp[@]}" --peer-url "$A_URL" "${extra[@]+"${extra[@]}"}" >"$out/raw/nx_mixed.json" || die "mixed run failed"
step "nixl_ssd_pooling: stop A serve"
node A bench-stop --tag serve --outdir "$PERF_WORKDIR/out" --ctrl "${A_CTRL}" --http-port "$PERF_HTTP_PORT" >"$out/raw/nx_serve.json" || die "serve on A reported errors"

status=passed
[[ "$PERF_DRY_RUN" == 1 ]] && status="dry-run"
exit 0
