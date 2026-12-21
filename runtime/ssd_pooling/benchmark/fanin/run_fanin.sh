#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Fan-in benchmark: one reader loads objects from N owners at once (benchmark/fanin/README.md).
#
# Runs on a control host (bash, ssh, tar, python3) and drives the hosts over ssh with the generic
# library benchmark/common/remote.sh. Stages the `fanin_bw` example binary, starts etcd on the
# reader host and one `fanin_bw serve` per owner (each stores its objects, prints READY), then
# runs `fanin_bw read` for every N in FANIN_NS and every repetition, and summarises
# (fanin_report.py; the exit code is 1 on failed objects, verify mismatches, an unverified owner).
#
# Usage: run_fanin.sh [--local] [--full]
#   --local  everything on THIS host (no ssh, no docker): reader, etcd and the owners as separate
#            processes over loopback (FANIN_EXEC=direct, disks under the work dir). A functional
#            check; the numbers are not a network result.
#   --full   the full workload (FANIN_PROFILE=full): 2048 objects of
#            32 MiB (64 GiB) per owner, batch 64, inflight 16, 20 s + 3 s warmup, N = 1..8, 3 reps.
#
# The default profile is SMALL (N = 2, 256 objects of 4 MiB per owner, batch 16, inflight 4, 5 s +
# 2 s warmup, 1 rep) and fits a small box. Settings (environment):
#   FANIN_READER      ssh target of the reader (and etcd)                (localhost)
#   FANIN_OWNERS      ssh targets of the owners o1, o2, ... (one each)   (--local: localhost x max N)
#   FANIN_PROFILE     small | full (the same as --full)                  (small)
#   FANIN_NS          owner counts to measure                            (small: "2", full: 1..8)
#   FANIN_REPS        repetitions per N, interleaved                     (small: 1, full: 3)
#   FANIN_OBJECTS, FANIN_SIZE, FANIN_BATCH, FANIN_INFLIGHT, FANIN_DURATION, FANIN_WARMUP
#   FANIN_BIN         fanin_bw binary on the control host (cargo build --release --example fanin_bw)
#   FANIN_NIXL_PREFIX NIXL install on the hosts (/opt/nixl-install): lib/<arch>-linux-gnu is put on
#                     LD_LIBRARY_PATH, its plugins/ is NIXL_PLUGIN_DIR
#   FANIN_STORAGE     storage dirs on every owner host, one disk file each ("/mnt/nvme0 /mnt/nvme1
#                     /mnt/nvme2"; --local: <workdir>/disks). Files <dir>/<prefix>-oI.blk, removed at the end
#   FANIN_ENV         extra environment of ALL benchmark processes, e.g. "UCX_NET_DEVICES=mlx5_0:1"
#                     (unset: automatic NIC selection; the processes get a clean environment otherwise)
#   FANIN_EXTRA_READ / FANIN_EXTRA_SERVE   extra fanin_bw options (one string), e.g. "--hugetlb"; the
#                     full profile serves with "--staging-slots 16 --staging-slot-bytes 2147483648 --stats-secs 10"
#   FANIN_ETCD_ADDR   address of the reader host as the owners reach it (reader host name; 127.0.0.1)
#   FANIN_ETCD_PORT   (23790 and the next port; --local: a free pair)
#   FANIN_EXEC        docker | direct (direct: the ssh targets already are the containers)  (docker)
#   FANIN_IMAGE       image of the containers (docker mode; REQUIRED, no default)
#   FANIN_MOUNTS      extra docker run arguments, one string, e.g. "-v /opt/nixl:/opt/nixl -v /mnt/nvme0:/mnt/nvme0"
#   FANIN_READY_TIMEOUT  seconds an owner may take to store its objects (3600)
#   FANIN_PREFIX, FANIN_WORKDIR, FANIN_OUT (fanin-out), FANIN_CLEANUP (1), FANIN_DRY_RUN (1: print only)
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
common="$(cd "$here/../common" && pwd)"
root="$(cd "$here/../.." && pwd)"

local_run=0
profile="${FANIN_PROFILE:-small}"
for arg in "$@"; do
    case "$arg" in
        --local) local_run=1 ;;
        --full) profile=full ;;
        -h | --help) sed -n '2,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//;$d'; exit 0 ;;
        *) echo "run_fanin.sh: unknown argument $arg" >&2; exit 2 ;;
    esac
done
d_serve=""
case "$profile" in
    small) d_ns="2" d_reps=1 d_objects=256 d_size=4194304 d_batch=16 d_inflight=4 d_duration=5 d_warmup=2 ;;
    full) d_ns="1 2 3 4 5 6 7 8" d_reps=3 d_objects=2048 d_size=33554432 d_batch=64 d_inflight=16 d_duration=20 d_warmup=3
        d_serve="--staging-slots 16 --staging-slot-bytes 2147483648 --stats-secs 10" ;;
    *) echo "run_fanin.sh: FANIN_PROFILE must be small or full" >&2; exit 2 ;;
esac

FANIN_NS="${FANIN_NS:-$d_ns}"
FANIN_REPS="${FANIN_REPS:-$d_reps}"
FANIN_OBJECTS="${FANIN_OBJECTS:-$d_objects}"
FANIN_SIZE="${FANIN_SIZE:-$d_size}"
FANIN_BATCH="${FANIN_BATCH:-$d_batch}"
FANIN_INFLIGHT="${FANIN_INFLIGHT:-$d_inflight}"
FANIN_DURATION="${FANIN_DURATION:-$d_duration}"
FANIN_WARMUP="${FANIN_WARMUP:-$d_warmup}"
FANIN_DRY_RUN="${FANIN_DRY_RUN:-0}"
FANIN_PREFIX="${FANIN_PREFIX:-nixl_ssd_pooling-fanin}"
FANIN_NIXL_PREFIX="${FANIN_NIXL_PREFIX:-/opt/nixl-install}"
FANIN_ENV="${FANIN_ENV:-}"
FANIN_EXTRA_READ="${FANIN_EXTRA_READ:-}"
FANIN_EXTRA_SERVE="${FANIN_EXTRA_SERVE-$d_serve}"
FANIN_ETCD_PORT="${FANIN_ETCD_PORT:-}"
FANIN_READY_TIMEOUT="${FANIN_READY_TIMEOUT:-3600}"
FANIN_BIN="${FANIN_BIN:-${CARGO_TARGET_DIR:-$root/target}/release/examples/fanin_bw}"
FANIN_READER="${FANIN_READER:-localhost}"
out="${FANIN_OUT:-fanin-out}"

if [[ $local_run == 1 ]]; then
    FANIN_EXEC="${FANIN_EXEC:-direct}"
    FANIN_READER=localhost
else
    FANIN_EXEC="${FANIN_EXEC:-docker}"
fi
max_n=0
for n in $FANIN_NS; do
    [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo "run_fanin.sh: bad owner count '$n' in FANIN_NS" >&2; exit 2; }
    ((n <= max_n)) || max_n=$n
done
((max_n > 0)) || { echo "run_fanin.sh: FANIN_NS is empty" >&2; exit 2; }
if [[ -z "${FANIN_OWNERS:-}" ]]; then
    [[ $local_run == 1 ]] || { echo "run_fanin.sh: FANIN_OWNERS (ssh targets, one per owner) is required without --local" >&2; exit 2; }
    FANIN_OWNERS="$(printf 'localhost %.0s' $(seq 1 "$max_n"))"
fi
read -r -a owners <<<"$FANIN_OWNERS"
((${#owners[@]} >= max_n)) || { echo "run_fanin.sh: FANIN_NS needs $max_n owners, FANIN_OWNERS has ${#owners[@]}" >&2; exit 2; }

export RM_TOOL=run_fanin.sh RM_PREFIX="$FANIN_PREFIX" RM_RUN_ID="$$" RM_EXEC="$FANIN_EXEC"
export RM_WORKDIR="${FANIN_WORKDIR:-/tmp/$FANIN_PREFIX-$$}"
FANIN_IMAGE="${FANIN_IMAGE:-}"
if [[ "$FANIN_EXEC" == docker && -z "$FANIN_IMAGE" ]]; then
    echo "run_fanin.sh: no image: set FANIN_IMAGE" >&2
    exit 1
fi
export RM_IMAGE="$FANIN_IMAGE"
export RM_CLEANUP="${FANIN_CLEANUP:-1}" RM_DRY_RUN="$FANIN_DRY_RUN"
# shellcheck disable=SC1091
. "$common/remote.sh"
# shellcheck disable=SC2034 # read by remote.sh
read -r -a RM_MOUNTS <<<"${FANIN_MOUNTS:-}"
rm_init

if [[ -n "${FANIN_STORAGE:-}" ]]; then
    read -r -a storage <<<"$FANIN_STORAGE"
elif [[ $local_run == 1 ]]; then
    storage=("$RM_WORKDIR/disks")
else
    storage=(/mnt/nvme0 /mnt/nvme1 /mnt/nvme2)
fi
if [[ -z "${FANIN_ETCD_ADDR:-}" ]]; then
    FANIN_ETCD_ADDR="${FANIN_READER#*@}"
    [[ "$FANIN_ETCD_ADDR" != localhost ]] || FANIN_ETCD_ADDR=127.0.0.1
fi
if [[ -z "$FANIN_ETCD_PORT" ]]; then
    FANIN_ETCD_PORT=23790
    # --local: a free port pair (client, client + 1), the default may belong to another run
    if [[ $local_run == 1 ]]; then
        FANIN_ETCD_PORT="$(python3 -c 'import socket
while True:
    a, b = socket.socket(), socket.socket()
    a.bind(("127.0.0.1", 0))
    port = a.getsockname()[1]
    try:
        b.bind(("127.0.0.1", port + 1))
        print(port)
        break
    except OSError:
        pass')"
    fi
fi
etcd_url="http://$FANIN_ETCD_ADDR:$FANIN_ETCD_PORT"
listen_addr=0.0.0.0
[[ $local_run != 1 ]] || listen_addr=127.0.0.1
# The environment of every benchmark process: clean (no stray UCX_* of the host), NIXL libraries,
# then FANIN_ENV (the NIC selection lives there).
nixl_lib="$FANIN_NIXL_PREFIX/lib/\$(uname -m)-linux-gnu"
proc_env="env -i PATH=\$PATH HOME=\${HOME:-/root} LD_LIBRARY_PATH=$nixl_lib:$FANIN_NIXL_PREFIX/lib:/usr/local/cuda/lib64 NIXL_PLUGIN_DIR=$nixl_lib/plugins $FANIN_ENV"

step() { rm_step "$@"; }
die() { rm_die "$@"; }
w="$RM_WORKDIR"
owner_name() { echo "o$1"; }
owner_host() { echo "${owners[$(($1 - 1))]}"; }
disks_of() { # OWNER INDEX -> the disk files, comma free, space separated
    local d
    for d in "${storage[@]}"; do printf '%s ' "$d/$FANIN_PREFIX-o$1.blk"; done
}

status=failed
staged=0
# EXIT hook of rm_install_trap (the containers still exist): stop the processes, fetch the logs,
# remove the disk files and the result summary.
# shellcheck disable=SC2317,SC2329 # runs from the EXIT trap
finish() {
    local rc=$1 i
    mkdir -p "$out/logs"
    if [[ $staged == 1 && "$FANIN_DRY_RUN" != 1 ]]; then
        for ((i = 1; i <= max_n; i++)); do
            rm_in "$(owner_host "$i")" "$(owner_name "$i")" "kill -TERM \$(cat $w/out/o$i.pid) 2>/dev/null; sleep 2; kill -KILL \$(cat $w/out/o$i.pid) 2>/dev/null; true" >/dev/null 2>&1
            rm_ssh "$(owner_host "$i")" "tar -C $(printf '%q' "$w")/out -cf - \$(cd $(printf '%q' "$w")/out && ls o$i.* 2>/dev/null) 2>/dev/null" 2>/dev/null | tar -C "$out/logs" -xf - 2>/dev/null
            if [[ "${FANIN_CLEANUP:-1}" == 1 ]]; then
                # shellcheck disable=SC2046
                rm_in "$(owner_host "$i")" "$(owner_name "$i")" "rm -f $(disks_of "$i")" >/dev/null 2>&1
            fi
        done
        rm_in "$FANIN_READER" r "kill \$(cat $w/out/etcd.pid) 2>/dev/null; true" >/dev/null 2>&1
        rm_ssh "$FANIN_READER" "tar -C $(printf '%q' "$w")/out -cf - etcd.log 2>/dev/null" 2>/dev/null | tar -C "$out/logs" -xf - 2>/dev/null
    fi
    [[ $rc -eq 0 ]] || status="FAILED (exit $rc)"
    echo "fanin: $status ($out)"
}
rm_install_trap finish
trap 'exit 130' INT
trap 'exit 143' TERM

[[ -x "$FANIN_BIN" || "$FANIN_DRY_RUN" == 1 ]] || die "no fanin_bw binary at $FANIN_BIN (cargo build --release --example fanin_bw, or set FANIN_BIN)"
mkdir -p "$out/runs" "$out/logs"
rm -f "$out"/runs/n*-rep*.json
step "fanin ($profile): reader=$FANIN_READER owners=${owners[*]:0:max_n} NS=[$FANIN_NS] reps=$FANIN_REPS exec=$FANIN_EXEC etcd=$etcd_url env='${FANIN_ENV:-<automatic NICs>}'"
hosts=("$FANIN_READER")
for ((i = 1; i <= max_n; i++)); do hosts+=("$(owner_host "$i")"); done
mapfile -t uniq_hosts < <(printf '%s\n' "${hosts[@]}" | sort -u)
rm_check_hosts "${uniq_hosts[@]}"
for h in "${uniq_hosts[@]}"; do rm_remove_stale "$h"; done

stage="$(mktemp -d)"
if [[ "$FANIN_DRY_RUN" == 1 ]]; then : >"$stage/fanin_bw"; else cp "$FANIN_BIN" "$stage/fanin_bw"; fi
rm_mktar "$stage" "$stage.tar"
for h in "${uniq_hosts[@]}"; do rm_stage "$h" "$stage.tar"; done
rm -rf "$stage" "$stage.tar"
staged=1
if [[ "$FANIN_EXEC" == docker ]]; then
    step "start containers"
    rm_start_container "$FANIN_READER" r
    for ((i = 1; i <= max_n; i++)); do rm_start_container "$(owner_host "$i")" "$(owner_name "$i")"; done
fi

step "etcd on the reader host ($etcd_url)"
rm_in "$FANIN_READER" r "cd $w && chmod +x fanin_bw && mkdir -p out etcd-data && { nohup etcd --data-dir $w/etcd-data --listen-client-urls http://$listen_addr:$FANIN_ETCD_PORT --advertise-client-urls $etcd_url --listen-peer-urls http://127.0.0.1:$((FANIN_ETCD_PORT + 1)) --initial-advertise-peer-urls http://127.0.0.1:$((FANIN_ETCD_PORT + 1)) --initial-cluster default=http://127.0.0.1:$((FANIN_ETCD_PORT + 1)) >out/etcd.log 2>&1 & echo \$! >out/etcd.pid; }; sleep 2; kill -0 \$(cat out/etcd.pid)" || die "etcd did not start"

step "owners: store $FANIN_OBJECTS objects of $FANIN_SIZE bytes each, then serve"
for ((i = 1; i <= max_n; i++)); do
    # shellcheck disable=SC2046
    rm_in "$(owner_host "$i")" "$(owner_name "$i")" "cd $w && chmod +x fanin_bw && mkdir -p out $(printf '%q ' "${storage[@]}") && { nohup $proc_env ./fanin_bw serve $(owner_name "$i") $(disks_of "$i") --etcd $etcd_url --objects $FANIN_OBJECTS --size $FANIN_SIZE $FANIN_EXTRA_SERVE >out/o$i.out 2>out/o$i.err & echo \$! >out/o$i.pid; }" || die "cannot start owner $i"
done
for ((i = 1; i <= max_n; i++)); do
    rm_in "$(owner_host "$i")" "$(owner_name "$i")" "for _ in \$(seq 1 $FANIN_READY_TIMEOUT); do grep -q '^READY' $w/out/o$i.out && exit 0; kill -0 \$(cat $w/out/o$i.pid) 2>/dev/null || { tail -5 $w/out/o$i.err >&2; exit 1; }; sleep 1; done; exit 1" || die "owner o$i did not become ready"
done

for ((rep = 1; rep <= FANIN_REPS; rep++)); do
    for n in $FANIN_NS; do
        names=""
        for ((i = 1; i <= n; i++)); do names+="o$i,"; done
        step "read: N=$n rep=$rep/$FANIN_REPS"
        rm_in "$FANIN_READER" r "cd $w && $proc_env ./fanin_bw read --etcd $etcd_url --owners ${names%,} --objects $FANIN_OBJECTS --size $FANIN_SIZE --batch $FANIN_BATCH --inflight $FANIN_INFLIGHT --duration $FANIN_DURATION --warmup $FANIN_WARMUP --json out/n$n-rep$rep.json $FANIN_EXTRA_READ >out/n$n-rep$rep.stdout 2>out/n$n-rep$rep.stderr" ||
            { rm_ssh "$FANIN_READER" "tail -5 $(printf '%q' "$w")/out/n$n-rep$rep.stderr" >&2 || true; die "read N=$n rep=$rep failed (see $out/logs)"; }
        rm_ssh "$FANIN_READER" "cat $(printf '%q' "$w")/out/n$n-rep$rep.json" >"$out/runs/n$n-rep$rep.json"
        rm_ssh "$FANIN_READER" "cat $(printf '%q' "$w")/out/n$n-rep$rep.stderr" >"$out/logs/n$n-rep$rep.stderr" 2>/dev/null || true
    done
done

status=passed
if [[ "$FANIN_DRY_RUN" == 1 ]]; then
    status=dry-run
else
    python3 "$here/fanin_report.py" "$out" --check | tee "$out/results.md" || status=failed
    [[ $status == passed ]] || die "failed objects, verify mismatches or an unverified owner (see $out/results.md)"
fi
exit 0
