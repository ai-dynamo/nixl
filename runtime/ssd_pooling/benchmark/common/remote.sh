#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Generic remote-execution library of the benchmark orchestrators (benchmark/common/README.md).
# Source it (it sets no shell options and runs nothing):
#
#   RM_PREFIX=nixl_ssd_pooling-foo RM_RUN_ID=$$ RM_WORKDIR=/tmp/nixl_ssd_pooling-foo-$$ RM_IMAGE=...
#   . benchmark/common/remote.sh
#   rm_init
#
# Hosts are ssh targets; the literal `localhost` means "this machine" and is run with
# `bash -c`, without ssh. Everything created on a host carries RM_PREFIX (container names and
# labels, payload dir, ...); stale leftovers with the prefix are removed before a run and an
# EXIT trap removes everything again.
#
# Configuration (environment, set before rm_init):
#   RM_PREFIX            required, >= 6 chars of [A-Za-z0-9._-]; selects what is removed
#   RM_WORKDIR           required, payload dir on the hosts, must contain RM_PREFIX
#   RM_RUN_ID            id of this run (names/labels); default $$
#   RM_EXEC              docker (default) | direct (the ssh target already is the container)
#   RM_IMAGE             image for `docker run` (docker mode)
#   RM_DOCKER_RUN_ARGS   `docker run` settings (default: the settings below). `--init` is always
#                        added by rm_start_container: PID 1 must reap, else exited detached
#                        processes stay zombies
#   RM_MOUNTS            bash array of extra `docker run` args, e.g. (-v /mnt/nvme0:/mnt/nvme0)
#   RM_SSH_OPTS          ssh options (default: BatchMode, accept-new, timeouts)
#   RM_CLEANUP           1 (default): remove the payload dir at the end (containers always)
#   RM_DRY_RUN           1: print the ssh/docker commands instead of running them
#   RM_LABELS            extra labels "k=v k2=v2" added to the containers
#   RM_TOOL              name used in error messages

RM_DEFAULT_DOCKER_RUN_ARGS="--gpus all --shm-size=10gb --network=host --device=/dev/infiniband --ulimit memlock=-1:-1 --cap-add=IPC_LOCK --cap-add=NET_ADMIN --security-opt seccomp=unconfined"

rm_die() {
    echo "${RM_TOOL:-remote.sh}: $*" >&2
    exit 1
}
rm_step() { echo "=== $(date +%T) $*"; }
rm_q() { printf '%q ' "$@"; }                  # quote words for a remote shell
rm_sq() { printf "'%s'" "${1//\'/\'\\\'\'}"; } # single-quote one string

# rm_init: validate the configuration and parse the ssh options.
rm_init() {
    RM_EXEC="${RM_EXEC:-docker}"
    RM_RUN_ID="${RM_RUN_ID:-$$}"
    RM_DRY_RUN="${RM_DRY_RUN:-0}"
    RM_CLEANUP="${RM_CLEANUP:-1}"
    RM_LABELS="${RM_LABELS:-}"
    RM_DOCKER_RUN_ARGS="${RM_DOCKER_RUN_ARGS:-$RM_DEFAULT_DOCKER_RUN_ARGS}"
    RM_SSH_OPTS="${RM_SSH_OPTS:--o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30}"
    case "$RM_EXEC" in docker | direct) ;; *) rm_die "RM_EXEC must be docker or direct" ;; esac
    [[ "${RM_PREFIX:-}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{5,}$ ]] || rm_die "the prefix must be at least 6 characters of [A-Za-z0-9._-] (it selects what is removed)"
    [[ "${RM_WORKDIR:-}" == */"$RM_PREFIX"* ]] || rm_die "the work dir must contain the prefix '$RM_PREFIX' (it is removed at the end)"
    [[ "$RM_EXEC" != docker || -n "${RM_IMAGE:-}" ]] || rm_die "RM_IMAGE is required for RM_EXEC=docker"
    command -v ssh >/dev/null || rm_die "ssh is needed on the control host"
    read -r -a RM_SSH_OPTS_ARR <<<"$RM_SSH_OPTS"
    RM_MOUNTS=("${RM_MOUNTS[@]+"${RM_MOUNTS[@]}"}")
    RM_STAGED_HOSTS=()
    RM_STARTED=() # "host<TAB>container"
}

# rm_ssh HOST COMMAND-STRING: run on HOST (stdin passes through). Dry run: print only.
rm_ssh() {
    if [[ "$RM_DRY_RUN" == 1 ]]; then
        echo "[dry-run] ${1/#localhost/local (no ssh)}: $2" >&2
        [[ "$1" == localhost ]] || echo "[dry-run]   via: ssh ${RM_SSH_OPTS_ARR[*]} $1" >&2
        return 0
    fi
    if [[ "$1" == localhost ]]; then
        bash -c "$2"
    else
        # shellcheck disable=SC2029 # the command string is built (and quoted) by the caller
        ssh "${RM_SSH_OPTS_ARR[@]}" "$1" "$2"
    fi
}

# rm_cname NAME: container name <prefix>-<run id>-<name>
rm_cname() { echo "$RM_PREFIX-$RM_RUN_ID-$1"; }

# rm_in HOST NAME SCRIPT: run the shell script SCRIPT (a string) in container NAME on HOST
# (docker exec -i) or, with RM_EXEC=direct, directly on HOST.
rm_in() {
    local host="$1" name="$2" script="$3" inner
    if [[ "$RM_EXEC" == docker ]]; then
        inner="docker exec -i $(rm_cname "$name") bash -c $(rm_sq "$script")"
    else
        inner="bash -c $(rm_sq "$script")"
    fi
    rm_ssh "$host" "$inner"
}

# rm_check_hosts HOST...: ssh reachability (+ a usable docker in docker mode).
rm_check_hosts() {
    local h
    for h in "$@"; do
        rm_ssh "$h" "echo ssh ok: \$(hostname)" || rm_die "cannot ssh to $h"
        if [[ "$RM_EXEC" == docker ]]; then
            rm_ssh "$h" "docker version --format '{{.Server.Version}}' >/dev/null" || rm_die "docker unusable on $h"
        fi
    done
}

# rm_remove_stale HOST: remove containers (label <prefix>=1 or name <prefix>-*) and
# /tmp/<prefix>-* dirs of earlier runs (not the current work dir).
rm_remove_stale() {
    local host="$1" cmd p
    p="$(printf '%q' "$RM_PREFIX")"
    cmd=""
    if [[ "$RM_EXEC" == docker ]]; then
        cmd+="for id in \$(docker ps -aq --filter label=$p=1; docker ps -aq --filter name=^/$p-); do docker rm -f \$id >/dev/null 2>&1; done; "
    fi
    cmd+="for d in /tmp/$p-*; do [ -d \"\$d\" ] && [ \"\$d\" != $(printf '%q' "$RM_WORKDIR") ] && rm -rf \"\$d\"; done; true"
    rm_ssh "$host" "$cmd" || echo "${RM_TOOL:-remote.sh}: stale cleanup on $host failed (continuing)" >&2
}

# rm_mktar DIR TARFILE: archive the payload directory.
rm_mktar() { tar -C "$1" -cf "$2" .; }

# rm_stage HOST TARFILE: replace RM_WORKDIR on HOST by the archive (plus an empty out/ dir).
rm_stage() {
    local host="$1" tarfile="$2"
    rm_step "stage payload ($(du -h "$tarfile" 2>/dev/null | cut -f1)) to $host:$RM_WORKDIR"
    RM_STAGED_HOSTS+=("$host")
    if [[ "$RM_DRY_RUN" == 1 ]]; then
        echo "[dry-run] tar -cf - <payload> | ssh $host 'rm -rf $RM_WORKDIR && mkdir -p $RM_WORKDIR/out && tar -C $RM_WORKDIR -xf -'" >&2
    else
        rm_ssh "$host" "rm -rf $(printf '%q' "$RM_WORKDIR") && mkdir -p $(printf '%q' "$RM_WORKDIR")/out && tar -C $(printf '%q' "$RM_WORKDIR") -xf -" <"$tarfile"
    fi
}

# rm_start_container HOST NAME: long-lived container (sleep infinity) of RM_IMAGE with the
# prefix, labels, RM_DOCKER_RUN_ARGS, RM_MOUNTS and the work dir mounted at the same path.
rm_start_container() {
    local host="$1" name cmd run label
    name="$(rm_cname "$2")"
    RM_STARTED+=("$host"$'\t'"$name")
    cmd="docker rm -f $name >/dev/null 2>&1; (docker image inspect $(printf '%q' "$RM_IMAGE") >/dev/null 2>&1 || docker pull -q $(printf '%q' "$RM_IMAGE") >/dev/null)"
    run="docker run -d --name $name --label $RM_PREFIX=1 --init --label $RM_PREFIX.run=$RM_RUN_ID"
    for label in $RM_LABELS; do run+=" --label $(printf '%q' "$label")"; done
    run+=" $RM_DOCKER_RUN_ARGS"
    if [[ ${#RM_MOUNTS[@]} -gt 0 ]]; then run+=" $(rm_q "${RM_MOUNTS[@]}")"; fi
    run+=" -v $(printf '%q' "$RM_WORKDIR:$RM_WORKDIR")"
    run+=" --entrypoint sleep $(printf '%q' "$RM_IMAGE") infinity"
    echo "docker run on $host: $run" >&2
    rm_ssh "$host" "$cmd && $run"
}

# _rm_quiet HOST CMD: best-effort rm_ssh without output (the dry run prints the command).
_rm_quiet() {
    if [[ "$RM_DRY_RUN" == 1 ]]; then rm_ssh "$@"; else rm_ssh "$@" >/dev/null 2>&1; fi
}

# rm_teardown: remove the started containers, then (RM_CLEANUP=1) the payload dirs.
rm_teardown() {
    local item h
    for item in "${RM_STARTED[@]+"${RM_STARTED[@]}"}"; do
        _rm_quiet "${item%%$'\t'*}" "docker rm -f ${item#*$'\t'}"
    done
    if [[ "$RM_CLEANUP" == 1 ]]; then
        for h in "${RM_STAGED_HOSTS[@]+"${RM_STAGED_HOSTS[@]}"}"; do
            _rm_quiet "$h" "rm -rf $(printf '%q' "$RM_WORKDIR")"
        done
    fi
    return 0
}

# rm_install_trap [HOOK]: EXIT trap: runs `HOOK EXIT_CODE` (if given; the containers still
# exist, collect logs / stop processes there), then rm_teardown, then exits with the same code.
rm_install_trap() {
    RM_HOOK="${1:-}"
    trap '_rm_on_exit' EXIT
}
_rm_on_exit() {
    local rc=$?
    set +e
    trap - EXIT
    if [[ -n "${RM_HOOK:-}" ]]; then "$RM_HOOK" "$rc"; fi
    rm_teardown
    exit "$rc"
}
