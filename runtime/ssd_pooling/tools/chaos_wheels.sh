#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Run tests/chaos_test.py with every node on this host, on the NIXL wheels (nixl_cu13 + the nixl meta wheel, built with NIXL SSD Pooling).
#
# CHAOS_TRANSPORT selects how the nodes talk:
#   rdma     (default) loopback RDMA: RC/UD verbs on one RDMA NIC port, no TCP, no shared
#            memory between nodes. Needs an RDMA device in the container (/dev/infiniband,
#            memlock unlimited) and a UCX built against rdma-core (rc_mlx5): the UCX modules of
#            the wheel come from UCX_PATH.
#   default  the chaos test's own choice (UCX_TLS=tcp,cuda_copy unless UCX_TLS is set); runs on
#            any host.
# CHAOS_PROVIDER selects the metadata service (docs/chaos_test.md):
#   etcd     (default) needs etcd on PATH; it listens on free ports that chaos_test.py picks
#            (and retries), so concurrent runs on one host do not collide.
#   tcpstore a PyTorch TCPStore server in its own process (tests/with_tcpstore.py) on a port the
#            server picks; needs PyTorch in NIXL_SSD_POOLING_TCPSTORE_PYTHON (the Agents do not).
# Always needs: the NIXL wheels (WHEEL_DIR), installed into a throwaway virtual environment
# (no LD_LIBRARY_PATH, NIXL_PLUGIN_DIR or other NIXL: the nodes run on the wheel's NIXL/UCX).
# Environment (all optional):
#   WHEEL_DIR       directory with nixl_cu*-*.whl and nixl-*.whl (default: <repo root>/dist,
#                   the output of contrib/build-wheel.sh --build-ssd-pooling)
#   UCX_PATH        UCX install, only for the rc_mlx5 check below (default: /opt/nixl-install)
#   RDMA_DEVICE     rdma only, e.g. mlx5_2:1 (default: first ACTIVE port, IPv4-mapped GID
#                   preferred, else RoCE v2 link-local)
#   UCX_RC_MLX5_TIMEOUT, UCX_DC_MLX5_TIMEOUT  rdma only, default 250ms (UCX: 1s); see below
#   CHAOS_PROCS, CHAOS_DURATION, CHAOS_HEAL_SECS, CHAOS_DISK_BYTES, CHAOS_WORKDIR, CHAOS_SEED,
#   CHAOS_ARGS
#   CHAOS_USE_INSTALLED  1 = use the `nixl.ssd_pooling` already installed for PYTHON instead of
#                   installing the wheels (no WHEEL_DIR needed); tools/chaos_local.sh does this
#   NIXL_SSD_POOLING_TCPSTORE_PYTHON  tcpstore only: interpreter with PyTorch (default: PYTHON)
#   PYTHON          interpreter that creates the environment / runs chaos_test.py (default python3)
#   CHAOS_KEEP      1 = keep the whole work directory (node disks and key files, etcd data,
#                   unpacked wheel) for debugging; by default only logs/ is left behind
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
ucx="${UCX_PATH:-/opt/nixl-install}"
wheel_dir="${WHEEL_DIR:-$root/../../dist}"
use_installed="${CHAOS_USE_INSTALLED:-0}"
base_python="${PYTHON:-python3}"
transport="${CHAOS_TRANSPORT:-rdma}"
provider="${CHAOS_PROVIDER:-etcd}"
# A fresh directory by default: runs on one host must not share (and rm -rf) a fixed one.
workdir="${CHAOS_WORKDIR:-$(mktemp -d "${TMPDIR:-/tmp}/chaos-$transport.XXXXXX")}"

fail() {
    echo "chaos_wheels: $*" >&2
    # Leave a log where the other logs are.
    { mkdir -p "$workdir/logs" && echo "chaos_wheels: $*" >"$workdir/logs/preflight.log"; } || true
    exit 1
}

[[ "$transport" == rdma || "$transport" == default ]] ||
    fail "CHAOS_TRANSPORT must be rdma or default, not '$transport'"
[[ "$provider" == etcd || "$provider" == tcpstore ]] ||
    fail "CHAOS_PROVIDER must be etcd or tcpstore, not '$provider'"
shopt -s nullglob
backend_wheels=("$wheel_dir"/nixl_cu*-*.whl)
meta_wheels=("$wheel_dir"/nixl-*.whl)
shopt -u nullglob
if [[ "$use_installed" != 1 ]]; then
    [[ ${#backend_wheels[@]} -eq 1 && ${#meta_wheels[@]} -eq 1 ]] ||
        fail "need one nixl_cu*-*.whl and one nixl-*.whl in $wheel_dir (WHEEL_DIR)"
fi
if [[ "$provider" == etcd ]]; then
    command -v etcd >/dev/null || fail "etcd not on PATH"
else
    tcpstore_python="${NIXL_SSD_POOLING_TCPSTORE_PYTHON:-$base_python}"
    "$tcpstore_python" -c 'import torch.distributed' 2>/dev/null ||
        fail "PyTorch not importable by '$tcpstore_python' (set NIXL_SSD_POOLING_TCPSTORE_PYTHON)"
    export NIXL_SSD_POOLING_TCPSTORE_PYTHON="$tcpstore_python"
fi

# Pick an ACTIVE RDMA port. RoCE v2 works with any non-zero GID, so an IPv6 link-local
# GID (fe80::, derived from the MAC) is enough for loopback; prefer ports with an
# IPv4-mapped GID (::ffff:a.b.c.d) if there are any.
pick_device() {
    local dev port gid type fallback=""
    for dev in "${IB_SYSFS:-/sys/class/infiniband}"/*; do
        [[ -d "$dev" ]] || continue
        for port in "$dev"/ports/*; do
            [[ "$(cat "$port/state" 2>/dev/null)" == *ACTIVE* ]] || continue
            for gid in "$port"/gids/*; do
                case "$(cat "$gid" 2>/dev/null)" in
                    0000:0000:0000:0000:0000:0000:0000:0000 | "") continue ;;
                    0000:0000:0000:0000:0000:ffff:*) echo "$(basename "$dev"):$(basename "$port")"; return 0 ;;
                esac
                type="$(cat "$port/gid_attrs/types/$(basename "$gid")" 2>/dev/null || true)"
                if [[ "$type" == *"RoCE v2"* && -z "$fallback" ]]; then
                    fallback="$(basename "$dev"):$(basename "$port")"
                fi
            done
        done
    done
    [[ -n "$fallback" ]] && echo "$fallback"
}

# The nodes run on the NIXL/UCX of the wheel only: nothing of an installed NIXL may leak in.
if [[ "$use_installed" != 1 ]]; then
    unset NIXL_PLUGIN_DIR NIXL_PREFIX
    export LD_LIBRARY_PATH="/usr/local/cuda/lib64"
fi
if [[ "$transport" == rdma ]]; then
    device="${RDMA_DEVICE:-$(pick_device || true)}"
    [[ -n "$device" ]] || fail "no ACTIVE RDMA port with a RoCE v2 GID; this needs an RDMA host (/dev/infiniband)"
    export UCX_NET_DEVICES="$device"
    export UCX_TLS="${UCX_TLS:-rc_mlx5,ud_mlx5,self,cuda_copy}"
    # A transfer to a killed peer fails only after the retries of the reliable connection
    # ((7 + 1) x 1 s with UCX's defaults). Until then its task, and with it the Agent's close,
    # waits, and the cluster needs that much longer to be quiet (chaos_test.py --quiet-secs).
    # The test shortens the timeout, not the Agent: set the variables to try other values.
    export UCX_RC_MLX5_TIMEOUT="${UCX_RC_MLX5_TIMEOUT:-250ms}"
    export UCX_DC_MLX5_TIMEOUT="${UCX_DC_MLX5_TIMEOUT:-250ms}"

    # The UCX build must know the verbs transports, else UCX would silently find no transport.
    if [[ -x "$ucx/bin/ucx_info" ]]; then
        transports="$("$ucx/bin/ucx_info" -d)" # not piped to grep -q: pipefail + SIGPIPE
        [[ "$transports" == *"Transport: rc_mlx5"* ]] ||
            fail "UCX in $ucx has no rc_mlx5 (build UCX with rdma-core installed)"
    fi
    echo "chaos_wheels: rdma device=$device UCX_TLS=$UCX_TLS wheels=$wheel_dir"
else
    echo "chaos_wheels: default transport UCX_TLS=${UCX_TLS:-<chaos_test.py default>} wheels=$wheel_dir"
fi

rm -rf "$workdir"
# Only the logs are kept. Everything else (node disks of CHAOS_DISK_BYTES each and
# their .keys files, etcd's data directory with its 64 MB WAL segments, the unpacked wheel,
# generations.bin) is removed on every exit: success, failure, or a cancelled/timed-out run.
# shellcheck disable=SC2317 # run by the EXIT trap
cleanup() {
    if [[ "${CHAOS_KEEP:-0}" != 1 ]]; then
        find "$workdir" -mindepth 1 -maxdepth 1 ! -name logs -exec rm -rf {} + 2>/dev/null || true
    fi
}
trap cleanup EXIT
# The wheels in a throwaway virtual environment (numpy only: the nodes do not import PyTorch).
# The nodes inherit the environment, so they import the wheel's nixl.ssd_pooling.
python="$base_python"
if [[ "$use_installed" != 1 ]]; then
    "$base_python" -m venv "$workdir/venv" || fail "cannot create a virtual environment"
    python="$workdir/venv/bin/python"
    "$python" -m pip install -q --no-deps "${backend_wheels[0]}" "${meta_wheels[0]}" || fail "wheel install failed"
    "$python" -m pip install -q numpy || fail "numpy install failed"
    unset PYTHONPATH
fi
args=(--provider "$provider"
    --procs "${CHAOS_PROCS:-16}"
    --duration "${CHAOS_DURATION:-300}"
    --heal-secs "${CHAOS_HEAL_SECS:-15}"
    --workdir "$workdir")
[[ -z "${CHAOS_DISK_BYTES:-}" ]] || args+=(--disk-bytes "$CHAOS_DISK_BYTES")
[[ -z "${CHAOS_SEED:-}" ]] || args+=(--seed "$CHAOS_SEED")
# shellcheck disable=SC2206
args+=(${CHAOS_ARGS:-})

# In the background so that a TERM/INT/HUP of this script reaches chaos_test.py, which then
# stops its nodes and etcd (a foreground child would run on until it ends by itself).
chaos_pid=""
trap '[[ -z "$chaos_pid" ]] || kill -TERM "$chaos_pid" 2>/dev/null' TERM INT HUP
"$python" tests/chaos_test.py "${args[@]}" &
chaos_pid=$!
rc=0
wait "$chaos_pid" || rc=$?
# A trapped signal interrupts wait: let chaos_test.py finish its teardown first.
while kill -0 "$chaos_pid" 2>/dev/null; do
    wait "$chaos_pid" || rc=$?
done
trap - TERM INT HUP
# Exit 77 means "no etcd" (or no TCPStore server); here that is a failure, not a skip.
[[ $rc -ne 77 ]] || rc=1
exit $rc
