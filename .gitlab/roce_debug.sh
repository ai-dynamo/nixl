#!/bin/bash
# HPCINFRA-5187: find which layer fails on RoCE loopback (HW/verbs, UCX, or NIXL).
# Run inside the nixl-ci-dl-gpu-test container on the node under test.
# Usage: roce_debug.sh <out_dir> [roce_dev] [gtest_repeat]

set -u
OUT=${1:?usage: $0 <out_dir> [roce_dev] [gtest_repeat]}
ROCE_DEV=${2:-mlx5_6}
REPEAT=${3:-3}
STEP_TIMEOUT=600
INSTALL_DIR=/opt/nixl
ARCH=$(uname -m)

OUT="$OUT/$(hostname)-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1

export LD_LIBRARY_PATH=${INSTALL_DIR}/lib:${INSTALL_DIR}/lib/$ARCH-linux-gnu:${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins:/usr/local/lib:${LD_LIBRARY_PATH:-}
export NIXL_PLUGIN_DIR=${INSTALL_DIR}/lib/$ARCH-linux-gnu/plugins
export PATH=${INSTALL_DIR}/bin:$PATH
ulimit -c unlimited
cd "$OUT" || exit 1

declare -a SUMMARY

port_attr() { cat "/sys/class/infiniband/$1/ports/1/$2" 2>/dev/null; }

find_ib_dev() {
    local d
    for d in /sys/class/infiniband/*; do
        d=$(basename "$d")
        [[ $(port_attr "$d" link_layer) == InfiniBand && $(port_attr "$d" state) == *ACTIVE* ]] && { echo "$d"; return; }
    done
}

find_rocev2_gid() {
    local f idx
    for f in /sys/class/infiniband/"$1"/ports/1/gid_attrs/types/*; do
        idx=$(basename "$f")
        [[ $(cat "$f" 2>/dev/null) == "RoCE v2" ]] || continue
        [[ $(cat "/sys/class/infiniband/$1/ports/1/gids/$idx") == 0000:0000:0000:0000:0000:0000:0000:0000 ]] && continue
        echo "$idx"; return
    done
}

snap() {
    local dev=$1 tag=$2 f
    for f in /sys/class/infiniband/"$dev"/ports/1/counters/* /sys/class/infiniband/"$dev"/ports/1/hw_counters/*; do
        [ -f "$f" ] && echo "$(basename "$(dirname "$f")")/$(basename "$f") $(cat "$f" 2>/dev/null)"
    done > "counters.$dev.$tag"
}

delta() {
    local dev=$1 tag=$2
    echo "== $dev counter deltas during $tag (non-zero) =="
    join "counters.$dev.$tag.before" "counters.$dev.$tag.after" |
        awk '{d = $3 - $2; if (d != 0) printf "  %-45s %+d\n", $1, d}'
}

record() {
    local name=$1 rc=$2 res=PASS
    [ "$rc" = 124 ] && res=TIMEOUT
    [ "$rc" != 0 ] && [ "$rc" != 124 ] && res="FAIL(rc=$rc)"
    SUMMARY+=("$(printf '%-55s %s' "$name" "$res")")
    echo ">>> $name: $res"
}

step() {
    local name=$1 dev=$2; shift 2
    echo; echo "######## $name ########"
    snap "$dev" "$name.before"
    "$@" > "$name.log" 2>&1
    local rc=$?
    snap "$dev" "$name.after"
    tail -n 40 "$name.log"
    delta "$dev" "$name"
    record "$name" "$rc"
}

pingpong() {
    local bin=$1 dev=$2 gid=$3 port=$4; shift 4
    local gidarg=()
    [ -n "$gid" ] && gidarg=(-g "$gid")
    timeout $STEP_TIMEOUT "$bin" -d "$dev" -i 1 "${gidarg[@]}" -p "$port" "$@" &
    local srv=$!
    sleep 2
    timeout $STEP_TIMEOUT "$bin" -d "$dev" -i 1 "${gidarg[@]}" -p "$port" "$@" localhost
    local rc=$?
    wait $srv; local src=$?
    [ $rc = 0 ] && rc=$src
    return $rc
}

perftest() {
    local dev=$1 tls=$2 port=$3; shift 3
    UCX_NET_DEVICES="$dev:1" UCX_TLS="$tls" timeout $STEP_TIMEOUT ucx_perftest -p "$port" &
    local srv=$!
    sleep 2
    UCX_NET_DEVICES="$dev:1" UCX_TLS="$tls" timeout $STEP_TIMEOUT ucx_perftest localhost -p "$port" "$@"
    local rc=$?
    wait $srv; local src=$?
    [ $rc = 0 ] && rc=$src
    return $rc
}

gtest_heavy() {
    timeout $((STEP_TIMEOUT * 3)) env "$@" UCX_HANDLE_ERRORS=bt UCX_IB_REG_METHODS=rcache \
        "$INSTALL_DIR/bin/gtest" \
        --gtest_filter='ucx*/TestTransfer.RandomSizes/*:ucx*/TestTransfer.ManyDescriptorsPayload/*' \
        --gtest_repeat="$REPEAT"
}

IB_DEV=$(find_ib_dev)
ROCE_GID=$(find_rocev2_gid "$ROCE_DEV")
ROCE_NETDEV=$(ls "/sys/class/infiniband/$ROCE_DEV/device/net" 2>/dev/null | head -1)

echo "==== 0. Node facts ===="
echo "host=$(hostname) roce_dev=$ROCE_DEV roce_netdev=${ROCE_NETDEV:-?} rocev2_gid=${ROCE_GID:-none} ib_dev=${IB_DEV:-none}"
{
    date; hostname; uname -a
    cat /sys/devices/virtual/dmi/id/product_name 2>/dev/null
    echo "== env (UCX/NCCL/NIXL) =="; env | grep -E '^(UCX|NCCL|NIXL)_' | sort
    echo "== ibv_devinfo -v =="; ibv_devinfo -v
    echo "== per-port summary =="
    for d in /sys/class/infiniband/*; do
        d=$(basename "$d")
        echo "$d fw=$(cat /sys/class/infiniband/$d/fw_ver) ll=$(port_attr "$d" link_layer) state=$(port_attr "$d" state) rate=$(port_attr "$d" rate) net=$(ls /sys/class/infiniband/$d/device/net 2>/dev/null | tr '\n' ' ')"
    done
    echo "== $ROCE_DEV GID table =="
    for f in /sys/class/infiniband/"$ROCE_DEV"/ports/1/gids/*; do
        i=$(basename "$f"); g=$(cat "$f")
        [ "$g" = 0000:0000:0000:0000:0000:0000:0000:0000 ] || echo "$i $g $(cat /sys/class/infiniband/$ROCE_DEV/ports/1/gid_attrs/types/$i 2>/dev/null) $(cat /sys/class/infiniband/$ROCE_DEV/ports/1/gid_attrs/ndevs/$i 2>/dev/null)"
    done
    if [ -n "$ROCE_NETDEV" ]; then
        echo "== $ROCE_NETDEV =="; ip -d addr show "$ROCE_NETDEV"
        cat "/sys/class/net/$ROCE_NETDEV/mtu"
        command -v ethtool >/dev/null && { ethtool -i "$ROCE_NETDEV"; ethtool --show-pause "$ROCE_NETDEV"; ethtool --show-priv-flags "$ROCE_NETDEV"; ethtool -S "$ROCE_NETDEV"; }
    fi
    echo "== roce sysfs knobs =="
    grep -r . "/sys/class/infiniband/$ROCE_DEV/device/roce_enable" 2>/dev/null
    grep -r . /sys/class/net/"$ROCE_NETDEV"/ecn 2>/dev/null | head -50
    echo "== ucx =="; ucx_info -v; ucx_info -d | grep -E 'Memory domain|Transport|Device'
} > node_facts.txt 2>&1
grep -E '^(mlx5|host|  )|fw=' node_facts.txt | head -30

echo; echo "==== 1. Plain verbs, no UCX ===="
if [ -n "$ROCE_GID" ]; then
    step 1a_rc_pingpong_roce_1MB   "$ROCE_DEV" pingpong ibv_rc_pingpong  "$ROCE_DEV" "$ROCE_GID" 18515 -s 1048576 -n 5000
    step 1b_srq_pingpong_roce_8k   "$ROCE_DEV" pingpong ibv_srq_pingpong "$ROCE_DEV" "$ROCE_GID" 18516 -s 8256 -n 200000 -q 16 -r 500
else
    echo "no RoCE v2 GID on $ROCE_DEV, skipping verbs RoCE steps"
fi
[ -n "$IB_DEV" ] && step 1c_rc_pingpong_ib_1MB "$IB_DEV" pingpong ibv_rc_pingpong "$IB_DEV" "" 18517 -s 1048576 -n 5000

echo; echo "==== 2. UCX only, no NIXL ===="
for tls in rc_x dc_x ud_x; do
    step "2_perftest_roce_${tls}_put_1MB" "$ROCE_DEV" perftest "$ROCE_DEV" "$tls" 13337 -t ucp_put_bw -s 1000000 -n 20000 -w 100
    step "2_perftest_roce_${tls}_am_8k"   "$ROCE_DEV" perftest "$ROCE_DEV" "$tls" 13338 -t ucp_am_bw  -s 8192    -n 500000 -w 1000
done
[ -n "$IB_DEV" ] && step 2_perftest_ib_rc_x_put_1MB "$IB_DEV" perftest "$IB_DEV" rc_x 13339 -t ucp_put_bw -s 1000000 -n 20000 -w 100

echo; echo "==== 3. NIXL heavy gtests ===="
step 3a_gtest_ci_exact_unpinned "$ROCE_DEV" gtest_heavy -u UCX_NET_DEVICES
step 3b_gtest_roce_only         "$ROCE_DEV" gtest_heavy UCX_NET_DEVICES="$ROCE_DEV:1" UCX_LOG_LEVEL=diag
[ -n "$IB_DEV" ] && step 3c_gtest_ib_only "$IB_DEV" gtest_heavy UCX_NET_DEVICES="$IB_DEV:1"

echo; echo "==================== SUMMARY $(hostname) ===================="
printf '%s\n' "${SUMMARY[@]}" | tee summary.txt
ls core* 2>/dev/null && echo "core files kept in $OUT"
echo "results: $OUT"
