#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Run with bash test/test_apt_mirror.sh. No Docker daemon or network required.
set -euo pipefail

repo=$(cd -- "$(dirname -- "$0")/.." && pwd)
fixture=$(mktemp -d)
trap 'rm -rf "$fixture"' EXIT
cd "$fixture"

scripts=(contrib/build-container.sh benchmark/nixlbench/contrib/build.sh)
for script in "${scripts[@]}"; do
    mkdir -p "$(dirname -- "$script")"
    cp "$repo/$script" "$script"
done
git init -q -b main
git -c user.name=Test -c user.email=test@example.com -c commit.gpgsign=false \
    -c core.hooksPath=/dev/null commit -q --allow-empty -m fixture
git -c tag.gpgSign=false tag v0.0.1

# Record the mirror build arg and detect accidental splitting into Docker flags.
cat > docker <<'EOF'
#!/bin/bash
[[ $1 == build ]] || exit 1
shift
while (($#)); do
    case $1 in
        --build-arg)
            case $2 in APT_MIRROR=*) printf '%s\n' "$2" ;; esac
            shift
            ;;
        --no-cache) printf '%s\n' "$1" ;;
    esac
    shift
done > docker-args
EOF
chmod +x docker

check() {
    local expected=$1
    shift
    rm -f docker-args
    if ! env -i PATH="$fixture:$PATH" "$@" > build.log 2>&1; then
        cat build.log >&2
        return 1
    fi
    local actual
    actual=$(< docker-args)
    if [[ $actual != "$expected" ]]; then
        printf '%s: expected Docker args <%s>, got <%s>\n' "$*" "$expected" "$actual" >&2
        return 1
    fi
}

mirror=https://mirror.example/ubuntu
cli=https://override.example/ubuntu
for script in "${scripts[@]}"; do
    check '' "$script"
    check '' APT_MIRROR= "$script"
    check "APT_MIRROR=$mirror" "APT_MIRROR=$mirror" "$script"
    check "APT_MIRROR=$cli" "$script" --apt-mirror "$cli"
    check "APT_MIRROR=$cli" "APT_MIRROR=$mirror" "$script" --apt-mirror "$cli"
    check "APT_MIRROR=$mirror --no-cache" "APT_MIRROR=$mirror --no-cache" "$script"
done
printf 'APT mirror tests passed for both build scripts.\n'
