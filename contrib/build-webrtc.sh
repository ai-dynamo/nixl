#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Builds WebRTC into /usr/local/webrtc. Runs as root in an Ubuntu 22.04 image
# build, with webrtc.patch next to it: Dockerfile.webrtc and the webrtc_build
# stage of Dockerfile.manylinux. Ubuntu 22.04 (glibc 2.35) because
# webrtcbuilds/depot_tools require a supported Ubuntu release. Linkers with
# glibc 2.35+ are required.
# Env: APT_MIRROR (optional apt mirror), NPROC (default: all cores).

set -e

WEBRTCBUILDS_SHA256="7c3c008dcd90cc338fd3b408c740b9a547b75f2b5464b86dddc55a2f3d887f7e"
WEBRTCBUILDS_DIR="webrtcbuilds-4bc7a6b7006e2bbe514aac6570c2b85c331e08e9"

export DEBIAN_FRONTEND=noninteractive
cd "$(dirname "$(readlink -f "$0")")"

# Optional apt mirror override, e.g. for CI environments with an internal
# Ubuntu mirror. Empty (default) keeps the public archive/ports.ubuntu.com.
# Write classic sources.list entries on Ubuntu 22.04. Bare ubuntu:22.04 does
# not ship ca-certificates, so bootstrap it for HTTPS mirrors before normal
# TLS-verified apt-get runs below.
if [ -n "$APT_MIRROR" ]; then
    . /etc/os-release
    grep -rlE 'archive\.ubuntu\.com|security\.ubuntu\.com|ports\.ubuntu\.com' /etc/apt/sources.list /etc/apt/sources.list.d/ 2>/dev/null | xargs -r rm -f
    printf '%s\n' \
        "deb [trusted=yes] $APT_MIRROR $VERSION_CODENAME main restricted universe multiverse" \
        "deb [trusted=yes] $APT_MIRROR $VERSION_CODENAME-updates main restricted universe multiverse" \
        "deb [trusted=yes] $APT_MIRROR $VERSION_CODENAME-backports main restricted universe multiverse" \
        "deb [trusted=yes] $APT_MIRROR $VERSION_CODENAME-security main restricted universe multiverse" \
        > /etc/apt/sources.list
    if [ ! -e /etc/ssl/certs/ca-certificates.crt ]; then
        case "$APT_MIRROR" in
            https://*)
                MIRROR_HOST="${APT_MIRROR#https://}"
                MIRROR_HOST="${MIRROR_HOST%%/*}"
                MIRROR_HOST="${MIRROR_HOST%%:*}"
                NOTLS="-o Acquire::https::${MIRROR_HOST}::Verify-Peer=false -o Acquire::https::${MIRROR_HOST}::Verify-Host=false"
                apt-get $NOTLS update -y
                apt-get $NOTLS install -y --no-install-recommends ca-certificates
                rm -rf /var/lib/apt/lists/* ;;
        esac
    fi
fi

# Install build dependencies required for webrtcbuilds and depot_tools
apt-get update -y
apt-get install -y ubuntu-keyring ca-certificates
apt-get update -y
apt-get -y install \
    ninja-build \
    libclang-dev \
    cmake \
    libgflags-dev \
    libprotobuf-dev \
    libaio-dev \
    libcpprest-dev \
    autotools-dev \
    automake \
    autoconf \
    libtool \
    libz-dev \
    flex \
    libgtest-dev \
    build-essential \
    python3-dev \
    python-is-python3 \
    clang \
    hwloc \
    libhwloc-dev \
    pkg-config \
    curl \
    git \
    lbzip2 \
    lsb-release \
    sudo \
    tzdata \
    unzip \
    wget \
    xz-utils
rm -rf /var/lib/apt/lists/*

# Ensure sudo calls inside webrtcbuilds/install-build-deps.sh remain noninteractive
# (sudo's default env_reset strips DEBIAN_FRONTEND, causing keyboard-configuration to hang).
echo 'debconf debconf/frontend select Noninteractive' | debconf-set-selections
echo 'Defaults env_keep += "DEBIAN_FRONTEND"' > /etc/sudoers.d/noninteractive
chmod 0440 /etc/sudoers.d/noninteractive

wget --tries=3 --waitretry=5 --no-verbose https://github.com/vsimon/webrtcbuilds/archive/4bc7a6b.zip -O webrtcbuilds.zip
echo "${WEBRTCBUILDS_SHA256}  webrtcbuilds.zip" | sha256sum -c -
unzip webrtcbuilds.zip
cd "$WEBRTCBUILDS_DIR"
patch -p1 < ../webrtc.patch
./build.sh -r bddd95b63fea8f1baa5461ec4dff23ba1ebac7f9
mkdir -p /usr/local/webrtc/include
cp -r out/webrtc*/include/* /usr/local/webrtc/include/
cp out/webrtc*/lib/Release/libwebrtc_full.a /usr/local/webrtc/libwebrtc.a
cp out/webrtc*/lib/Debug/libwebrtc_full.a /usr/local/webrtc/libwebrtc_debug.a
cd ..
rm -rf "$WEBRTCBUILDS_DIR" webrtcbuilds.zip
