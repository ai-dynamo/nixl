#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# shellcheck disable=SC1091
. "$(dirname "$0")/../.ci/scripts/common.sh"

set -e
set -x

export NVM_DIR="${HOME}/.nvm"
# shellcheck disable=SC1091
[ -s "${NVM_DIR}/nvm.sh" ] && . "${NVM_DIR}/nvm.sh"

AZURE_BLOB_GTEST=$(command -v azure_blob_gtest || true)
if [ -z "${AZURE_BLOB_GTEST}" ]; then
    if [ -n "${NIXL_PLUGIN_DIR:-}" ] && [ -f "${NIXL_PLUGIN_DIR}/libplugin_AZURE_BLOB.so" ]; then
        echo "ERROR: AZURE_BLOB plugin is built but azure_blob_gtest is missing from PATH" >&2
        exit 1
    fi
    echo "AZURE_BLOB plugin not built; skipping azure_blob_gtest"
    exit 0
fi

if ! command -v azurite-blob >/dev/null 2>&1; then
    echo "ERROR: azurite-blob not found in PATH" >&2
    exit 1
fi

AZ_ACCOUNT_NAME="nixl-ci-dev"
AZ_ACCOUNT_KEY="ZGV2c3RvcmVhY2NvdW50Mw=="   # "devstoreaccount3" base64
export AZURITE_ACCOUNTS="${AZ_ACCOUNT_NAME}:${AZ_ACCOUNT_KEY}"
AZURITE_WORKDIR=$(mktemp -d /tmp/nixl-azurite-XXXXXX)
AZURITE_PID=""

cleanup() {
    if [ -n "${AZURITE_PID}" ]; then
        echo "Stopping Azurite (PID ${AZURITE_PID})"
        kill "${AZURITE_PID}" 2>/dev/null || true
        wait "${AZURITE_PID}" 2>/dev/null || true
    fi
    if [ -n "${AZURITE_WORKDIR}" ]; then
        rm -rf "${AZURITE_WORKDIR}"
    fi
}
trap cleanup EXIT

AZURITE_PORT=$(get_next_tcp_port)

echo "Starting Azurite blob service on 127.0.0.1:${AZURITE_PORT} with custom account: ${AZ_ACCOUNT_NAME}"
azurite-blob --skipApiVersionCheck -l "${AZURITE_WORKDIR}" --blobHost 127.0.0.1 --blobPort "${AZURITE_PORT}" &
AZURITE_PID=$!
echo "Azurite blob PID: ${AZURITE_PID}"

wait_for_tcp_port 127.0.0.1 "${AZURITE_PORT}" 30

# Build a connection string targeting our custom account.
# azure_blob_gtest creates and deletes a unique container per test case.
export AZURE_STORAGE_CONNECTION_STRING="DefaultEndpointsProtocol=http;AccountName=${AZ_ACCOUNT_NAME};AccountKey=${AZ_ACCOUNT_KEY};BlobEndpoint=http://127.0.0.1:${AZURITE_PORT}/${AZ_ACCOUNT_NAME};"
unset AZURE_STORAGE_ACCOUNT_URL

echo "Running Azure Blob gtest: ${AZURE_BLOB_GTEST}"
"${AZURE_BLOB_GTEST}"

echo "Done."
