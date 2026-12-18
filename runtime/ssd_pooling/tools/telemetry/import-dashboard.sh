#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Import (overwrite) the NIXL SSD Pooling dashboard into a running Grafana, for an otel-lgtm that was
# not started by compose.yaml (a provisioned dashboard cannot be overwritten this way).
#
#   tools/telemetry/import-dashboard.sh [grafana-url] [user:password]
#   defaults: http://localhost:3000 admin:admin
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
url="${1:-http://localhost:3000}"
auth="${2:-admin:admin}"
python3 - "$here/dashboards/nixl.ssd_pooling.json" <<'PY' |
import json, sys
with open(sys.argv[1]) as handle:
    print(json.dumps({"dashboard": json.load(handle), "overwrite": True}))
PY
    curl -fsS -u "$auth" -H 'Content-Type: application/json' -X POST --data-binary @- "$url/api/dashboards/db"
echo
echo "dashboard: $url/d/nixl_ssd_pooling"
