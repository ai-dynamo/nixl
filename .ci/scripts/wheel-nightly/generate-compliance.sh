#!/bin/bash -eE
# nixl-dev-wheel-release: generates best-effort OSRB compliance data for a dev
# wheel set and publishes it to Artifactory, for the GitLab release-automation
# pipeline's nvbug:attach-license job to pick up (COMPLIANCE_FOLDER_URL) and
# attach to NVBug 5126992, since this nightly path has no GitHub Actions run
# to pull a pre-built license artifact from.
#
# Python: extracts the CycloneDX SBOM auditwheel already embeds in each wheel
#   (dist-info/sboms/auditwheel.cdx.json, baked in by nixl's own
#   `auditwheel repair` build step) -- nothing to (re)generate.
# Rust:   `cargo license --json` against src/bindings/rust/Cargo.toml at the
#   built commit (excludes nixl-sys itself, same tool
#   generate_rust_attributions.py already shells out to).
# C++:    `subprojects/*.wrap` + Dockerfile `ARG *_VERSION` lines, listed (not
#   license-resolved) for human review -- no generator exists for this today.
#
# This is a best-effort automated starting point, not a final attribution
# update: the attached note is for human review, same as every other nightly
# compliance attach in this pipeline.
#
# Usage: generate-compliance.sh <nixl-build-wheel build number>
# Env: WHEEL_REPO_URL, ARTIFACTORY_USER, ARTIFACTORY_TOKEN. Publishes
# dev/<build>/compliance-<build>.zip; trigger-gitlab-dev-release.sh derives
# that same path rather than reading a file this step wrote (not guaranteed
# visible to the next step in this matrix runner).

set +x
WHEEL_BUILD="${1:-}"
[[ "${WHEEL_BUILD}" =~ ^[0-9]+$ ]] \
  || { echo "ERROR: expected a nixl-build-wheel build number, got '${WHEEL_BUILD}'"; exit 1; }
: "${WHEEL_REPO_URL:?}" "${ARTIFACTORY_USER:?}" "${ARTIFACTORY_TOKEN:?}"

FOLDER_URL="${WHEEL_REPO_URL}/dev/${WHEEL_BUILD}"
WORKDIR="$(mktemp -d)"
trap 'rm -rf "${WORKDIR}"' EXIT
cd "${WORKDIR}"

curl -fsSL --retry 3 --retry-delay 2 -u "${ARTIFACTORY_USER}:${ARTIFACTORY_TOKEN}" \
  -o build-manifest.json "${FOLDER_URL}/build-manifest.json" \
  || { echo "ERROR: no build-manifest.json under dev/${WHEEL_BUILD}"; exit 1; }
NIXL_BLOCK="$(sed -n '/^  "nixl": {$/,/^  }/p' build-manifest.json)"
COMMIT="$(printf '%s\n' "${NIXL_BLOCK}" | sed -n 's/^ *"commit": "\([^"]*\)",\{0,1\}$/\1/p')"
VERSION="$(printf '%s\n' "${NIXL_BLOCK}" | sed -n 's/^ *"version": "\([^"]*\)",\{0,1\}$/\1/p')"
[[ "${COMMIT}" =~ ^[0-9a-f]{40}$ ]] \
  || { echo "ERROR: no NIXL commit in dev/${WHEEL_BUILD}/build-manifest.json"; exit 1; }
echo "Generating compliance data for nixl ${VERSION} @ ${COMMIT}"

command -v python3 >/dev/null || dnf install -y python3 >/dev/null
command -v git >/dev/null || dnf install -y git >/dev/null
command -v unzip >/dev/null || dnf install -y unzip >/dev/null
command -v zip >/dev/null || dnf install -y zip >/dev/null
command -v gcc >/dev/null || dnf install -y gcc >/dev/null
command -v python3 >/dev/null || { echo "ERROR: python3 is required and could not be installed"; exit 1; }

git clone --filter=blob:none --quiet "https://github.com/ai-dynamo/nixl.git" source
git -C source checkout --quiet "${COMMIT}"

# ─── Python: extract the SBOM(s) already embedded by auditwheel repair ───────
mkdir -p wheels sboms
LISTING="$(curl -fsSL -u "${ARTIFACTORY_USER}:${ARTIFACTORY_TOKEN}" \
  "https://artifactory.nvidia.com/artifactory/api/storage/sw-nbu-swx-nixl-pypi-local/dev/${WHEEL_BUILD}/")"
WHEEL_PATHS="$(printf '%s' "${LISTING}" | grep -oE '"uri" *: *"/[^"]+\.whl"' | sed -E 's/.*"(\/[^"]+)"/\1/')"
if [ -z "${WHEEL_PATHS}" ]; then
  echo "WARN: no .whl files listed under dev/${WHEEL_BUILD} — skipping Python SBOM extraction"
fi
for p in ${WHEEL_PATHS}; do
  fn="$(basename "${p}")"
  curl -fsSL -u "${ARTIFACTORY_USER}:${ARTIFACTORY_TOKEN}" "${FOLDER_URL}/${fn}" -o "wheels/${fn}"
  unzip -p "wheels/${fn}" '*/sboms/auditwheel.cdx.json' > "sboms/${fn}.cdx.json" 2>/dev/null \
    || echo "  ${fn}: no embedded SBOM (no bundled libs with resolvable provenance)"
done

python3 - "${VERSION}" sboms python-deps.csv <<'PY'
import glob, json, sys, csv
version, out = sys.argv[1], sys.argv[3]
rows = []
for f in glob.glob(f"{sys.argv[2]}/*.cdx.json"):
    try:
        data = json.load(open(f))
    except Exception:
        continue
    for c in data.get("components", []) or []:
        rows.append(["Python", c.get("name", ""), c.get("version", ""), f])
with open(out, "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["Language", "package", "version", "source_sbom"])
    w.writerows(rows)
print(f"  {len(rows)} component(s) from embedded wheel SBOM(s)")
PY

# ─── Rust: cargo-license against the built commit's Cargo.toml ───────────────
(
  which cargo >/dev/null 2>&1 \
    || { curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y >/dev/null; export PATH="$HOME/.cargo/bin:$PATH"; }
  cargo install --quiet cargo-license \
    || echo "  WARN: cargo install cargo-license failed, Rust deps will be empty"
  cd source
  cargo license --manifest-path src/bindings/rust/Cargo.toml --json > ../rust-license.json 2>/dev/null \
    || echo "[]" > ../rust-license.json
)
python3 - rust-license.json rust-deps.csv <<'PY'
import json, sys, csv
with open(sys.argv[1]) as f:
    try:
        entries = json.load(f)
    except Exception:
        entries = []
with open(sys.argv[2], "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["Language", "package", "version", "License"])
    for e in entries:
        if e.get("name") == "nixl-sys":
            continue
        w.writerow(["Rust", e.get("name", ""), e.get("version", ""), e.get("license", "")])
print(f"  {sum(1 for e in entries if e.get('name') != 'nixl-sys')} crate(s)")
PY

# ─── C++: list (not license-resolve) current .wrap + Dockerfile ARG deps ─────
{
  echo "component,version,source"
  for w in source/subprojects/*.wrap source/benchmark/nixlbench/subprojects/*.wrap; do
    [ -f "${w}" ] || continue
    dir=$(grep -m1 '^directory *= *' "${w}" | cut -d= -f2- | tr -d ' ')
    rev=$(grep -m1 '^revision *= *' "${w}" | cut -d= -f2- | tr -d ' ')
    [ -n "${dir}" ] && echo "${dir},${rev},${w#source/}"
  done
  grep -hoE '^ARG [A-Z0-9_]+_VERSION=.*' source/contrib/Dockerfile* source/.ci/dockerfiles/* 2>/dev/null \
    | sed -E 's/^ARG ([A-Z0-9_]+)_VERSION=(.*)$/\1,\2,Dockerfile ARG/'
} > cpp-deps.csv
echo "  $(($(wc -l < cpp-deps.csv) - 1)) C++ dep(s) listed (no license resolution — human review required)"

# ─── Bundle + publish ─────────────────────────────────────────────────────────
NOTE="baseline/BASELINE.md"
mkdir -p baseline
cat > "${NOTE}" <<EOF
# nixl dev ${VERSION} @ ${COMMIT} — automated compliance snapshot

- Python: component list from the wheel's embedded auditwheel CycloneDX SBOM.
- Rust: cargo-license output for src/bindings/rust (nixl-sys excluded).
- C++: current subprojects/*.wrap + Dockerfile ARG versions, **no license
  lookup** — needs manual review, same as nixl's existing manual OSRB process.

This is a best-effort automated snapshot for human review, not a final
attribution update.
EOF

ZIP="compliance-${WHEEL_BUILD}.zip"
zip -q "${ZIP}" python-deps.csv rust-deps.csv cpp-deps.csv "${NOTE}"
curl -fsSL -u "${ARTIFACTORY_USER}:${ARTIFACTORY_TOKEN}" -T "${ZIP}" "${FOLDER_URL}/${ZIP}"

echo "Published ${FOLDER_URL}/${ZIP}"
