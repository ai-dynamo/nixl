#!/bin/bash -eE
# nixl-dev-wheel-release: hands the dev wheel set a nixl-build-wheel run
# published under dev/<build number> to Dynamo's GitLab release pipeline
# (scan + dev release). Commit and version come from that
# folder's build-manifest.json, which exists only for a complete set.
# Usage: trigger-gitlab-dev-release.sh <nixl-build-wheel build number>
# Env: WHEEL_REPO_URL, ARTIFACTORY_PYPI_URL, GITLAB_REF, SONAR_BRANCH,
# BUILD_URL, ARTIFACTORY_USER/ARTIFACTORY_TOKEN, GITLAB_TRIGGER_URL,
# GITLAB_TRIGGER_TOKEN.
# The trigger URL is internal and this repo's logs are quoted on public
# PRs: it never goes on a command line and is redacted from curl's errors.

set +x
WHEEL_BUILD="${1:-}"
[[ "${WHEEL_BUILD}" =~ ^[0-9]+$ ]] \
  || { echo "ERROR: expected a nixl-build-wheel build number, got '${WHEEL_BUILD}'"; exit 1; }
: "${WHEEL_REPO_URL:?}" "${ARTIFACTORY_PYPI_URL:?}" "${GITLAB_REF:?}" "${SONAR_BRANCH:?}" "${BUILD_URL:?}"
: "${ARTIFACTORY_USER:?}" "${ARTIFACTORY_TOKEN:?}" "${GITLAB_TRIGGER_URL:?}" "${GITLAB_TRIGGER_TOKEN:?}"

FOLDER_URL="${WHEEL_REPO_URL}/dev/${WHEEL_BUILD}"
rm -f build-manifest.json gitlab-response.json gitlab-pipeline-url.txt
curl -fsSL --retry 3 --retry-delay 2 -u "${ARTIFACTORY_USER}:${ARTIFACTORY_TOKEN}" \
  -o build-manifest.json "${FOLDER_URL}/build-manifest.json" \
  || { echo "ERROR: no build-manifest.json under dev/${WHEEL_BUILD} - not a complete dev wheel set"; exit 1; }

# merge_build_manifest.py writes it with indent=2, so the top-level "nixl"
# object is the only block these keys are read from.
NIXL_BLOCK="$(sed -n '/^  "nixl": {$/,/^  }/p' build-manifest.json)"
COMMIT="$(printf '%s\n' "${NIXL_BLOCK}" | sed -n 's/^ *"commit": "\([^"]*\)",\{0,1\}$/\1/p')"
VERSION="$(printf '%s\n' "${NIXL_BLOCK}" | sed -n 's/^ *"version": "\([^"]*\)",\{0,1\}$/\1/p')"
grep -q '^  "complete": true,$' build-manifest.json \
  || { echo "ERROR: dev/${WHEEL_BUILD}/build-manifest.json is not marked complete"; exit 1; }
[[ "${COMMIT}" =~ ^[0-9a-f]{40}$ ]] \
  || { echo "ERROR: no NIXL commit in dev/${WHEEL_BUILD}/build-manifest.json"; exit 1; }
# Only dev-versioned wheels may enter the dev release.
[[ "${VERSION}" =~ ^[0-9]+(\.[0-9]+)*\.dev[0-9]+$ ]] \
  || { echo "ERROR: dev/${WHEEL_BUILD} holds version '${VERSION}', not a dev version"; exit 1; }
echo "Dev wheel set dev/${WHEEL_BUILD}: nixl ${VERSION} @ ${COMMIT}"

# generate-compliance.sh's output path is deterministic from WHEEL_BUILD, so
# this is derived rather than read from a file it wrote: the matrix runner
# doesn't guarantee a workspace file from one step is visible to the next.
# Best-effort (a failure in that step is only logged, not fatal) - existence
# check so a missing zip doesn't get passed down as a broken URL. A plain GET
# (discarding the body), not --head: verified against a real run that HEAD
# unreliably fails here even when the object was just published seconds
# earlier, while GET (same as every other Artifactory fetch in this script)
# does not.
COMPLIANCE_CANDIDATE="${FOLDER_URL}/compliance-${WHEEL_BUILD}.zip"
COMPLIANCE_URL=""
curl -fsSL -u "${ARTIFACTORY_USER}:${ARTIFACTORY_TOKEN}" "${COMPLIANCE_CANDIDATE}" -o /dev/null 2>&1 \
  && COMPLIANCE_URL="${COMPLIANCE_CANDIDATE}"

# One attempt, no retry: a POST whose response is lost may still have
# created the pipeline, and a retry would start a second one.
GITLAB_HOST="$(printf '%s' "${GITLAB_TRIGGER_URL}" | sed -E 's|^[a-z]+://([^/:]+).*|\1|')"
rc=0
HTTP_CODE="$(curl -sS --max-time 60 -o gitlab-response.json -w '%{http_code}' --config - 2>curl-error.txt <<EOF
url = "${GITLAB_TRIGGER_URL}"
form-string = "token=${GITLAB_TRIGGER_TOKEN}"
form-string = "ref=${GITLAB_REF}"
form-string = "variables[PIPELINE_TYPE]=security"
form-string = "variables[RELEASE_TYPE]=nightly"
form-string = "variables[PROJECT]=nixl"
form-string = "variables[ARTIFACTS]=wheel"
form-string = "variables[WHEEL_VERSION]=${VERSION}"
form-string = "variables[NIGHTLY_TAG]=${VERSION}"
form-string = "variables[COMMIT_SHA]=${COMMIT}"
form-string = "variables[SONAR_BRANCH]=${SONAR_BRANCH}"
form-string = "variables[ARTIFACTORY_PYPI_URL]=${ARTIFACTORY_PYPI_URL}"
form-string = "variables[WHEEL_FOLDER_URL]=${FOLDER_URL}"
form-string = "variables[COMPLIANCE_FOLDER_URL]=${COMPLIANCE_URL}"
form-string = "variables[JENKINS_BUILD_URL]=${BUILD_URL}"
form-string = "variables[DRY_RUN]=true"
EOF
)" || rc=$?
if [ "${rc}" -ne 0 ] || [ "${HTTP_CODE}" != "201" ]; then
  sed "s|${GITLAB_HOST}|<gitlab>|g" curl-error.txt
  echo "ERROR: GitLab pipeline trigger failed (curl exit ${rc}, HTTP ${HTTP_CODE:-none})"
  # GitLab's own reason, e.g. a variable the pipeline rejects.
  grep -oE '"(message|error)"[[:space:]]*:[[:space:]]*("[^"]*"|\{[^}]*\})' gitlab-response.json 2>/dev/null \
    | sed "s|${GITLAB_HOST}|<gitlab>|g" || true
  exit 1
fi

PIPELINE_ID="$(grep -oE '"id"[[:space:]]*:[[:space:]]*[0-9]+' gitlab-response.json | head -1 | grep -oE '[0-9]+$')"
# For the build description only - not echoed, it carries the internal host.
grep -oE '"web_url"[[:space:]]*:[[:space:]]*"[^"]+"' gitlab-response.json | head -1 \
  | sed 's/.*"\([^"]*\)"$/\1/' > gitlab-pipeline-url.txt
echo "Triggered GitLab dev release pipeline ${PIPELINE_ID:-<unknown id>} for nixl ${VERSION}"
