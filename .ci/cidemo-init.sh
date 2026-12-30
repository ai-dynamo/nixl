#!/bin/bash -eE
set -o pipefail

# One tag per Dockerfile: the variable that holds it in the matrix YAMLs, then the
# files the image is built from. The tag is the last commit that touched any of
# them, so changing one Dockerfile rebuilds only its own images.
RXDM="contrib/gcp-rxdm-dxs"
IMAGE_TAGS=(
    "CI_BASE_TAG .ci/dockerfiles/Dockerfile.base .gitlab/build.sh .ci/scripts/common.sh contrib/doca.env"
    "CI_BUILD_HELPER_TAG .ci/dockerfiles/Dockerfile.build_helper"
    "CI_SLURM_HELPER_TAG .ci/dockerfiles/Dockerfile.slurm_helper"
    "CI_VLLM_BASE_TAG .ci/dockerfiles/Dockerfile.vllm-base"
    "CI_SGLANG_BASE_TAG .ci/dockerfiles/Dockerfile.sglang-base"
    "CI_WHEEL_BASE_TAG contrib/Dockerfile.manylinux contrib/doca.env contrib/build-webrtc.sh contrib/webrtc.patch"
    "CI_NIXL_BASE_TAG contrib/Dockerfile contrib/doca.env $RXDM"
    "CI_NIXLBENCH_BASE_TAG benchmark/nixlbench/contrib/Dockerfile contrib/doca.env $RXDM"
)

# Matrix YAML files that contain the CI_MANAGED placeholder.
# These are patched in the Jenkins workspace before the matrix library
# reads them — no commit or push is made.
YAML_FILES=(
    ".ci/jenkins/lib/prebuild-matrix.yaml"
    ".ci/jenkins/lib/build-matrix.yaml"
    ".ci/jenkins/lib/test-matrix.yaml"
    ".ci/jenkins/lib/test-cmx-matrix.yaml"
    ".ci/jenkins/lib/test-dl-matrix.yaml"
    ".ci/jenkins/lib/test-vr-matrix.yaml"
    ".ci/jenkins/lib/test-dl-ep-matrix.yaml"
    ".ci/jenkins/lib/test-vr-ep-matrix.yaml"
    ".ci/jenkins/lib/test-sanitizer-matrix.yaml"
    ".ci/jenkins/lib/build-wheel-matrix.yaml"
    ".ci/jenkins/lib/build-container-pr-matrix.yaml"
)

for yaml in "${YAML_FILES[@]}"; do
    grep -q ': "CI_MANAGED"' "$yaml" || { echo "ERROR: CI_MANAGED placeholder missing in $yaml" >&2; exit 1; }
done

for entry in "${IMAGE_TAGS[@]}"; do
    read -ra files <<< "$entry"
    var="${files[0]}"
    files=("${files[@]:1}")
    ls -d "${files[@]}" > /dev/null  # a renamed file must fail here, git log would skip it
    tag=$(git log -1 --format=%h -- "${files[@]}")
    [ -n "$tag" ] || { echo "ERROR: no commit found for $var" >&2; exit 1; }
    sed -i "s/ $var: \"CI_MANAGED\"/ $var: \"$tag\"/" "${YAML_FILES[@]}"
    echo "$var=$tag"
done

# The PR test images are shared by the jobs that test the same commit. With a UCX
# override (nightly) each job builds its own, because a branch like master moves.
tag=$(git rev-parse --short=12 HEAD)
if [ -n "${UCX_VER:-}" ]; then tag="${JOB_BASE_NAME}-${BUILD_NUMBER}"; fi
sed -i "s/ CI_TEST_IMAGE_TAG: \"CI_MANAGED\"/ CI_TEST_IMAGE_TAG: \"$tag\"/" "${YAML_FILES[@]}"
echo "CI_TEST_IMAGE_TAG=$tag"

if grep -n ': "CI_MANAGED"' "${YAML_FILES[@]}"; then
    echo "ERROR: no tag is set for the variables above" >&2
    exit 1
fi

# --- nixl-build-wheel -------------------------------------------
# The nightly builds its wheel_base images through runs_on_dockers so the deps
# compile once per arch instead of once per matrix cell. Those
# images are built before any step runs, so their tag cannot be set by a step -
# and it has to be unique per run, both because the nightly rebuilds them every
# time and so they cannot collide with the CI_WHEEL_BASE_TAG-keyed image that per-PR
# builds cache on.
NIGHTLY_YAML=".ci/jenkins/lib/build-wheel-publish-matrix.yaml"
if grep -q 'NIGHTLY_MANAGED_WHEEL_BASE_TAG' "$NIGHTLY_YAML" 2>/dev/null; then
    TAG_PREFIX="$([ "${PUBLISH_DIR:-}" = staging ] && echo staging || echo nightly)"
    WHEEL_BASE_TAG="$TAG_PREFIX-${BUILD_NUMBER:-0}"
    sed -i "s|NIGHTLY_MANAGED_WHEEL_BASE_TAG|${WHEEL_BASE_TAG}|" "$NIGHTLY_YAML"
    echo "Patched: $NIGHTLY_YAML (wheel_base tag ${WHEEL_BASE_TAG})"
fi
