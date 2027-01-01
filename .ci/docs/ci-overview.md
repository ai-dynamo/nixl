# NIXL CI Overview

This document catalogs every CI job in the NIXL repository — GitHub Actions
workflows (`.github/workflows/`) and Jenkins jobs triggered through
Blossom-CI (`.ci/jenkins/`) — and states whether each one runs
**automatically on every PR**, or is a **standalone/manual** job that only
runs on-demand (`workflow_dispatch`, a PR comment, or a cron schedule).

## Quick reference

| Job | System | Trigger | Automatic on every PR? |
|---|---|---|---|
| [NVIDIA NIXL Validation](#nvidia-nixl-validation-build_validationyml) (`mirror_repo`, `trigger-ci`) | GitHub Actions | `push` to `main` / `pull-request/<n>` | Yes |
| [AWS NIXL Validation](#aws-nixl-validation-aws_efa_validationyml) | GitHub Actions | `push` to `main` / `pull-request/<n>` | Yes |
| [Clang Format Check](#clang-format-check-clang-formatyml) | GitHub Actions | `pull_request` | Yes |
| [Copyright Checks](#copyright-checks-copyright-checksyml) | GitHub Actions | `pull_request` | Yes |
| [PR Size Check](#pr-size-check-pr-size-checkyml) | GitHub Actions | `pull_request` | Yes |
| [Python Checks](#python-checks-python-checksyml) | GitHub Actions | `pull_request` | Yes |
| [NIXL Store Checks](#nixl-store-checks-store-checksyml) | GitHub Actions | `pull_request` / `push` to `main`, path-filtered | Only for changes to `runtime/store/**`, `src/bindings/rust/**`, or the workflow itself |
| [Run Pre-Commit Hooks](#run-pre-commit-hooks-pre-commityml) | GitHub Actions | `push`, `pull_request` | Yes |
| [Claude Code Review](#claude-code-review-claude-reviewyml) | GitHub Actions | `pull_request` (opened/synchronize/reopened) | Yes |
| [External Contributor](#external-contributor-external_contributoryaml) | GitHub Actions | `pull_request_target` (opened, fork only) | Yes (fork PRs only) |
| [Blossom-CI](#blossom-ci-blossom-ciyml) | GitHub Actions | `pull_request_target` (opened/synchronize/reopened), `/build` PR comment, or `workflow_dispatch` | Yes — subject to `Authorization` |
| `nixl-ci-dispatcher` → `non-gpu`, `gpu`, `cmx`, `dl-gpu`, `dl-gpu-ep`, `gpu-vr`, `gpu-vr-ep`, `build-wheel`, `test-sanitizers`, `build-container-pr` | Jenkins (dispatcher-triggered) | Fan-out from Blossom-CI `Job-trigger` | Yes — whenever Blossom-CI's `Job-trigger` runs; these 10 and `nixl-ci-prebuild` are the *only* Jenkins jobs in the PR CI path |
| [`nixl-ci-prebuild`](#nixl-ci-prebuild-dispatcher-triggered) | Jenkins (dispatcher-triggered) | Started by `nixl-ci-dispatcher` before the 10 jobs above, or manual | Yes — whenever the dispatcher starts more than one of them |
| `nixl-ci-build-container` | Jenkins (standalone) | Triggered by `verification-launcher` (nightly ~22:00) or manual | No — never runs as part of PR CI |
| `nixl-build-wheel` | Jenkins (standalone) | Triggered by `verification-launcher` (nightly) or `build-wheel-release-poller`, or manual | No — never runs as part of PR CI |
| `nixl-verification-launcher` | Jenkins (standalone) | Cron: midnight (wheels) + 10 PM (containers) | No — never runs as part of PR CI |
| `nixl-build-wheel-release-poller` | Jenkins (standalone) | 4-hourly cron + manual | No — never runs as part of PR CI |
| `nixl-ci-build-llm-container` | Jenkins (standalone) | Manual only | No — never runs as part of PR CI |
| `nixl-ci-test-llm-container` | Jenkins (standalone) | Manual, or chained from `build-llm-container` via `RUN_TEST` | No — never runs as part of PR CI |
| `nixl-ci-cleanup-artifacts` | Jenkins (standalone) | Daily cron (6 AM) + manual | No — never runs as part of PR CI |
| `nixl-ci-queue-monitor` | Jenkins (standalone) | Hourly cron + manual | No — never runs as part of PR CI |
| `nixl-ci-nightly` | Jenkins (standalone) | Nightly cron (`H 0`) + manual | No — orchestrates the nightly UCX-`master` run of the 5 GPU jobs |

> **Note on Jenkins jobs:** `proj-jjb.yaml` defines 21 Jenkins jobs: the
> dispatcher, `prebuild`, the 10 jobs it fans out to (the PR CI flow), and 9 standalone jobs
> (`build-container`, `build-wheel`, `verification-launcher`,
> `build-wheel-release-poller`, `build-llm-container`, `test-llm-container`,
> `cleanup-artifacts`, `queue-monitor`, `nightly`). The standalone ones run only on their own
> cron, when someone triggers them manually from the Jenkins UI, or when
> chained from another standalone job, and are never invoked by the dispatcher
> or by a PR event.

## GitHub Actions workflows

All files below live in `.github/workflows/`.

### NVIDIA NIXL Validation (`build_validation.yml`)
- **Trigger:** `push` to `main` or to a `pull-request/<n>` ref (GitHub auto-creates this ref for open PRs).
- **What it does:** `mirror_repo` syncs the repo to an internal GitLab mirror; `trigger-ci` then POSTs to a GitLab pipeline (`PIPELINE_URL`) using the same ref, kicking off the internal GitLab CI pipeline.
- **Automatic on every PR:** Yes — this is the trigger that starts the internal GitLab-side pipeline for every push/PR update.

### AWS NIXL Validation (`aws_efa_validation.yml`)
- **Trigger:** same as above — `push` to `main` / `pull-request/<n>`.
- **What it does:** Runs the AWS EFA validation test suite (`run_aws_tests`) against AWS infrastructure.
- **Automatic on every PR:** Only when the PR's components include `all`, so a docs-only PR skips it (see [GitHub Actions path filtering](#github-actions-workflows-1)). Every push to `main` runs it.

### Clang Format Check (`clang-format.yml`)
- **Trigger:** `pull_request`.
- **What it does:** Runs `clang-format-19` over the C/C++ lines changed in the PR (excluding `examples/device/ep` and `runtime/ep`) and fails on formatting violations.
- **Automatic on every PR:** Only when the PR touches `all`, `ci` or `nixl_store`, so a docs-only PR skips it (see [GitHub Actions path filtering](#github-actions-workflows-1)).

### Copyright Checks (`copyright-checks.yml`)
- **Trigger:** `pull_request`.
- **What it does:** Runs `.github/workflows/copyright-check.sh` inside the `dynamo/helm-tester` container to verify SPDX/copyright headers of the files changed in the PR; their copyright end year must be the current year.
- **Automatic on every PR:** Yes.

### PR Size Check (`pr-size-check.yml`)
- **Trigger:** `pull_request`.
- **What it does:** Fails the PR if it changes more than 500 lines (excluding `subprojects/*`).
- **Automatic on every PR:** Yes.

### Python Checks (`python-checks.yml`)
- **Trigger:** `pull_request`.
- **What it does:** Runs `.ci/scripts/check_prints.sh` against `./src`, `./test`, `./benchmark`, `./examples/python` to flag stray `print()` calls.
- **Automatic on every PR:** Only when the PR touches `all`, `ci` or `nixl_store`, so a docs-only PR skips it (see [GitHub Actions path filtering](#github-actions-workflows-1)).

### NIXL Store Checks (`store-checks.yml`)
- **Trigger:** `pull_request` and `push` to `main`, only when `runtime/store/**`, `src/bindings/rust/**` (the Store builds `nixl-sys` from it) or the workflow file itself change.
- **Rust workspace:** Checks formatting and runs locked Clippy, build and tests on GitHub-hosted Ubuntu 24.04. It builds the documentation with warnings as errors, checks dependency licenses and crate bans against `runtime/store/deny.toml`, and checks for unused dependencies. The toolchain comes from `runtime/store/rust-toolchain.toml`. With no native NIXL installation, `nixl-sys` builds its stub API and tests that require real NIXL skip themselves.
- **Python bindings:** Builds a fresh CPython 3.12 wheel, installs it in a clean environment, runs `python/tests` against the test peer, and checks types with strict mypy. The job also runs Clippy and Rust tests with the binding's `python` feature enabled.
- **Native coverage:** On `/build`, the non-GPU job builds Store against the checkout's NIXL and UCX install and tests an installed Python wheel on one node. A Manager and NSClient round-trip a payload, verify its bytes, clear the key and confirm that a subsequent read returns `MISSING_KEY`. Two-host native CI is planned separately.
- To run the same smoke locally on Linux, use `runtime/store/scripts/test-native-smoke.sh <install-prefix>` with Rust 1.95, libclang and uv. The prefix must contain NIXL with the UCX plugin. Set `UCX_INSTALL_DIR` if UCX uses a separate prefix. uv selects CPython 3.12 for the wheel and test.

### Run Pre-Commit Hooks (`pre-commit.yml`)
- **Trigger:** `push`, `pull_request`.
- **What it does:** Runs the repo's configured `pre-commit` hooks against files modified in the PR/push. The hook list includes `yamllint` on `.ci/path-filters.yaml` and `check-path-filters`, which fails when a modified file is registered in no component (see [Path filtering](#path-filtering)).
- **Automatic on every PR:** Yes.

### Claude Code Review (`claude-review.yml`)
- **Trigger:** `pull_request` (`opened`, `synchronize`, `reopened`).
- **What it does:** Generates the PR diff and runs an automated Claude-based code review, posting results as PR feedback.
- **Automatic on every PR:** Yes.

### External Contributor (`external_contributor.yaml`)
- **Trigger:** `pull_request_target`, `opened`.
- **What it does:** Posts a reminder comment and adds the `external-contribution` label when the PR author is not a member of the `ai-dynamo` organization.
- **Automatic on every PR:** Only fires for PRs from non-members — a no-op job condition otherwise.

### Blossom-CI (`blossom-ci.yml`)
- **Trigger:** `pull_request_target` (opened/synchronize/reopened), `issue_comment` (only proceeds `if` the comment body is exactly `/build`), or manual `workflow_dispatch`.
- **What it does:** `Authorization` validates the commenter is authorized; `Vulnerability-scan` checks out the PR code and runs the Blossom vulnerability scan action; `Job-trigger` calls `blossom-ci` with `OPERATION: START-CI-JOB`, which kicks off the Jenkins `nixl-ci-dispatcher` job (see below); `Upload-Log` (on `workflow_dispatch` only) links the Jenkins build log back to the PR.
- **Automatic on every PR:** **Yes**, on every PR open/push/reopen, subject to the `Authorization` check; commenting `/build` re-runs the full Jenkins pipeline on demand.

#### Blossom-CI flow

```mermaid
sequenceDiagram
    participant User
    participant GH as GitHub PR
    participant Blossom as Blossom-CI (GH Action)
    participant Auth as Authorization
    participant Scan as Vulnerability-scan (Black Duck)
    participant Trigger as Job-trigger
    participant Jenkins as nixl-ci-dispatcher
    participant Children as Child jobs<br/>(non-gpu, gpu, cmx, dl-gpu,<br/>dl-gpu-ep, gpu-vr, gpu-vr-ep, build-wheel,<br/>test-sanitizers, build-container-pr)

    User->>GH: comment "/build"
    GH->>Blossom: issue_comment event
    Blossom->>Auth: run Authorization job
    Auth->>Auth: is commenter NVIDIA + Blossom-SRE authorized?
    alt not authorized
        Auth-->>GH: fail / stop (no CI run)
    else authorized
        Auth->>Scan: proceed to Vulnerability-scan
        Scan->>Scan: checkout PR code, run Black Duck scan
        Scan->>Trigger: proceed to Job-trigger
        Trigger->>Jenkins: START-CI-JOB (trigger dispatcher)
        Jenkins->>Jenkins: run nixl-ci-prebuild (shared images)
        Jenkins->>Children: fan out to the jobs selected by the path filter, wait for all
        Jenkins-->>GH: green "skipped" status for each job not selected
        Children-->>GH: each job posts its own check status
        Jenkins-->>GH: dispatcher posts overall commit status
    end
```

Step by step, matching the jobs in `blossom-ci.yml`:

1. A user opens, pushes to or reopens the PR, or comments `/build` on it.
2. The `Blossom-CI` GitHub Action wakes up on the `pull_request_target` or `issue_comment` event.
3. **Authorization** checks the commenter is allowed to trigger CI: non-NVIDIA
   users cannot trigger it at all, and NVIDIA employees need prior
   authorization from the Blossom SRE team. Unauthorized comments stop here.
4. **Vulnerability-scan** checks out the PR's code and runs a Black
   Duck-based vulnerability scan via the `NVIDIA/blossom-action`.
5. **Job-trigger** calls `blossom-ci` with `OPERATION: START-CI-JOB`, which
   triggers the Jenkins `nixl-ci-dispatcher` job.
6. `nixl-ci-dispatcher` runs [`nixl-ci-prebuild`](#nixl-ci-prebuild-dispatcher-triggered),
   then fans out in parallel to the child jobs selected by the
   path filter from its ten (`non-gpu`, `gpu`, `cmx`, `dl-gpu`, `dl-gpu-ep`,
   `gpu-vr`, `gpu-vr-ep`, `build-wheel`, `test-sanitizers`, `build-container-pr` — see
   [Jenkins jobs](#jenkins-jobs) below). Every job runs unless
   `.ci/path-filters.yaml` narrows the set for the PR's changed paths; jobs
   not selected get a green "skipped" status (see [Path filtering](#path-filtering)).
7. Each child job reports its own status back as an individual GitHub PR
   check, so the PR shows per-job pass/fail rather than one aggregate check.

## Jenkins jobs

All 21 Jenkins jobs are defined in `.ci/jenkins/pipeline/proj-jjb.yaml`
(Jenkins Job Builder config). The dispatcher runs its own pipeline,
`.ci/jenkins/pipeline/Jenkinsfile.dispatcher`, checked out from the PR merge
ref (`refs/pull/<n>/merge`) on webhook runs, or from any branch/commit passed
in `sha1` on manual runs; all other jobs run through the shared pipeline
entry point `.ci/jenkins/pipeline/Jenkinsfile`. None of them run directly off GitHub
events — they only start via the Jenkins webhook fired by Blossom-CI, or via
their own nightly/manual trigger. They split into two groups:

- **Dispatcher-triggered (part of the PR CI path):** `nixl-ci-dispatcher`,
  `nixl-ci-prebuild` and the 10 jobs the dispatcher fans out to. This is the *only* way any Jenkins job runs
  against a PR, triggered by a PR push or a `/build` comment.
- **Standalone (never run against a PR):** `nixl-ci-build-container`,
  `nixl-build-wheel`, `nixl-verification-launcher`,
  `nixl-build-wheel-release-poller`,
  `nixl-ci-build-llm-container`, `nixl-ci-test-llm-container`,
  `nixl-ci-cleanup-artifacts`, `nixl-ci-queue-monitor`, `nixl-ci-nightly` — each has its own cron, manual
  trigger, and/or upstream standalone job, and is invoked independently of PRs
  and of the dispatcher.

Every job checks out the repository authenticated as `svc-nixl-github-token`
(`jjb_git_credentials`, applied to each `git:` SCM block and inherited by
submodules through `parent-credentials`). github.com intermittently answers
anonymous clones with an HTTP 401, which git reports as `could not read Username`.

### `nixl-ci-dispatcher` (dispatcher-triggered)

- **Trigger:** GitHub webhook payload forwarded by Blossom-CI's `Job-trigger` step (`OPERATION: START-CI-JOB`). Not a raw GitHub Actions event.
- **What it does:** Runs `nixl-ci-prebuild` first, in its own `Prebuild` stage (only when the path filter selects more than one job), then fans out in parallel to ten downstream Jenkins jobs, waiting on all of them. On PR runs only the jobs selected by the [path filter](#path-filtering) for the PR's changed paths are started; the rest get a green "skipped" status under their own context. Manual runs (no PR number) always run all ten:
  - `nixl-ci-non-gpu` — `.ci/jenkins/lib/build-matrix.yaml`
  - `nixl-ci-gpu` — `.ci/jenkins/lib/test-matrix.yaml`
  - `nixl-ci-cmx` — `.ci/jenkins/lib/test-cmx-matrix.yaml` (DOCA_MEMOS smoke test against mocks, in the job container)
  - `nixl-ci-dl-gpu` — `.ci/jenkins/lib/test-dl-matrix.yaml` (dlcluster.nvidia.com; requests 2 GPUs (`--gres=gpu:2`) rather than a whole node)
  - `nixl-ci-dl-gpu-ep` — `.ci/jenkins/lib/test-dl-ep-matrix.yaml` (NIXL EP tests on dlcluster.nvidia.com)
  - `nixl-ci-gpu-vr` — `.ci/jenkins/lib/test-vr-matrix.yaml` (same tests as `nixl-ci-dl-gpu`, on the Vera Rubin `vrnvl72` partition / `rubin` account; requests 2 GPUs (`--gres=gpu:2`) rather than a whole node, so it can run on a partly used node of the busy partition; only nodes with the `IMEX` Slurm feature are used (`SLURM_CONSTRAINT`), as a proxy for a working NVLink fabric, which the UCX GPU device API tests need)
  - `nixl-ci-gpu-vr-ep` — `.ci/jenkins/lib/test-vr-ep-matrix.yaml` (the Vera Rubin twin of `nixl-ci-dl-gpu-ep`: NIXL EP native and vLLM tests on the `vrnvl72` partition / `rubin` account, with Triton pointed at the image's CUDA ptxas (`TRITON_PTXAS_BLACKWELL_PATH`) since its bundled one cannot target Rubin (sm_107); requests 4 GPUs (`--gres=gpu:4`) for the four EP ranks and, like `nixl-ci-gpu-vr`, only uses nodes with the `IMEX` Slurm feature (`SLURM_CONSTRAINT`). Shares the EP base/build_helper images with `nixl-ci-dl-gpu-ep`)
  - `nixl-ci-build-wheel` — `.ci/jenkins/lib/build-wheel-matrix.yaml`
  - `nixl-ci-test-sanitizers` — `.ci/jenkins/lib/test-sanitizer-matrix.yaml` (ASan/UBSan + TSan)
  - `nixl-ci-build-container-pr` — `.ci/jenkins/lib/build-container-pr-matrix.yaml`
- **UCX version:** The five GPU test jobs (`nixl-ci-gpu`, `nixl-ci-dl-gpu`, `nixl-ci-dl-gpu-ep`, `nixl-ci-gpu-vr`, `nixl-ci-gpu-vr-ep`) build and test against a single UCX version per run - the `UCX_VER` parameter, which defaults to empty and falls back to the `Dockerfile` `ARG UCX_VERSION` default (`v1.24.x`). UCX `master` is validated nightly, not per PR: the standalone `nixl-ci-nightly` job (see below) fans out to all five with `UCX_VER=master` and emails one consolidated report, so UCX regressions surface outside the PR path instead of blocking PRs.
- **Automatic on every PR:** Yes — runs whenever Blossom-CI triggers it (PR push or `/build` comment). The dispatcher also aborts any stale in-flight dispatcher run for the same PR, whichever of the two started it (and the leaf builds it started), before starting.

### `nixl-ci-prebuild` (dispatcher-triggered)

- **Trigger:** The dispatcher, before it starts the other jobs. Can also be run manually.
- **What it does:** A cache step. `.ci/jenkins/lib/prebuild-matrix.yaml` lists the base and helper images of the ten PR jobs under `runs_on_dockers`, and ci-demo builds and pushes those the registry does not have, so an image several jobs use is built once per run. `pipeline_start` prints the image tags.
- **Test images:** its steps then compile NIXL into the images that the GPU jobs run, with `.ci/scripts/build-test-image.sh`: one for `nixl-ci-gpu`, one for `nixl-ci-dl-gpu` and `nixl-ci-gpu-vr`, and one for the two EP jobs. Each job calls the same script, which does nothing when the image of the commit exists and builds it otherwise.
- **The jobs do not depend on it:** they keep their own image entries, and ci-demo builds any image that is missing. A manual run of a job works without it, and the dispatcher starts the jobs even if it failed. A failure turns the dispatcher's `Prebuild` stage red and fails the `nixl-ci-prebuild` status on the PR.
- **Keep the entries in sync:** an image is identified by its name and tag only. When you change an image entry in a job's matrix YAML (for example a `build_args` version), make the same change in `prebuild-matrix.yaml`, otherwise the job runs on the image built from the old entry.

### `nixl-ci-cmx` (dispatcher-triggered)

- **Trigger:** Fan-out from `nixl-ci-dispatcher` (same as the other PR CI jobs).
- **Config:** `.ci/jenkins/lib/test-cmx-matrix.yaml`, test script `.gitlab/test_cmx.sh`.
- **What it does:** Smoke test for the DOCA_MEMOS (CMX) backend. Like `nixl-ci-non-gpu`, it runs in the job container, on the same `nixl-ci-non-gpu-base` image, with no GPU or Slurm allocation. The `Build` step runs `build.sh` with `DOCA_KV_ENV=true`, which adds the DOCA 3.6.0 apt repo (through the `sw-ete-infra-mlnx-repo-remote` Artifactory mirror of `linux.mellanox.com`), installs `libdoca-sdk-kv-dev` and moves the base image's DOCA 3.5 SDK packages to 3.6, and fails if the DOCA libraries NIXL builds against resolve to different versions. `test_cmx.sh` then builds the DOCA_MEMOS unit-test mocks (`test/unit/plugins/doca_memos`) into a shared library, swaps it in for every `libdoca_*` the plugin links, and runs `nixlbench --backend=DOCA_MEMOS` READ and WRITE against the mock's in-memory store.
- **UCX version:** Builds against the `Dockerfile` `ARG UCX_VERSION` default only; it has no `UCX_VER` parameter and is not part of `nixl-ci-nightly`.
- **Automatic on every PR:** Yes — whenever the dispatcher runs (like the other dispatcher jobs).

### `nixl-ci-build-container-pr` (dispatcher-triggered)

- **Trigger:** Fan-out from `nixl-ci-dispatcher` (same as the other PR CI jobs).
- **What it does:** Build-only verification (no push) of the `nixl` (EP + debug) and `nixlbench` container images — one matrix cell per target/arch (x86_64 and aarch64), all in parallel. It runs the same `contrib/build-container.sh` / `benchmark/nixlbench/contrib/build.sh` the standalone `nixl-ci-build-container` job runs, so container/packaging breakage (e.g. a missing `--torch-versions`, or an EP nvlink register-count failure) is caught on the PR instead of only by the nightly job. Like the other leaf jobs it runs whenever the dispatcher fans out. It passes no base-image flags, so each target builds on the base image pinned in its own Dockerfile (`nvcr.io/nvidia/cuda-dl-base`) — the gate therefore exercises the base the shipped images actually use. It previously pinned a DLFW PyTorch base, which skipped the torch and DOCA SDK installs that `cuda-dl-base` requires, so the build path under test diverged from the released one.
- **Cached dependency stage:** `contrib/Dockerfile` is split like `Dockerfile.manylinux`: the `nixl_base` stage holds everything before the NIXL source is copied in (apt, DOCA, gRPC, aws-sdk-cpp, Azure SDK, 3FS, UCX, libfabric, torch), and the last stage compiles NIXL `FROM $nixl_base`. ci-demo builds `--target nixl_base` per arch and pushes it as `nixl-container-pr-base:${CI_NIXL_BASE_TAG}` (same build args the `nixl` cell passes for those stages); the `nixl` cells pass it via `DOCKER_BUILD_EXTRA_ARGS="... --build-arg nixl_base=<image>"`, so they only compile NIXL and no longer clone or build the dependencies on every PR. A PR that changes `contrib/Dockerfile` gets a new tag and a fresh `nixl_base`. `benchmark/nixlbench/contrib/Dockerfile` is split the same way: its `nixlbench_base` stage (apt, DOCA, gRPC, aws-sdk-cpp, Azure SDK, libfabric, torch) now comes before UCX, which is still built per run, so the `nixlbench` cells pass `--build-arg nixlbench_base=<image>` (`nixlbench-container-pr-base`; ci-demo builds it with `--build-context nixl=.` for `doca.env`). Builds without these build-args (the nightly `nixl-ci-build-container`, users) still build every stage from scratch.
- **Automatic on every PR:** Yes — whenever the dispatcher runs (like the other dispatcher jobs).

### `nixl-ci-build-wheel` (dispatcher-triggered)
- **Config:** `.ci/jenkins/lib/build-wheel-matrix.yaml`
- **What it does:** Builds NIXL Python wheels for each Python version × architecture combination. Uses a two-stage `contrib/Dockerfile.manylinux` build: the `wheel_base` stage (all slow deps: UCX, gRPC, Rust, WebRTC on `x86_64`, etc.) is pre-built and cached in Artifactory under `CI_WHEEL_BASE_TAG`; PR builds pull this pre-built image and run only the `wheel` stage (~16 steps). PR builds also pass `--torch-versions` (set via the `TORCH_VERSIONS` env in the matrix file) to limit the torch extension builds to the latest version, and pass `--enable-gpudirect-tcpxo-hw` to build GPUDirect-TCPXO hardware support on `x86_64` (`aarch64` warns and skips TCPXO). The WebRTC it links comes from `wheel_base`: the `runs_on_dockers` entry builds that image with `--build-arg WEBRTC_IMAGE=webrtc_${arch}`, which compiles WebRTC in an Ubuntu 22.04 stage on `x86_64` and is empty on `aarch64`. aarch64 wheels build in the `manylinux` (podman-in-container) runner.
- **vLLM/SGLang NIXL sanity (x86_64):** the same job also gates a 1-prefill/1-decode NIXL KV-transfer sanity for vLLM and SGLang. The x86_64 branch (`build_helper`) builds the x86_64 wheels once (reusing the cached `wheel_base`), then splits per framework into parallel steps: layer the wheels onto the pinned framework base image (`.ci/dockerfiles/Dockerfile.{vllm,sglang}-base`, built as `category: tool` by ci-demo, via `.ci/scripts/build-sanity-image.sh`), then allocate, sync and run the sanity on the `kaze` SLURM partition via `scctl`, like `nixl-ci-gpu` on `mizu` (`.gitlab/test_vllm_sglang_sanity.sh`), each framework in its own 2-GPU allocation (`--gres=gpu:2`) rather than a whole node. SGLang additionally asserts a gsm8k accuracy floor on `Qwen/Qwen3-8B`. The SLURM steps run on `slurm_helper`. ci-demo runs consecutive `parallel: true` steps as one group that ends only at the next non-parallel step, so disabled (`enable: false`) `Barrier` steps separate the allocation, sync and run groups; a skipped step ends the group without drawing a stage. A failure in either framework fails its group, so the other framework's later steps do not run. The sanity model is prefetched through the internal HuggingFace mirror in `SANITY_HF_ENDPOINT` rather than `huggingface.co` (which rate-limits the shared CI egress IP); each sanity step passes it into the SLURM container as `HF_ENDPOINT`. Each sanity step also sets `CI_CONCURRENT_ID` to `2*BUILD_NUMBER` (vLLM) or `2*BUILD_NUMBER+1` (SGLang), so the two jobs of a build never draw the same `common.sh` port block on a shared node, and reruns the test up to 3 times when it fails with `address already in use` (a probed port is not held until the server binds it, which SGLang does only after loading weights). The base images replace every apt source of the upstream image (CUDA, devtools, PPAs) with the internal Ubuntu mirror alone, and bound each apt command with `timeout`, so their `apt-get update` never reaches a public host and a stalled mirror fails the build in minutes.
- **UCX spcx plugin compile check:** `pipeline_start` triggers `nixl-ci-compile-ucx-plugin` and fails the job if it fails, before any wheel is built. That job lives in the closed-source plugin repo (its definition, matrix and build scripts) but runs on this Jenkins instance so it can write to the shared PVC. It builds both arches against the same `wheel_base` image this job uses and stages the module under `SPCX_STAGING_ROOT/<build>/<arch>/`; the Build Wheel step passes that to `build-container.sh --ucx-spcx-plugin-install`, and `wheel_add_ucx_plugins.py` bundles it like any other UCX module. The plugin is never cloned or built here - this repo is public and everything in a PR's checkout is PR-editable, so the plugin's read credential and source stay on the trusted side; only the built module and a pass/fail crosses back. Both wheel jobs explicitly pass `UCX_SPCX_PLUGIN_REF` (`v0.4.x`) as the downstream job's `sha1` parameter, paired with UCX `v1.24.x` in `wheel_base`; update both refs together.
- **Image tags:** `wheel_base`, `build_helper`, `slurm_helper` and the sanity `*-nixl-base` images each have their own tag. Changing `contrib/Dockerfile.manylinux` or another input of `wheel_base` derives a new `CI_WHEEL_BASE_TAG` and rebuilds only that image (see [Image tag management](#image-tag-management)).

### `nixl-ci-build-container` (standalone)
- **Trigger:** Triggered by [`nixl-verification-launcher`](#nixl-verification-launcher-standalone) (builds `nixlbench` and `nixl` targets, on both the default CUDA base image and the PyTorch release image `nvcr.io/nvidia/pytorch:26.11-py3`, ~22:00), or manual run with parameters (`BUILD_TARGET`, `NIXL_VERSION`, `UCX_VERSION`, base image overrides, etc.).
- **What it does:** Builds and pushes x86_64/aarch64 NIXL/NIXLBench container images to Artifactory, then sets build metadata properties on each image via the Artifactory REST API. The Push step runs with `set -eo pipefail` so auth or API failures abort the build immediately. `BUILD_UCX_SPCX_PLUGIN` (default on, `nixl` target only) builds the internal UCX spcx plugin against the image's UCX and installs it into the UCX plugin dir; it needs the `svc-nixl-gitlab-token` + `ucx-plugin-gitlab-url` credentials, bound on the Build NIXL step. `BUILD_NIXL_EP` enables EP v1 by default. `BUILD_INFINIA` (default off, `nixl` target only) stages the DDN libs from the `static/infinia-libs` image in Artifactory and builds `libplugin_INFINIA.so` into the image; it is off by default because `build-container.sh` only consumes `--build-infinia` on the manylinux (wheel) path. The `nixlbench` target unconditionally passes `--enable-gpudirect-tcpxo-hw` to build GPUDirect-TCPXO hardware support (RxDM/DXS + WebRTC + CUDA) on `x86_64` (`aarch64` warns and skips TCPXO); the `nixl` target stays software-only on `x86_64`.
- **Image tag:** `pipeline_start` resolves the NIXL and UCX commits once (`NIXL_SHA`, `UCX_SHA`) and exports `IMAGE_TAG_BASE`; both arches build from those exact commits and tag from that base, and `pipeline_stop` reuses it to name the images. Previously each arch re-resolved UCX independently, so a branch moving mid-build could ship two arches from different UCX commits under one tag.
- **Completion mail:** When `MAIL_TO` is set, `pipeline_stop` mails the build result, listing the pushed image URLs (and the `-latest` tags when `UPDATE_LATEST`) so the verification team can pull them directly. The list is included only on `SUCCESS` — a failed run may not have pushed, and a link to a missing image is worse than no link.
- **Automatic on every PR:** No — launcher-triggered + manual only.

### `nixl-build-wheel` (standalone)
- **Trigger:** Triggered by [`nixl-verification-launcher`](#nixl-verification-launcher-standalone) (nightly) or by [`nixl-build-wheel-release-poller`](#nixl-build-wheel-release-poller-standalone) for release publishing, or manual run. The pipeline and matrix config run from `ci_refspec` (default `main`; pass `refs/pull/<n>/head` to test CI changes end to end before merge); the NIXL source is cloned inside the build from the `NIXL_VERSION` parameter (branch/tag/PR ref/sha). Nightly runs therefore use main's CI config with any source ref, and a manual run uses whatever `ci_refspec` it passes (default `main`). Poller-spawned release runs pass `ci_refspec` = the release commit, so for them the matrix, `cidemo-init.sh`, the `wheel_base` Dockerfile and `contrib/` are all one commit and the wheel contains only what the release branch declares (CI fixes reach a live release branch by whole-commit cherry-pick).
- **What it does:** Reuses the per-PR wheel build path (`contrib/build-container.sh` + `Dockerfile.manylinux`) and publishes wheels to `sw-nbu-swx-nixl-pypi-local`. With `PUBLISH_DIR` empty (the default, and what the verification launcher uses) wheels land under `verification/g<nixl-sha8>.ucx<ucx-sha8>/` — the long-standing schema the `build-llm-container` verification pipeline consumes; manual runs can pass `staging`, which uses the same `g<nixl-sha8>.ucx<ucx-sha8>/` schema under `staging/` for short-lived test/DR publishes (cleaned up after 2 days — see [`nixl-ci-cleanup-artifacts`](#nixl-ci-cleanup-artifacts-standalone)); the poller and manual release runs pass `release/<ver>`, which publishes to `release/<ver>/<build-number>/`. The base image comes from the Dockerfile defaults, which Build Wheel records in `cell.env` for the manifest. A build-number folder holds one complete wheel set and belongs to exactly one build. The Infinia DDN plugin is always bundled (`--build-infinia`, unconditional — not a job parameter) and the source ref's `contrib/build-container.sh` must carry the flag and pin its version; GPUDirect-TCPXO hardware support is enabled on `x86_64` via `--enable-gpudirect-tcpxo-hw` (WebRTC comes from `wheel_base`; `--apt-mirror` is still passed for source refs that build WebRTC in each cell), guarded in `.ci/scripts/wheel-nightly/build-wheel.sh` so older release branches that predate the flag skip it (`aarch64` warns and skips TCPXO); the UCX spcx plugin is compiled by `nixl-ci-compile-ucx-plugin` against the same `wheel_base` images and passed in with `--ucx-spcx-plugin-install`. `wheel_base` is built and pushed per arch by ci-demo before any step runs, so each of the ten matrix cells pulls it instead of recompiling the dependency stack.
- **Wheel properties:** Publish attaches `NIXL_SHA`, `NIXL_VERSION`, `JOB_NAME`, `BUILD_NUMBER`, `UCX_SHA` and `CUDA_VERSION` to every uploaded wheel unconditionally — `NIXL_SHA` in particular, since the release path no longer carries the sha and the poller looks commits up by it. `UCX_SHA` (also the `verification/` folder's `ucx<ucx-sha8>` key) is read from the wheel image itself (`git -C /usr/local/src/ucx rev-parse HEAD`), so it names the UCX actually compiled, and `CUDA_VERSION` likewise comes from the image's `nvcc --version` (measured by Extract Build Info); `build_options.env` carries its own `UCX_SHA`, but that is only `UCX_REF` as `git ls-remote` resolved it when the cell started, which a cached `wheel_base` layer or a Dockerfile that pins UCX itself can contradict. The resolved build options (base image, UCX ref, plugin flags, etc.) are written to `build_options.env` via `--build-options-file`; Publish reads it and adds `UCX_REF` and (when built) `UCX_SPCX_PLUGIN_REF`/`INFINIA_LIBS_IMAGE` (that group is skipped if the built ref's `build-container.sh` predates `--build-options-file`). `UCX_SPCX_PLUGIN_COMMIT` comes from `spcx-provenance.env`, which `nixl-ci-compile-ucx-plugin` writes next to the staged module dirs (ref requested + commit built); Build Wheel also passes that ref to `build-container.sh` and the commit as the `UCX_SPCX_PLUGIN_VERSION` build-arg, so the wheel README's SPCX line is populated again.
- **Scripts:** the cell steps are `.ci/scripts/wheel-nightly/build-wheel.sh` (image build), `extract-build-info.sh` (wheels out of the image into `dist/`, build-info sidecar) and `publish-wheel.sh` (upload, properties, manifest fragment); the matrix file only wires them and passes everything as environment variables (matrix axes, the `env:` block, credentials).
- **Build manifest:** on SUCCESS `pipeline_stop` runs `.ci/scripts/wheel-nightly/publish-manifest.sh`, which copies the fragments below off the PVC and runs `.ci/scripts/merge_build_manifest.py` in a plain Python image (`CI_PYTHON_IMAGE`, pulled from docker.io; the runner image has no Python) to merge them into `build-manifest.json` (NIXL/UCX/SPCX/Infinia provenance, base image, CUDA version and torch list, Jenkins job/build/`ci_refspec`, and per wheel: sha256 and size from Artifactory, torch versions built and skipped, resolved toolchain, UCX revision), uploads it next to the wheels **before** the `NIXL_SHA` folder mark and archives it on the build. It cross-checks the 10 fragments against each other and against the Artifactory listing (cell count, one binary wheel per cell plus one meta wheel, build-wide values agreeing, declared vs measured UCX); any problem marks the build **UNSTABLE** with the reason in the console and the failure mail, archives the offending JSON, uploads nothing, and leaves wheels and folder mark untouched. Non-SUCCESS builds skip it. The PVC staging dir is removed on every run, with siblings older than 12 h pruned, and the verification cleanup rule in `.ci/cleanup-spec.json` expires the manifest together with the wheels.
- **Manifest fragments:** every green cell deposits `cell.env` (cell axes, torch list requested, `wheel_base` image, CUDA version read from the image, SPCX ref/commit, published folder and wheel names), `wheel_build_ids.env`, `build_options.env` and the wheel's `build-info.json` sidecar. The sidecar is written by the Extract Build Info step (`extract-build-info.sh`) after the build, running `.ci/scripts/extract_build_info.py` inside the wheel image: `ucx_info -v`, the NIXL commit, the auditwheel environment and the torch versions found in the wheel are measured there; the per-venv toolchain (meson, meson-python, pybind11, patchelf, setuptools, torch resolved) comes from the `uv pip list` dumps `contrib/build-wheel.sh` leaves in `build-info/`, the only thing that has to happen during the build. Refs that predate the dump get a manifest with `toolchain` nulls and nothing else missing under `/mnt/pvc/<job>-manifest/<build>/<cell>/`. `publish-manifest.sh` merges them into the build manifest and removes the directory.
- **Wheel inspection:** `.ci/scripts/wheel_inspect` compares a published wheel set against a reference release (plugin bundling, SPCX and UCX commits, file-level diff, plugin sets, sizes) and reads `build-manifest.json` for the provenance part; see [Wheel inspection tool](wheel-inspect.md). On a release run, once the folder is marked, `pipeline_stop` runs it through `.ci/scripts/wheel-nightly/inspect-wheels.sh` in `CI_PYTHON_IMAGE` against `INSPECT_REFERENCE` (matrix `env:`, default `auto`: the highest PyPI release below the built version), which uploads `wheel-inspection.{json,md,html}` next to the wheels; the report is archived on the build (kept even when the step fails after writing it) and the HTML is mailed to `MAIL_TO`. A FAIL check, a failed upload or no report at all marks the build **UNSTABLE** with the reason in the failure mail, and leaves wheels and folder mark untouched. Verification and staging runs are not inspected; to compare against another version, run the tool by hand. Reports published by hand into a `verification/` folder (`wheel-inspection.*`) expire with the wheels through the same cleanup rule.
- **Release folder lifecycle:** On a release run `pipeline_stop` owns the folder. Green build: it stamps `NIXL_SHA` as a *folder-level* property and points `currentBuild.description` at the folder in the Artifactory UI. Anything else: it DELETEs the folder outright (404 tolerated, and cleanup never changes the build result) and the failure mail says so. A partial wheel set is not salvageable — it has to be rebuilt — so publishing it would only confuse consumers and make the poller skip the commit. This is safe only because the folder is keyed by build number and therefore owned by one build; `verification/` folders are shared between builds of the same sha pair and are never deleted.
- **Automatic on every PR:** No — standalone launcher/poller-triggered + manual only.

### `nixl-verification-launcher` (standalone)
- **Trigger:** Two cron entries (`parameterized-timer`) or manual run: `H 0 * * * %LAUNCH_TARGET=wheels` and `H 22 * * * %LAUNCH_TARGET=containers`. The pipeline and matrix config (`.ci/jenkins/lib/verification-launcher-matrix.yaml`) run from `ci_refspec` (default `main`).
- **What it does:** Single scheduler for the unattended verification builds — both build jobs it fires carry no cron of their own. `LAUNCH_TARGET=wheels` fires [`nixl-build-wheel`](#nixl-build-wheel-standalone) once with `NIXL_VERSION=main`. `ci_refspec` is forwarded so a pre-merge test run drives the whole chain from one PR ref; `PUBLISH_DIR` is not passed, so a test run publishes to `verification/` like a scheduled one — pass `PUBLISH_DIR=staging` on a direct `nixl-build-wheel` run instead when that matters. `LAUNCH_TARGET=containers` fires [`nixl-ci-build-container`](#nixl-ci-build-container-standalone) four times — `BUILD_TARGET=nixlbench` and `BUILD_TARGET=nixl`, each on the job's default base image and on the PyTorch release image (`nvcr.io/nvidia/pytorch:26.11-py3`), all with `UPDATE_LATEST=true` (a test run moves the shared `latest` tags too); `ci_refspec` is not forwarded (`build-container` has no such param — it checks out `NIXL_VERSION`). The launcher waits for all the builds it triggers (`wait:true, propagate:false`, in parallel, bounded by a 270-min timeout) and ends `FAILURE` when any of them is not green, sending one consolidated mail with a result table to `MAIL_TO` only on failure; a timeout or manual abort ends `ABORTED` and is reported the same way, with the unfinished builds marked `NO RESULT`. A wheels run is a single build, so the launcher forwards `MAIL_TO` to it and leaves the failure mail (with its reason) to `nixl-build-wheel`, reporting itself only when that build never started (trigger error, still queued at timeout or abort, launcher failure); container builds still send their own result mail. The job is `concurrent: true` so the midnight wheels run is not queued behind a containers run that is still waiting on its builds.
- **Automatic on every PR:** No — cron + manual only.

### `nixl-build-wheel-release-poller` (standalone)

- **Trigger:** 4-hourly cron (`H H/4 * * *`) or manual run. The pipeline and matrix config (`.ci/jenkins/lib/build-wheel-release-poller-matrix.yaml`) run from `ci_refspec` (default `main`). The builds it triggers get `ci_refspec` = the release commit they build, not the poller's own, so a release run is pinned end to end; a pre-merge test run of the poller exercises the poller only, and wheel-job changes are tested by running `nixl-build-wheel` manually.
- **What it does:** Builds release wheels for every `release/*` branch with version >= 1.6.1 (release/1.6.0 wheel builds fail, so it is skipped) whose `contrib/build-container.sh` accepts `--build-options-file` and `--ucx-spcx-plugin-install` (`nixl-build-wheel` always passes both, and `build-container.sh` silently drops everything after an option it does not know) - new release branches are picked up automatically, with no CI config anywhere. `.ci/scripts/scan-missing-release-wheels.sh` takes the newest 10 first-parent commits past the merge-base with `main` per release and triggers [`nixl-build-wheel`](#nixl-build-wheel-standalone) once per missing commit, passing the commit sha and `PUBLISH_DIR=release/<ver>`. The job has no matrix axes. UCX and the bundled plugins are not passed either: each release builds against the `UCX_REF` and plugin versions pinned in its own `contrib/build-container.sh`.
- **Published check:** One AQL query per release branch and Artifactory instance, not one HTTP GET per commit: it collects the `NIXL_SHA` folder property of every completed build folder under `release/<ver>/` and tests the candidate commits against that set locally. Both il.artifactory.nvidia.com and artifactory.nvidia.com are queried, because a build publishes where its commit's own CI config points: releases cut before the move to IL (1.7.0) still publish to the old instance. The second query goes away when that instance is retired. Only HTTP 200 is conclusive (an empty result set is a valid 200); anything else skips that release until the next cycle, so an Artifactory hiccup cannot fan out a build for every commit at once. Because the wheel job stamps that property only after a fully green build — and deletes its folder otherwise — a partial upload no longer reads as published, which the old "does `release/<ver>/<sha8>/` list a `nixl_cuNN` wheel" check could not tell apart. A failed build is retried on later cycles while its commit stays within the newest-10 window; to force a rebuild, delete the commit's folder in Artifactory (or just its `NIXL_SHA` property).
- **In-flight reservations:** Because the marker only appears when a build *ends*, a build still running at the next poll would be triggered a second time — Jenkins does not deduplicate parameterized builds, and the old check was masked from this only because partial uploads used to look complete. Before triggering, the poller writes `release/<ver>/.inflight/<sha8>` and skips any commit whose reservation is newer than `RESERVE_TTL_MIN`. Ageing is done in the scan against the storage API's `lastModified` (AQL rejected the relative date operators this instance offers), so stale reservations need no cleanup and nothing has to release one: `RESERVE_TTL_MIN` is one poll interval, so a build that failed or vanished simply lets its reservation lapse and the commit is retried a cycle later. Keep `RESERVE_TTL_MIN` in step with the cron if either changes.
- **Automatic on every PR:** No — standalone cron + manual only, never part of the PR CI path.

### `nixl-ci-build-llm-container` (standalone)
- **Trigger:** Manual only (no cron, no webhook).
- **What it does:** Builds the 2 LLM inference container variants (`vllm-cu13-nixl`, `sglang-cu13-nixl`) for x86_64/aarch64 from a published NIXL wheel set, publishes multi-arch manifests, and optionally (`RUN_TEST`) fires `nixl-ci-test-llm-container` per built variant.
- **Automatic on every PR:** No — standalone/manual only, used for release verification.

### `nixl-ci-cleanup-artifacts` (standalone)
- **Trigger:** Daily cron at 6 AM, or manual run with optional `DRY_RUN=true` parameter.
- **What it does:** Deletes stale Artifactory artifacts based on `.ci/cleanup-spec.json` — PR Docker images older than 1 day, CI base images not pulled in 2 weeks, verification Docker images and PyPI wheels older than 3 months, and staging PyPI wheels older than 2 days. The same spec runs against il.artifactory.nvidia.com and, until it is retired, artifactory.nvidia.com (verification images and wheels published before the move to IL). Images under `static/` (e.g. `static/infinia-libs`) are never deleted: the script skips that folder regardless of what the spec matches.
- **Matrix:** `.ci/jenkins/lib/cleanup-matrix.yaml`. Runs on an Ubuntu 24.04 container with `jf` and `jq` installed at runtime. `jf` is configured with `--basic-auth-only`: the IL credential is a reference token, and jf's default token auto-refresh (`api/security/token`) rejects reference tokens.
- **Automatic on every PR:** No — standalone/scheduled + manual only.

### `nixl-ci-queue-monitor` (standalone)
- **Trigger:** Hourly (`H * * * *`), or manual run.
- **What it does:** Reads the dlcluster queue (`squeue` over SSH as `svc-nixl`) and mails the Teams channel about CI builds whose allocation has been pending for 3 hours or more (`QUEUE_ALERT_AFTER`, in seconds). Only the oldest pending allocation per build is shown. The mail lists the pull request, the build, the partition, the wait, the pending reason and the queue position (place among the pending jobs of the partition, by Slurm priority).
- **Build and pull request:** The build comes from the Slurm job name (see [Slurm job naming](#slurm-job-naming); the `<variant>` values are listed in `ALLOCATION_LABELS`). The pull request comes from the `githubData` parameter of that Jenkins build, so a non-PR build is listed without one.
- **Once per build:** The last 1000 reported builds are kept in `/mnt/pvc/<job>/reported-builds.txt`. The file is updated only after the mail went out, so a failed mail is retried on the next run.
- **Recipient:** The Jenkins secret text `nixl-queue-alert-mail-to` holds the Teams channel address; the channel's email settings must accept the `nvidia.com` domain, not only team members. `ALERT_MAIL_TO` replaces it for a test run, which records nothing. A failure of the monitor itself is mailed to `MAIL_TO`.
- **Matrix:** `.ci/jenkins/lib/slurm-queue-monitor-matrix.yaml` renders the mail; the scan is `.ci/scripts/slurm-queue-monitor.py` (`--dry-run` prints the late builds only).
- **Automatic on every PR:** No — standalone/scheduled + manual only.

### `nixl-ci-test-llm-container` (standalone)
- **Trigger:** Manual, or chained asynchronously from `nixl-ci-build-llm-container` when `RUN_TEST` is enabled.
- **What it does:** Runs smoke/perf/accuracy tests for one published LLM inference container image on the `mizu` SLURM partition (2-GPU node); framework (vllm/sglang) is auto-detected from the image URL.
- **Automatic on every PR:** No — standalone/manual only.

### `nixl-ci-nightly` (standalone)

- **Trigger:** Nightly cron (`H 0 * * *`), or manual run (`UCX_REF`, `MAIL_TO` parameters).
- **What it does:** Fans out to `nixl-ci-gpu`, `nixl-ci-dl-gpu`, `nixl-ci-dl-gpu-ep`, `nixl-ci-gpu-vr`, `nixl-ci-gpu-vr-ep` with `UCX_VER=${UCX_REF}` (default `master`), waits for all five, and emails one consolidated report to `MAIL_TO` (default `nixl-ci-alerts@exchange.nvidia.com`) **only when a leg fails** — a green night is silent. This is the single place nightly UCX-`master` results are collected and sent from; per-PR runs of the GPU jobs cover only the release UCX version.
- **Matrix:** `.ci/jenkins/lib/nightly-matrix.yaml` — a lightweight ci-demo orchestrator (one groovy step: fan out, wait, mail), no GPU of its own.
- **Automatic on every PR:** No — standalone/scheduled + manual only.

## Path filtering

On PR runs, `nixl-ci-dispatcher` fans out only to the leaf jobs whose
components the PR touches, and posts a green "skipped" status for the rest so
the required checks stay satisfied. Which repository paths belong to which
component is declared in `.ci/path-filters.yaml`, maintained by the repo
maintainers and reviewed by DevOps (`CODEOWNERS` routes `.ci/` to
`@ai-dynamo/nixl-devops`). Which jobs run for which component is the job table
in `Jenkinsfile.dispatcher`, owned by DevOps. Manual and nightly runs are not
filtered.

Match rules follow gitignore conventions, applied to the repo-relative path
exactly as the GitHub API returns it:

| Entry | Meaning | Example |
|---|---|---|
| contains `/` and a wildcard | `**` spans directories, `*` stays within one segment | `examples/device/ep/**` is the whole subtree; `src/plugins/*/meson.build` is one level |
| contains `/`, no wildcard | that exact file, or anything beneath a directory of that path | `.gitlab/test_ep.sh`; `examples/device/ep` and `examples/device/ep/` both mean the subtree |
| no `/` | matched against any single path component, at any depth; a directory name matches its subtree, as in gitignore | `*.md`, `Cargo.lock` |
| leading `/` | anchored at the repository root, as in gitignore | `/README.md` is the root README only |

`**` is the form to write for a directory; the bare and trailing-slash forms
are accepted so a forgotten slash never turns a subtree into a dead entry.
`dir/*` means direct children only, as in gitignore. `**` is accepted only as
the last path segment. Entries starting with `*` must be quoted in YAML. No
other glob syntax is supported (`?`, `[...]`, `!` and `\` are rejected).

**Most specific entry wins.** A path takes the component of the matching entry
with the longest literal prefix (the text before the first wildcard, or the
whole entry when it has none). An entry without `/` can match at any depth,
so it always has specificity 0, below every path-bearing entry. Entries that
tie contribute together. This is what lets `/README.md` under `all` beat
`*.md` under `docs`, and what lets `all` keep `examples/**` while a more
specific component claims `examples/device/ep/**`. A PR's component set is the
union over its changed paths; for a renamed file both the old and the new path
count. A path that matches nothing counts as `all`. `all` is reserved and
always means "run every job".

### Components

| Component | Covers | Why |
|---|---|---|
| `docs` | `docs/**`, `fern/**`, `.ci/docs/**` (this file), `skills/**` and its `.agents/skills` and `.claude/skills` symlinks, the registered nested README paths, and `*.md` anywhere a more specific entry does not claim it | a docs-only PR runs no Jenkins job; the nested README entries override their enclosing code subtrees, while other Markdown inside code subtrees keeps its component |
| `ci` | `.github/**`, `.ci/path-filters.yaml`, the pre-commit/GitHub-Actions-only scripts `check_path_filters.py` and `check_prints.sh`, the queue monitor's `slurm-queue-monitor-matrix.yaml` and `slurm-queue-monitor.py`, and the root repo, lint and review configs (`.clang-format`, `.clang-tidy`, `.coderabbit.yaml`, `.codespellrc`, `.gitignore`, `.pre-commit-config.yaml`, `CODEOWNERS`) | no Jenkins PR job reads these files, so a Jenkins run tests nothing they change; GitHub Actions run them, and only the standalone `nixl-ci-queue-monitor` reads its two files. The rest of `.ci/` stays in `all` (PR jobs use it), and so do files only nightly jobs read, and `.gitlab/**` (the build and test scripts the Jenkins matrices run) |
| `nixl_store` | `runtime/store/**`, `.github/workflows/store-checks.yml`, `.gitlab/test_store_smoke.sh` | runs the non-GPU job, including its Store smoke step; the registered documentation READMEs select `docs`, while the benchmark and Python bindings packaging READMEs retain `nixl_store` |
| `all` | one entry per top-level directory and root file, plus explicit root, nixl-meta and Rust example README entries | runs every job; packaging READMEs retain build coverage, including kvbench through `benchmark/**` |

`CODEOWNERS` routes `.ci/path-filters.yaml` to `@ai-dynamo/nixl-devops` on
purpose: maintainers author the entries and DevOps approve them.

Before classifying Markdown as documentation-only, inspect packaging and build
consumers, including manifest templates, generated or copied inputs, workspace
inheritance, and implicit conventions such as Cargo's package README discovery.
`AGENTS.md` records this rule and the packaging exceptions; `CLAUDE.md` imports
that shared guidance. Check winning components with `components_for`, because
the registration hook alone only proves a file matches some entry.

### Registering a path

Every file in the repository must match an entry. New paths go into the
component they belong to, or into `all` when they should keep running the full
CI; every top-level directory and root file is listed explicitly under `all`,
so adding a top-level path means adding a line. The `check-path-filters`
pre-commit hook (`.ci/scripts/check_path_filters.py`, the reference
implementation of the rules above) fails on any staged or PR-modified file
that matches nothing:

```
tools/new.sh: not registered in .ci/path-filters.yaml; add it to a component or to 'all'
```

It also rejects an invalid config (unknown top-level key, missing `all`,
duplicate component key, unsupported glob) with exit code 2 and the reason.

### Job table

The dispatcher's `leafJobs` map carries the components each job cares about.
A job runs when the PR's component set contains `all` or any of the job's
components; `[]` means a core job that runs only on `all`. The `docs` and `ci` components select no leaf job.

| Branch | Job | Components |
|---|---|---|
| `non-gpu` | `nixl-ci-non-gpu` | `[nixl_store]` |
| `gpu` | `nixl-ci-gpu` | `[]` |
| `cmx` | `nixl-ci-cmx` | `[]` |
| `dl-gpu` | `nixl-ci-dl-gpu` | `[]` |
| `dl-gpu-ep` | `nixl-ci-dl-gpu-ep` | `[]` |
| `gpu-vr` | `nixl-ci-gpu-vr` | `[]` |
| `gpu-vr-ep` | `nixl-ci-gpu-vr-ep` | `[]` |
| `wheel` | `nixl-ci-build-wheel` | `[]` |
| `sanitizers` | `nixl-ci-test-sanitizers` | `[]` |
| `build-container` | `nixl-ci-build-container-pr` | `[]` |

This rule is firm: every job runs unless the YAML says the PR only touches
specific components. There is no way to express "run this job only when its
component is touched, even on a core change". When `nixl_ep` is registered,
the jobs that build or test EP code today (`nixl-ci-dl-gpu-ep`, `nixl-ci-gpu-vr-ep`,
`nixl-ci-build-wheel`, `nixl-ci-build-container-pr`) get `['nixl_ep']`.

### What a PR sees

The changed-file list comes from the GitHub API (`pulls/<n>/files`, a
merge-base diff, old and new names of renames both counted) and the YAML is
read through the GitHub contents API at the ref the dispatcher itself was
checked out from (`sha1`: the PR merge ref on webhook runs, whatever was
passed on a manual run). Both use plain `URL.openConnection` under the
existing GitHub token; the job runs in the Groovy sandbox, so the first runs
after a deploy need the JDK signatures approved once in *Manage Jenkins →
In-process Script Approval* (until then every PR runs everything and the
console names the rejected signature). The PR label `ci:full` forces a full
run.

| PR touches | Component set | Runs | Statuses |
|---|---|---|---|
| `docs/...`, `CONTRIBUTING.md` or a registered documentation README only | `docs` | nothing | 10 green "Skipped by path filter: PR touches docs", `blossom-ci` green `NIXL CI ended: ran 0/10 jobs (docs)` |
| Store code or a Store packaging README only | `nixl_store` | non-GPU job, including Store smoke | other 9 jobs skipped |
| `runtime/store/...` + core code | `nixl_store`, `all` | all 10, including Store smoke | as before |
| root `README.md` only | `all` (`/README.md`) | all 10 | as before |
| `docs/...` + `src/core/...` | `docs`, `all` | all 10 | as before |
| `.github/...`, a lint config or `.ci/path-filters.yaml` only | `ci` | nothing | 10 green "Skipped by path filter: PR touches ci", `blossom-ci` green `NIXL CI ended: ran 0/10 jobs (ci)` |
| any other file under `.ci/`, e.g. `.ci/scripts/common.sh` | `all` (`.ci/**`) | all 10 | as before |
| adds `tools/new.sh` without registering it | `pre-commit` fails on the PR; if merged anyway, `all` (unmatched) | all 10 | as before |
| any PR with label `ci:full` | `all` | all 10 | as before |
| manual run, no PR | `all` | all 10 | as before |

Whenever the decision cannot be made, the dispatcher runs everything and says
why in the console:

| Failure | Behaviour |
|---|---|
| GitHub API error or rate limit while listing files | full run, console says why |
| PR with 3000 or more changed files (GitHub's listing cap) | full run |
| PR with an empty file list | full run |
| YAML missing at the dispatcher's own ref (`sha1`) | full run |
| YAML present but malformed | full run, console shows the reason |
| Sandbox rejects a signature the filter uses (first runs after a deploy) | full run, console names the signature; approve it once |
| Any other error inside the filter | full run, reason `path filter error: …` |
| Unknown component name in a job's `components` | job runs only on `all`; no error |
| New file committed with `--no-verify`, unregistered | `pre-commit` check fails on the PR; dispatcher treats the path as `all` |
| Status post for a skipped job fails | logged, run continues; the PR then shows that context as missing rather than falsely green |

The console block to grep for in a dispatcher log:

```
Path filter: PR #<n>, <n> changed path(s)
  <path> -> <component>[, <component>]       or    <path> -> (unmatched -> all)
Path filter: components = [a, b]
Path filter: run = [branch, ...]; skip = [branch, ...]
```

or, when a reason applies, `Path filter: <reason>; running all jobs` followed by
the `run = ...; skip = []` line. The reason also reaches the PR: the final
`blossom-ci` status reads `NIXL CI ended: ran <k>/10 jobs (<components>[; <reason>])`
(truncated to 140 characters) and the build description carries
`| components: <components>[; <reason>]`, so a silent fallback is visible
without opening the console.

### GitHub Actions workflows

The same map gates GitHub Actions jobs. The reusable workflow
`.github/workflows/changes.yml` (`workflow_call`, output `components`, a JSON
array) lists the PR's files through the GitHub API (`pulls/<n>/files`, old and
new names of renames both counted), pipes them to
`check_path_filters.py --components` and prints each decision in its log.
`pull_request` events use the PR number from the event; a `push` to
`pull-request/<n>` takes `<n>` from the branch name. A gated workflow calls it
and puts an `if:` on its jobs, the Actions counterpart of the dispatcher's
`leafJobs` table:

```yaml
jobs:
  changes:
    uses: ./.github/workflows/changes.yml
  my-job:
    needs: changes
    if: ${{ !cancelled() && (needs.changes.result != 'success' ||
        contains(fromJSON(needs.changes.outputs.components), 'all') ||
        contains(fromJSON(needs.changes.outputs.components), 'docs')) }}
```

| Workflow | Runs on components |
|---|---|
| `clang-format`, `python-checks` | `all`, `ci`, `nixl_store` |
| `aws_efa_validation` | `all` |

A job skipped by `if:` reports as skipped, which satisfies a required check.
`pre-commit`, `copyright-checks` and `pr-size-check` always run, as they cover
every file type. `fern-check`, `fern-preview` and `store-checks` keep their
native `paths:` lists, and `build_validation`, `blossom-ci`,
`external_contributor` and `request-nvskills-ci` are not filtered.

`changes.yml` is built to fail open. Every step in it is `continue-on-error`
and a final step turns an empty result into `["all"]`, because a failed
`needs` job would make its dependents skip, and a skipped job satisfies a
required check. The `needs.changes.result != 'success'` term in each caller's
`if:` covers what a step cannot: a timeout, a cancelled run or a lost runner
of `changes` itself still runs the job. The output is `["all"]` for the PR
label `ci:full` (it counts from the next push or re-run, as the label alone
triggers no workflow), a PR of 3000 or more changed files (the API's listing
cap), a PR whose head is no longer the commit under test (a push landed
mid-run, so the file list may not match), a push to `main` or to a branch
that is not `pull-request/<n>`, any
other event (manual, scheduled), an empty file list, and any error (GitHub
API, checkout, Python, malformed YAML). Unlike the dispatcher it does not read
the YAML at a pinned ref: it reads the copy in the checked-out commit, so a PR
that edits `path-filters.yaml` is filtered by its own edit.

## Slurm job naming

Jobs submitted via the `slurmCI` module are named `${JOB_BASE_NAME}-${BUILD_NUMBER}`; jobs that run multiple parallel allocations within a build insert a `<variant>` before the build number to disambiguate. swx-jenkins-lib appends a random `-<hex>` suffix (8 hex digits) to every name, so a build aborted while its allocation is still pending can cancel it by name:

| Pipeline | Slurm job name pattern |
|---|---|
| `nixl-ci-gpu` | `nixl-ci-gpu-<build>-<hex>` |
| `nixl-ci-dl-gpu` | `nixl-ci-dl-gpu-<build>-<hex>` |
| `nixl-ci-dl-gpu-ep` | `nixl-ci-dl-gpu-ep-<build>-<hex>` |
| `nixl-ci-gpu-vr` | `nixl-ci-gpu-vr-<build>-<hex>` |
| `nixl-ci-gpu-vr-ep` | `nixl-ci-gpu-vr-ep-<build>-<hex>` |
| `nixl-ci-build-wheel` | `nixl-ci-build-wheel-<fw>-<build>-<hex>` (`fw`: `vllm` or `sglang`) |
| `nixl-ci-test-llm-container` | `nixl-ci-test-llm-container-<build>-<hex>` |

`squeue --name` matches whole names only, so use `squeue -u <user>` and look for the pipeline prefix to identify which pipeline owns a running job.

## Slurm allocation wait

Every Slurm pipeline's allocation step waits for resources (`SLURM_IMMEDIATE_TIMEOUT`, passed to `salloc --immediate`) before failing, so a busy partition queues the build instead of failing the PR. The allocation step has no step timeout of its own, so each job's `timeout_minutes` covers the full wait plus the job's build and test runtime. `SLURM_JOB_TIMEOUT` (`salloc --time`) counts from when the allocation is granted, so the wait does not shorten it.

The dlcluster jobs (`nixl-ci-dl-gpu`, `nixl-ci-dl-gpu-ep`, `nixl-ci-gpu-vr` and `nixl-ci-gpu-vr-ep`) wait up to 115h (114h for the EP jobs) with `timeout_minutes: 7080` (118h). Blossom kills a pod after 120h, and ci-demo sets each pod's `activeDeadlineSeconds` to `timeout_minutes` plus 10 minutes, so `timeout_minutes` must stay below 7190. A node maintenance can still kill a pod earlier. The scctl jobs (`nixl-ci-gpu`, `nixl-ci-test-llm-container` and the x86_64 sanity of `nixl-ci-build-wheel`) wait up to 4h (`14400`).

While a dlcluster allocation waits, it reports to the PR every hour (`queueReportEvery: "3600"`, swx-jenkins-lib `slurm.allocation()`): one PR comment, posted as `svc-nixl-github-token` and updated in place, has a row per queued allocation with its pipeline link, queue position (its place among the partition's pending jobs that wait for a slot, in Slurm priority order, from `squeue`), time waited and Slurm pending reason. A row turns to "got a slot" or "ended without a slot" when the wait is over, and a newer build of a job replaces the rows of its older builds. Builds without a PR (nightly, manual runs) post nothing. The scctl jobs do not report: the library reads the queue over SSH only.

`nixl-ci-nightly` does not wait that long: a leg still queued at its 540-min fan-out timeout is aborted, so nightly runs do not pile up across days.

When changing `SLURM_IMMEDIATE_TIMEOUT`, change `timeout_minutes` by the same amount.

[`nixl-ci-queue-monitor`](#nixl-ci-queue-monitor-standalone) reports dlcluster allocations pending for 3 hours or more.

## Slurm container image sync

Every Slurm pipeline has a `Sync Container Image` step right after its allocation step. The first `srun --container-image=...` on a node makes pyxis pull and unpack the whole CI image, which can take many minutes on a slow registry or node. Doing that inside the first test stage would spend that stage's timeout before any test runs.

The sync step runs a cheap environment check (`hostname`, `nvidia-smi -L`, `df -h /`) with the same `dockerImage` and `containerName` the test steps use, under its own 30 min timeout. Later steps reuse the named container, so their timeouts only cover the tests, and a failed or slow import shows up as its own stage. The GPU check does not fail the step when no GPU is visible; it only prints `no-gpu-visible`.

When adding a Slurm pipeline, add this step after the allocation and keep its `dockerImage`/`containerName` identical to the test steps'.

## Slurm step pod size

The `slurmCI` steps only submit work to the Slurm node and wait, so they run on a pod limited to 1 CPU / 2Gi.

In the GPU test pipelines (`test-matrix.yaml`, `test-dl-matrix.yaml`, `test-dl-ep-matrix.yaml`, `test-vr-matrix.yaml`, `test-vr-ep-matrix.yaml`) and in `build-wheel-matrix.yaml`, only the build steps need the full pod (the image compile, or the wheel and sanity image builds). These pipelines add a `slurm_helper` image entry and split the steps with ci-demo's `stage` key: the build steps are in stage `build` on the full-size image, and the allocation, sync and test steps are in stage `test` on `slurm_helper`. ci-demo runs the stages one after the other and gives each stage its own pod, so the large pod is released when the build finishes. `pipeline_stop` also runs on `slurm_helper`.

`slurm_helper` is built from `.ci/dockerfiles/Dockerfile.slurm_helper`, which holds only the SLURM clients (`scctl` on x86_64, `openssh-client` for the dlcluster head node), so its pods pull a small image. `Dockerfile.build_helper` holds the container tools and no SLURM client. A new stage starts from a clean workspace; nothing is passed between the two stages except the images in Artifactory and the Slurm job id files on the PVC. In `build-wheel-matrix.yaml` the sanity images are built in stage `build`, on the same helper pod as the x86_64 wheels, so the wheels never cross a stage. Steps on two different pods are ordered only at a stage boundary, so the allocations, which used to queue while the images built, now start after both images are pushed; stage `test` also waits for the aarch64 wheel build, so if that build fails, neither sanity runs in that build.

`test-llm-container-matrix.yaml` has no build step, so it needs no stages: its only image is `slurm_helper`.

When adding a step to one of these pipelines, set `stage` on it: a step without `stage` goes to a separate `default` stage.

## How to trigger CI manually

- **Full Jenkins pipeline for a PR:** comment `/build` on the PR (requires authorization — see `Authorization` step in `blossom-ci.yml`).
- **Re-run a single Jenkins job with different parameters:** use `workflow_dispatch` on `blossom-ci.yml`, or trigger the Jenkins job directly if you have Jenkins access.
- **Container/wheel builds outside the launcher schedule:** run `nixl-ci-build-container` or `nixl-build-wheel` manually from the Jenkins UI with custom parameters.

## Image tag management

The PR jobs cache their base and helper images in Artifactory. Each Dockerfile has
its own tag, held in a variable that appears as `CI_BASE_TAG: "CI_MANAGED"` (or one of
the others below) in the matrix YAML files listed in `cidemo-init.sh`. The placeholder
is intentional and must not be replaced with a static value.

At the start of every Jenkins run, `cidemo-init.sh` sets each tag to the short hash of
the last commit that touched any of the image's files (`IMAGE_TAGS` in the script):

| Variable | Files |
|---|---|
| `CI_BASE_TAG` | `Dockerfile.base`, `build.sh`, `common.sh`, `doca.env` |
| `CI_BUILD_HELPER_TAG` | `Dockerfile.build_helper` |
| `CI_SLURM_HELPER_TAG` | `Dockerfile.slurm_helper` |
| `CI_VLLM_BASE_TAG` | `Dockerfile.vllm-base` |
| `CI_SGLANG_BASE_TAG` | `Dockerfile.sglang-base` |
| `CI_WHEEL_BASE_TAG` | `Dockerfile.manylinux`, `doca.env`, `build-webrtc.sh`, `webrtc.patch` |
| `CI_NIXL_BASE_TAG` | `contrib/Dockerfile`, `doca.env`, `contrib/gcp-rxdm-dxs/` |
| `CI_NIXLBENCH_BASE_TAG` | `benchmark/nixlbench/contrib/Dockerfile`, `doca.env`, `contrib/gcp-rxdm-dxs/` |

`CI_TEST_IMAGE_TAG`, the tag of the PR test images, is the commit being tested, so all
jobs of a run share them. When `UCX_VER` is set (the nightly), it is the job name and
build number instead, so each job builds its own image: a branch like `master` can move
between two runs of the same commit.

It patches the YAML files in the Jenkins workspace with `sed` before the matrix library
reads them. No commit or push is made. The script fails if a listed file does not exist
or if a placeholder is left.

**Caching behaviour:** a tag is stable as long as its files are unchanged, so PRs that do
not touch them share the cached images. A PR that changes one Dockerfile rebuilds only
that Dockerfile's images.

**UCX in the cached images:** `v1.24.x` is a moving branch, and a tag does not change when
the branch does. If NIXL needs a newer UCX commit than the cached images have, change the
date in the comment above `UCX_VERSION` in `Dockerfile.base` and above `UCX_REF` in
`contrib/Dockerfile`. That gives new tags, so the images are rebuilt.

**You never need to update a tag by hand**, but keep `IMAGE_TAGS` complete: when a cached
image starts to use another file from the repo, add the file to its line. `build_args` are
in the matrix YAMLs and do not change the tag, so a new value there needs a change in the
Dockerfile too (for example the `ARG` default), or the old image is reused.

## Registry push retries

Transient `HTTP 503 Service Unavailable` responses from Artifactory were failing
otherwise-green builds at the push step, after the image had already built
successfully. Every image push now retries, but the mechanism differs because
`--retry` was only added in podman 5.0 and most push steps run on an older one.

**`build-container-matrix.yaml`** runs on `quay.io/podman/stable:v5.7.1` and uses
the native `--retry 5`. podman already retries this class of error —
`go.podman.io/common/pkg/retry` treats HTTP 502-504 and network errors as
retryable, while failing fast on unauthorized, denied and unknown
name/manifest, so a larger budget never delays a genuine failure. `--retry N`
counts retries *after* the initial push, and the backoff is `2^attempt` seconds
plus 10% jitter. The default of 3 retries therefore spans 1+2+4 = 7 seconds,
which the outages above outlasted; `--retry 5` extends it to 1+2+4+8+16 = 31
seconds over 6 attempts. `--retry-delay` is left unset on purpose: passing it
replaces the exponential backoff with a fixed delay.

**`test-matrix.yaml`, `test-dl-matrix.yaml`, `test-dl-ep-matrix.yaml` and
`build-wheel-matrix.yaml`** push from a `Dockerfile.build_helper` container,
which installs podman from Ubuntu 24.04 apt (4.9.x). podman 5 is not available
for 24.04 — not in `noble`, `noble-updates` or `noble-backports` — so these use
a shell retry loop deliberately matched to the flag: 6 attempts with 1, 2, 4, 8
and 16 second delays. The one behavioural difference is that the loop retries on
any failure, so an auth error waits out the backoff instead of failing
immediately.

`build-wheel-matrix.yaml` is the easy one to get wrong: its `Prepare` step
symlinks `docker` to `podman` in two different containers, and the push in
`build-sanity-image.sh` runs in the `build_helper` one, not the
`manylinux` runner. Check the step's `containerSelector` against
`runs_on_dockers`, not just whether `docker` is podman.

## Registry logins

`il.artifactory.nvidia.com` allows anonymous pulls. A pipeline whose own steps
never push an image therefore does not log in to it, and does not bind
`svc-nixl-il-artifactory-token`, before its podman builds. Two pipelines qualify:
`build-container-pr` (`Setup docker`) and `nixl-build-wheel` (`Prepare`).
`build-container-pr` still logs in to `gitlab-master.nvidia.com:5005`, which
needs auth to pull. Pipelines whose steps push keep their login where it was.
ci-demo's own login for `registry_auth` image builds is separate and unchanged.

A single registry login used to fail the whole build. Two transient failures
have done this while sibling branches logged in with the same credentials
seconds apart: `invalid username/password` from `il.artifactory.nvidia.com` or
`gitlab-master.nvidia.com:5005`, and `lookup il.artifactory.nvidia.com: i/o
timeout`. Every explicit login step therefore pipes its token into
`.ci/scripts/registry-login.sh <registry> <username>`, which runs `podman login
--password-stdin` up to 5 times, 15 seconds apart. Each attempt is capped at 60
seconds, because `podman login` has no response deadline: a registry that
accepts the connection but never answers would otherwise hang the step until the
job timeout. Unlike podman's own push
retry, it also retries auth errors, because those are the transient ones here. A
revoked credential therefore fails after about a minute rather than at once.

The logins ci-demo performs for `registry_auth` (`docker.withRegistry` in its
`Matrix.groovy`) are not covered. They have no retry, so a transient failure in
`Setup Image` / `Build Docker` still fails the build until ci-demo adds one.

## Authenticated dependency clones in image builds

`contrib/Dockerfile`, `contrib/Dockerfile.manylinux` and
`benchmark/nixlbench/contrib/Dockerfile` clone their third-party dependencies from
github.com. github.com intermittently answers anonymous clones with an HTTP 401, which
git reports as `could not read Username for 'https://github.com'` — it refers to the
missing terminal git tried to prompt on, not to DNS or connectivity.

Every cloning `RUN` mounts an optional build secret,
`--mount=type=secret,id=ghconfig,target=/root/.gitconfig`, holding
`http.https://github.com/.extraheader = AUTHORIZATION: basic <base64 user:token>`, so
every request to github.com is authenticated rather than anonymous. This includes the
NIXL `meson setup` `RUN`s, which clone the `taskflow` and `prometheus-cpp` `[wrap-git]`
subprojects implicitly; later meson-python builds reuse the downloaded subprojects.
It also includes the nixlbench custom-UCX build (`ucx_custom_image`), whose `autogen.sh`
fetches UCX's `external/gpunetio` submodule. `autogen.sh` only warns when that fetch
fails and `make` then dies in the `gdaki` module, so the stage checks for an empty
`external/gpunetio` and fails right after `autogen.sh` instead.
`GIT_TERMINAL_PROMPT=0` is an `ARG`, so it applies to these builds without persisting
into the shipped images.

When nothing supplies the secret the target file is not created (an empty secret gives
an empty file) and the clone is anonymous — verified on podman 4.4.4, 4.9.4, 5.0.3 and
5.7.1 and Docker 29 BuildKit. `RUN --mount` needs BuildKit or podman/buildah: Docker's
legacy builder (`DOCKER_BUILDKIT=0`) rejects it, so `build-container.sh` defaults
`DOCKER_BUILDKIT=1` for pre-23 Docker.

The credential, `svc-nixl-github-read-only-token`, is a fine-grained token (format
`github_pat_` plus letters, digits and underscores) with read-only access to public
repositories and no other permissions. PR builds run PR-controlled code with it
available, so it must stay that way. Because the header is sent on every request, a
revoked, expired or org-blocked token fails **every** github.com clone in these jobs,
not only the ones GitHub would have challenged — rotate it before it lapses.

CI supplies it through `DOCKER_BUILD_EXTRA_ARGS`, a generic passthrough that
`contrib/build-container.sh` and `benchmark/nixlbench/contrib/build.sh` append to their
`docker build` command (empty by default; word-split, so no paths with spaces). In
`build-container-pr-matrix.yaml`, `build-container-matrix.yaml`,
`build-wheel-publish-matrix.yaml` and `build-wheel-matrix.yaml`:

- the setup step binds the token and calls `write_github_gitconfig /tmp/ghconfig`
  (`.ci/scripts/common.sh`), which writes the config with tracing off and mode 600, or an
  empty file when no token is bound;
- each build step sets
  `DOCKER_BUILD_EXTRA_ARGS="--secret id=ghconfig,src=/tmp/ghconfig"` before calling
  the build script;
- the nightly's agent-side clones (`ucx-src`, `nixl-src`) use the same file
  additively via `git -c include.path=/tmp/ghconfig clone ...`, leaving any existing
  global git config (e.g. `safe.directory`) intact.

The token never lands in an image layer or in `podman history`. Still anonymous: the UCX
ref lookup in `build-container-matrix.yaml`'s Groovy pre-step, which runs before any
credential is bound.

`build-wheel-matrix.yaml` passes `--wheel-base-image`, which skips the `wheel_base`
stage that holds the manylinux clones (`build-container-pr-matrix.yaml` does the same
for `contrib/Dockerfile`'s `nixl_base` and the nixlbench `nixlbench_base` with
`--build-arg nixl_base=<image>` / `nixlbench_base=<image>`); its `Build Wheel` step binds the token, writes
`/tmp/ghconfig` and passes the secret itself, for the `wheel` stage's `meson setup`. That base, and `Dockerfile.base`, are
built by ci-demo; see the next section.

## Authenticated clones in ci-demo-built images

ci-demo builds the images declared with `file:` in a matrix (`Dockerfile.base`,
the manylinux `wheel_base`, `nixl_base`, `nixlbench_base`) outside any step. github.com intermittently answers
anonymous clones with an HTTP 401, which git reports as `could not read Username for
'https://github.com'` — the missing terminal git tried to prompt on, not DNS.

- Each such `runs_on_dockers` entry sets `credentialsId: 'svc-nixl-github-read-only-token'`,
  which ci-demo binds around that image's build.
- `pipeline_on_image_build` calls `write_github_gitconfig /tmp/ghconfig`
  (`.ci/scripts/common.sh`) in the build pod: a git config whose
  `http.https://github.com/.extraheader` authenticates every github.com request
  (tracing off, mode 600), or an empty file when nothing is bound.
- The entry's `build_args` pass it as `--secret id=ghconfig,src=/tmp/ghconfig`, and
  `Dockerfile.base` mounts it at `${_HOME}/.gitconfig` (`mode=0444`, non-root user)
  on the `build.sh` and vLLM `RUN`s. It never lands in a layer or `podman history`.
  `GIT_TERMINAL_PROMPT=0` is an `ARG`, so it does not persist into the image.

An unbound or empty secret leaves the clones anonymous, as before. A revoked, expired
or org-blocked token, however, fails every github.com clone in these builds, since the
header is sent on every request.

## Authenticated meson subproject clones in the test pipelines

`meson setup` clones the `taskflow` and `prometheus-cpp` `[wrap-git]` subprojects
(and prometheus-cpp's civetweb and googletest submodules) from github.com. The test
pipelines run it through `.gitlab/build.sh` outside the image builds above, with the
same credential:

- The `Build` steps of `build-matrix.yaml` (`nixl-ci-non-gpu`), `test-cmx-matrix.yaml`
  and `test-sanitizer-matrix.yaml` run `build.sh` in the job container. They bind
  `svc-nixl-github-read-only-token`, call `write_github_gitconfig /tmp/ghconfig` in a
  subshell, and export `GIT_CONFIG_COUNT=1`, `GIT_CONFIG_KEY_0=include.path` and
  `GIT_CONFIG_VALUE_0=/tmp/ghconfig`. Every git process the step starts, including
  meson's clones and their submodule fetches, inherits that, without changing
  `~/.gitconfig`; the variables carry only the file's path (git ≥ 2.31).
- The image-build steps of `prebuild-matrix.yaml` and the five GPU job matrices build
  `Dockerfile.gpu-test` with `build-test-image.sh`. They bind the token, and the script
  writes `/tmp/ghconfig` and passes
  `--secret id=ghconfig,src=/tmp/ghconfig`. `Dockerfile.gpu-test` mounts it at the
  default `/run/secrets/ghconfig` (`mode=0444`, for the non-root build user) on its
  `build.sh` `RUN` and points `build.sh` at it with the same `GIT_CONFIG_*` variables,
  so no home directory is involved. A secret mount exists only during that `RUN`.

As above, an empty config leaves the clones anonymous, and an invalid token fails them.

## UCX drop tool in CI images

`Dockerfile.base` installs `ucx_drop_tool` at `/usr/local/bin` in every image it
builds. It is an internal fault-injection tool (UCX MR nbu-swx/ai/ucx!15) for
fault-tolerance tests.

- The binaries were built once by hand (static `libucs`, Ubuntu 22.04 glibc) and
  uploaded to `sw-nbu-swx-nixl-generic-local/ucx_drop_tool/{x86_64,aarch64}/` on
  il.artifactory, which allows anonymous reads. The path is not versioned.
- The download uses `curl --retry 5 --retry-all-errors`, so a network blip retries
  instead of failing the image build. `--max-time 60` caps each attempt and
  `--retry-max-time 300` stops retrying after five minutes, so a stalled download
  fails the build in minutes instead of hanging.
- A re-uploaded binary reaches CI only when the base images rebuild, i.e. when
  `CI_BASE_TAG` changes (see [Image tag management](#image-tag-management)).

## Related docs

- [Build Wheel Matrix CI Job Documentation](build-wheel-matrix-ci.md) — deep dive into `nixl-ci-build-wheel`.
- [Wheel inspection tool](wheel-inspect.md) — comparing a wheel set against a reference release.
- [Setting up NVIDIA GPU with RDMA support on Ubuntu](setup_nvidia_gpu_with_rdma_support_on_ubuntu.md)
