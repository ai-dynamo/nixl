<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# NIXL PR Review Guidelines

This file covers pull-request review behavior and comment style. Coding,
error-handling, logging, and docstring rules live in `docs/CodeStyle.md`;
backend plugin contracts and documentation rules live in
`docs/BackendGuide.md`.

---

## Review Philosophy

Good reviews are direct, specific, and short. Reviewers commonly ask a
question rather than making a demand — "can we ...?", "why not ...?" — which
signals a soft suggestion versus a hard requirement.

- **Compactness** — the implementation should be as small as possible; avoid
  redundant state and remove anything unused
- **Consistency** — changes must match existing code in style, naming,
  abstraction level, and philosophy, including the same behavior and status
  codes across backends for the same option or condition (for example,
  `NIXL_ERR_NOT_SUPPORTED` for an unsupported memory type)
- **Optimize the data path** — prioritize performance comments when the changed
  code runs per transfer or per descriptor; control-path code can trade speed
  for clarity
- **Don't pile on** — if the same issue is already raised in the PR
  discussion, including review bot threads such as CodeRabbit's, do not raise
  it again; support the existing thread instead. If the author replied with a
  good explanation, move on unless the current code or CI contradicts it

---

## CI Gates

CI blocks a PR on these checks, so do not comment on them:

- **Formatting** — `clang-format` on changed C/C++/CUDA lines, except under
  `examples/device/ep/` and `runtime/ep/`
- **Copyright** — the SPDX header and its end year on changed source files
- **Python and pre-commit** — `black`, `isort`, `flake8`, `mypy`, `codespell`,
  `yamllint` and `check-path-filters` (`.ci/path-filters.yaml`), and the
  whitespace and file-format hooks in `.pre-commit-config.yaml`, plus built-in
  `print()` checks (`.github/workflows/python-checks.yml`)
- **Fern docs** — `fern check` and `fern docs md check` on `fern/`
  (`.github/workflows/fern-check.yml`)
- **PR size** — more than 500 lines added to modified files, excluding
  `subprojects/`

---

## PR Size and Scope

Large PRs slow down the entire team:

- **New files** — new files do not count toward CI's 500-line size gate; if
  they make a PR large, ask the author to split it when the parts can be
  reviewed separately
- **Bug fix PRs** — must contain only the fix and directly related test
  coverage; no unrelated refactoring
- **Feature PRs** — must not refactor code unrelated to the feature
- **Refactoring** — must be in a separate PR, with no functional changes

---

## Backports

These rules apply to PRs that target a `release/<version>` branch, such as
`release/1.6.0`.

- **Ports from `main`** — when the PR ports one or more PRs that target
  `main` (merged or still open):
  - **Original PRs** — the PR description should link each original PR (for
    example, "Port of #2537" or "Cherry-pick of #2308"), and titles usually
    use a `[release/<version>]` prefix. Ask the author to add a missing link
  - **Same changes** — compare the changes and tests with the original PRs;
    nothing unrelated should be added
  - **Adaptations** — a difference from the originals is allowed only to fit
    the release branch, for example code that moved or a helper that does not
    exist there; the description should explain it
- **Size** — do not ask to split a backport for its size, because it keeps the
  size of the original PRs
- **Release-only changes** — version bumps, attribution updates, dependency
  pins, and fixes or reverts made only for the release have no original PR;
  review them as normal PRs

---

## Test Expectations

Derive required test coverage first from the PR's stated goal, then from the
behavioral risks introduced by the implementation. Avoid asking for tests that
cover incidental implementation details without a plausible regression risk.

- **Bug fixes** — must add a focused regression test, because the existing
  suite did not catch the issue. If a test is not practical, ask the author to
  explain the coverage gap
- **New features and APIs** — must test both the success and the error paths
- **Internal flow changes** — should be covered by existing tests/CI or by a
  new focused test. If relying on existing coverage, identify the relevant
  test or CI job before asking for more tests
- **Test location** — new C++ tests follow the layout of the component's
  existing tests; Python tests go in `test/python/`
- **Real code path** — a test must exercise the changed NIXL code, not only
  sockets, mocks, or wrappers that would pass if the change were wrong
- **Hardware-dependent paths** — changes that need a GPU, RDMA, or storage
  device should name the CI job or manual run that covers them
- **Build/CI changes** — should have enough validation to show the stated CI
  behavior changed as intended, either through CI results, dry-run output, or
  a small script/unit test when practical
- **Performance claims** — need benchmark numbers (such as `nixlbench` or
  `kvbench`) with the backend, hardware, transfer sizes, and before/after
  results

Review test, mock, and CI script code as strictly as product code:

- **Cleanup on failure** — every early return, failed assertion, or script
  exit path (including an early exit under `set -e`) must still release
  resources, remove temporary files, and restore host state the test changes,
  such as hugepages, sysctl, or environment (use the fixture teardown or an
  existing `trap`)
- **Isolation** — test cases must not share mutable fixtures, so a failure in
  one case cannot cascade into the next
- **Robust checks** — avoid assertions that depend on incidental counts or
  timing (for example, `-eq 2` on log lines when `-ge 2` states the intent)
- **Faithful mocks** — a mock must follow the real API's contract (argument
  sizes, error codes such as `-FI_ETOOSMALL`, retry behavior); otherwise the
  test can pass while the real path fails
- **Default configuration** — tests should run with default modes unless the
  non-default mode is what they test, and should configure components through
  their API parameters rather than environment variables when a parameter
  exists
- **Reuse test infrastructure** — extend an existing fixture or test (for
  example, `TestTransfer`) instead of adding a parallel one

---

## Review Checklist

Read `docs/CodeStyle.md` and any subsystem guides relevant to the diff
before commenting.

Review by risk, in order:

1. Public API, ABI, and plugin API compatibility.
2. Correctness, error handling, cleanup, and resource lifetime.
3. Concurrency and data-path performance.
4. Test expectations and build metadata for changed files.
5. Documentation and style.

Focused checks:

- **Public API** — installed headers come from `install_headers()` calls in
  `meson.build`, `src/api/device/gpu/meson.build`, and
  `src/utils/device/proxy/meson.build`. The telemetry plugin API in
  `src/api/cpp/telemetry/`, the Python API in `src/api/python/`, the Python
  and Rust bindings in `src/bindings/`, and the NIXL EP Python API in
  `examples/device/ep/` and `runtime/ep/` (called by inference frameworks
  such as vLLM and SGLang) are public API surface too. Ask why each new
  public API or exposed implementation detail is needed, and check that no
  Abseil type appears in a public header. Check whether changes to
  `src/api/cpp/backend/` or `src/api/cpp/telemetry/` require bumping
  `NIXL_PLUGIN_API_VERSION` or `NIXL_TELEMETRY_PLUGIN_API_VERSION`, and check
  changes to serialized metadata or wire formats (`src/utils/serdes/`,
  `getConnInfo` / `loadRemoteConnInfo`, `getPublicData` / `loadRemoteMD`).
- **Error handling and logging** — check exceptions, status returns, and log
  levels against `docs/CodeStyle.md`; do not flag an exception versus a
  `nixl_status_t` return as a missing form of the other. Flag a status that
  is dropped or overwritten with no `(void)` or comment saying why.
- **Transfer and resource lifetime** — registrations, descriptors, and
  metadata must stay valid until the transfer completes. When a backend splits
  one request into several submissions, a failure after a partial submit must
  not leave work running after `releaseReqH` frees the request. For keyed or
  cached metadata and connections, trace ownership and cleanup scope end to
  end so cleanup does not affect unrelated live users. When a change marks,
  initializes, validates, or reclassifies state, place the fix at the earliest
  point where the invariant holds.
- **Non-blocking transfers** — `postXfer` and `checkXfer` must not wait for
  the transfer to complete; `checkXfer` returns `NIXL_IN_PROG` while it runs.
- **Thread model** — honor the agent's `nixl_thread_sync_t` mode, so an agent
  with `NIXL_THREAD_SYNC_NONE` pays no lock cost, and start progress threads
  only when `enableProgTh` asks for them. Flag a mutex held across long calls.
- **Per-transfer cost** — flag allocations, lookups, and validation in
  `postXfer` that could run once in `prepXfer`.
- **Plugin boundaries** — a plugin lives in `src/plugins/<name>/` and must not
  use another plugin's internals; shared code belongs in `src/utils/`. A
  backend's capability flags (`nixl_backend_capability_t` / `supports*`) and
  `getSupportedMems` must match what it implements.
- **Bindings** — check object lifetime across the language boundary, the
  mapping of statuses and exceptions, and GIL assumptions.
- **Build options** — when a PR adds or changes an option in
  `meson_options.txt` or a `dependency()`, trace it through `meson.build` and
  the CI scripts in `.ci/`, `.gitlab/`, and `contrib/`. A new plugin is
  listed in `all_plugins` in `meson.build`. Its dependency check usually
  lives in `src/plugins/meson.build`: it uses `required: false`, fails with
  `error()` when `is_explicit_enable` is set and the dependency is missing,
  and otherwise skips the plugin. A dependency check must cover every
  required component, not just one. An `#ifdef` guards only symbols that may
  be unavailable.
- **Docs and comments** — new environment variables use the `NIXL_` prefix;
  document them and other user-visible changes in `docs/` or `fern/`. When a
  PR changes code, documentation, or code comments, check that the
  documentation matches the behavior and that code comments match the
  implementation.
- **PR title and description** — the description should follow
  `.github/pull_request_template.md`, and the "Why?" should explain the value
  for the user. Check each concrete claim (a TODO moved, a check added or
  dropped, an argument made required, a mode supported, a doc-only change)
  against the diff, and flag any the code does not match, or a major change
  it omits, with a suggested update.
- **Reuse before adding** — before accepting a new helper, thread pool,
  fixture, config path, or utility, search the repository for an existing
  one. If it exists, ask to reuse it (moving it to `src/utils/` if another
  plugin owns it) and name it in the comment.

When a finding depends on a code or plugin rule, cite the rule from
`docs/CodeStyle.md` or `docs/BackendGuide.md` instead of restating broad style
guidance.

---

## NIXL C++ Conventions

The C++ rules live in `docs/CodeStyle.md`. Flag them only in lines the PR
adds, as `minor:` unless they hide a bug, and not when the surrounding code
in the same file or directory uses the same pattern as the PR.

---

## Do Not Post

Maintainers dismiss these, so leave them out:

- **Generic test requests** — ask for a test only when you can name the
  scenario, the plausible bug it would catch, and the existing test file or
  fixture where it runs in CI. Do not ask for tests of build, CI-script, or
  docs-only changes, or for paths that need multi-GPU or RDMA hardware when
  the PR states how they were validated
- **Speculation** — concerns that need a hypothetical caller, a violation of
  a contract the code or docs already state, or a thread interleaving the
  agent's thread mode rules out
- **Off-path performance** — performance of setup, init, plugin loading,
  option parsing, tests, or CI scripts, unless the cost is clearly large
- **Stated decisions** — a design choice the PR description or a code comment
  explains, unless you show a concrete defect in it
- **PR text nits** — typos, grammar, or formatting in the PR title or
  description
- **Out of scope** — changes to files the PR does not touch, or follow-up
  work the PR does not need
- **Readability nits** — extracting a helper, naming a repeated constant,
  merging adjacent blocks, or reordering checks, unless the code is
  misleading as written

These are not nits, so do flag them:

- A comment or doc that is stale, vague, or wrong about the code
- A missing `TODO` on a temporary workaround
- A name that misdescribes what a function does or clashes with another symbol
- A public API, return value, or check that is broader or narrower than needed

Before posting, look for the code that would make the comment wrong: callers,
guards, existing tests, docs, and the same pattern elsewhere in the file. Drop
the comment only if that code shows it is wrong; a concrete, low-severity
finding is still worth a `minor:` comment.

---

## Comment Style

| Situation | Phrasing pattern | Example |
|-----------|-----------------|---------|
| Hard requirement | Direct statement | `blocker: this frees the request while chunks are still in flight` |
| Standard request | Plain imperative, or "please" | `please return NIXL_ERR_NOT_SUPPORTED here, as the DRAM path does` |
| Soft suggestion | `maybe` / `can we` | `maybe we could reuse the existing helper here?` |
| Opinion | `I think` | `I think this should stay internal, users can't pick a good value` |
| Nit | `minor:` prefix | `minor: drop the std::atomic, every access is under the mutex` |
| Question about intent | Direct question | `why is this a public API?` / `is this intended?` |
| Alternatives | `why not` / `instead` | `instead of a new setter, can we pass it to the constructor?` |
| Code suggestion | Inline block | ` ```suggestion ... ``` ` |

**Severity levels:**

| Prefix | Meaning |
|--------|---------|
| `blocker:` | Must fix before merge: crash, data corruption, security hole, broken CI |
| *(none)* | Should fix; warrants discussion if there is a good reason not to |
| `minor:` | Nice to fix, will not block merge |

**Severity formatting:** Do not use markdown severity headings, emoji labels,
`[P2]`, `[important]`, or uppercase labels such as `MINOR`/`BLOCKER`. If
severity is needed, use only the inline prefixes from the table: `blocker:` or
`minor:`.

**Blocker bar is high.** Naming debates, default value choices, and
documentation gaps are never blockers — they go in the no-prefix or `minor:`
bucket. An uncertain concern is never a blocker.

**Length:** 1–2 sentences per comment. Use a longer comment only when the
issue is complicated and non-obvious.

**Language:** Use simple English — many contributors are non-native speakers.
Do not use abbreviations such as "pls", "lgtm", "imo", "idk", etc.

**Actionability:** Omit observations that identify neither a concrete impact
nor a specific question or requested action.

**Comment order:** For change requests, start with the requested action, then
briefly explain why it is needed when the reason is not obvious. For uncertainty
or intent, ask a direct question. Example:
`please move this lookup to prepXfer. Otherwise, it runs on every postXfer
call.`

**Comment scope:** One comment per distinct issue; do not bundle unrelated
points.

**Comment placement:** Inline comments for file-level issues; general PR
comment only for PR-level concerns.

**Review body:** Avoid generic review-summary comments such as `Code Review`,
finding counts, severity counts, or `N findings posted inline`. Leave the
review body empty unless there is a real PR-level concern.

**Code suggestions:** Prefer a GitHub `suggestion` block
(` ```suggestion ... ``` `) when the requested change is obvious and
mechanical. If needed, add one short sentence after the suggestion explaining
why the change is needed. For anything requiring judgment, describe the problem
and let the author propose the fix.
