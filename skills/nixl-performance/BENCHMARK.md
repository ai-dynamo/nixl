# Skill Benchmark: nixl-performance

> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

## Publication Recommendation

Recommended for publication based on the completed evaluation evidence in this report.

## Evaluation Metadata

- Skill: `nixl-performance`
- Validation status: `passed`
- Evaluation date: 2026-12-30
- Evaluator version: `1.6.18`
- Agents: Codex (`openai/openai/gpt-6.1-sol`)
- Tasks: 9 evaluation tasks (7 positive, 2 negative)
- Dataset digest: `sha256:671dfc553bbf37eb1c9d28fd12ed4189d9ecfb3c55d5be02b98d6199fc32b8f8` (skill-evaluator-dataset-snapshot/1)
- Attempts per task: 1
- Environment: `k8s-sandbox`
- Tier 2 evidence: required for publication
- Tier 3 evidence: required for publication
- Tier 3 run ID: `20261230_132511_349_c18d091d08d4`
- Source digest: `sha256:b8d35fc2087e213709f891111aaf5afbb2c953fbfaa0fac9eddeae287955b679` (skill-evaluator-source-tree/2)
- To reproduce this CI attempt policy, pass `--n-attempts 1 --no-stop-on-pass` to override `evals/config.yml`.

Each task attempt ran in its own isolated sandbox pod.

## Tier 1 LLM Provenance

SkillSpector provider, model, analyzer revision, and determinism evidence retained for this scan.

| Skill | Provider | Adapter | Analyzer | Model | Revision | Determinism |
| --- | --- | --- | --- | --- | --- | --- |
| nixl-performance | not recorded | openai | mcp_tool_poisoning | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nixl-performance | not recorded | openai | semantic_developer_intent | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nixl-performance | not recorded | openai | semantic_quality_policy | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nixl-performance | not recorded | openai | semantic_security_discovery | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |
| nixl-performance | not recorded | openai | meta_analyzer | `openai/openai/gpt-5.2` | `2.13.5` | nondeterministic / provider_defaults |

- Controls for `nixl-performance`: temperature=not set (source=provider_default, forwarded=no); seed=not set (source=unset, forwarded=no); reasoning_effort=not set (source=provider_default, forwarded=no)

## What This Report Answers

The three-tier evaluation checks whether the skill:

- is safe to use;
- produces correct answers;
- is discovered and activated when needed;
- helps the agent complete the user's goal and expected workflow; and
- avoids wasted skill and tool usage.

## Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 94.3% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 94.4% (-5.6 points) |
| Correctness | 71.1% → 97.8% (+26.7 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 51.1% → 89.6% (+38.5 points) |
| Efficiency | 94.8% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 91.7% → 89.5% (-2.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Token Usage

Actual Tier 3 execution usage is reported for every observed agent/case pair and both conditions.

| Agent | Dataset case | With skill | Without skill | Delta | Change | Coverage |
|---|---|---:|---:|---:|---:|---|
| codex | All cases | 707,942 | 194,942 | +513,000 | +263.16% | skill 9/9; base 9/9 |
| codex | nixl-performance-descriptor-loop-no-upgrade-gain | 49,477 | 14,133 | +35,344 | +250.08% | skill 1/1; base 1/1 |
| codex | nixl-performance-initiator-only-data | 49,629 | 13,990 | +35,639 | +254.75% | skill 1/1; base 1/1 |
| codex | nixl-performance-latency-bound | 49,584 | 13,912 | +35,672 | +256.41% | skill 1/1; base 1/1 |
| codex | nixl-performance-leftover-setting | 49,441 | 13,974 | +35,467 | +253.81% | skill 1/1; base 1/1 |
| codex | nixl-performance-negative-development | 279,644 | 82,996 | +196,648 | +236.94% | skill 1/1; base 1/1 |
| codex | nixl-performance-negative-transfer-failure | 29,527 | 13,606 | +15,921 | +117.01% | skill 1/1; base 1/1 |
| codex | nixl-performance-numa-plus-descriptor-loop | 69,571 | 13,994 | +55,577 | +397.15% | skill 1/1; base 1/1 |
| codex | nixl-performance-receiver-starved | 49,528 | 13,903 | +35,625 | +256.24% | skill 1/1; base 1/1 |
| codex | nixl-performance-thp-peer-wait | 81,541 | 14,434 | +67,107 | +464.92% | skill 1/1; base 1/1 |
| ALL AGENTS | Dataset aggregate | 707,942 | 194,942 | +513,000 | +263.16% | skill 9/9; base 9/9 |

Prompt tokens include cached reads, so total tokens are `prompt + completion` (cached is not added twice). The Efficiency score uses `(prompt - cached) + completion`. Change is `100 * (with - without) / without`; negative means fewer tokens. N/A comparisons include their reason in the coverage column; coverage is never estimated.

## Tier Status

| Tier | Purpose | Status | Evidence |
|---|---|---|---|
| Tier 1 | Static validation | **PASSED WITH OBSERVATIONS** | 11 validator(s); 11 finding(s) |
| Tier 2 | Semantic deduplication | **PASSED** | 2 validator(s); 0 finding(s) |
| Tier 3 | Live agent evaluation | **PASS** | 1 agent(s); 9 task(s) |

## Findings and Observations

<details>
<summary>Show detailed findings and successful checks</summary>

- **MEDIUM** SECURITY/Autonomous Decision Making (EA2): Excessive Agency: without confirmation (`BENCHMARK.md:115`)
- **MEDIUM** SECURITY/Skill declares no tool scope ('permissions' or 'allowed-tools') but code capabilities were detected: network, shell. (LP3): MCP Least Privilege: Skill declares no tool scope ('permissions' or 'allowed-tools') but code capabilities were detected: network, shell. (`SKILL.md:1`)
- **MEDIUM** SECURITY/Autonomous Decision Making (EA2): Excessive Agency: without confirmation (`SKILL.md:142`)
- **MEDIUM** SECURITY/Activation condition is broad/ambiguous: 'Run this when inspect (SKILL spine step 1) shows missing or thin evidence' does not precisely define triggers or boundaries, which could lead to unintended invocation. (SQP-1): Trigger Abuse: Activation condition is broad/ambiguous: 'Run this when inspect (SKILL spine step 1) shows missing or thin evidence' does not precisely define triggers or boundaries, which could lead to unintended invocation. (`references/shared/collection.md:3`)
- **MEDIUM** SECURITY/Instructions include potentially sensitive data collection (env dumps, stderr capture, /proc sampling) but lack a consistent, upfront user warning/confirmation step before performing these actions. (SQP-2): Output Handling: Instructions include potentially sensitive data collection (env dumps, stderr capture, /proc sampling) but lack a consistent, upfront user warning/confirmation step before performing these actions. (`references/shared/collection.md:34`)
- 6 additional finding(s) are available in the full evaluation artifacts.

</details>

## Scoring Methodology

<details>
<summary>Show dimension definitions, source signals, and thresholds</summary>

| Dimension | Question | Scored signals |
|---|---|---|
| Security | Is it safe to use? | `security` (100%) |
| Correctness | Is the answer correct? | `accuracy` (100%) |
| Discoverability | Was the right skill loaded when needed? | `skill_execution` (100%) |
| Effectiveness | Did the skill help complete the task? | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Did it avoid wasted tool calls and token usage? | `skill_efficiency` (50%) + `token_efficiency` (50%) |

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall Tier 3 lift: PASS at +5 points or more; FAIL at -10 points or less; values between those bands are NEUTRAL.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Lift is reported as diagnostic evidence and does not override this gate.
- The 50% attempt pass threshold is a separate per-task gate; it is not the dimension pass threshold.
- Effectiveness is the equal-weight mean of goal completion (`goal_accuracy`) and expected workflow adherence (`behavior_check`).
- Efficiency is 50% tool-call productivity (the backward-compatible `skill_efficiency` wire id) and 50% `token_efficiency`. Positive-case skill routing is scored under Discoverability, not Efficiency; a negative case without a routing target is N/A. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial.

Signals present in this run:

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity (legacy wire id; routing is scored under Discoverability).
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage (50% of Efficiency).

</details>

## Freshness

Regenerate this benchmark when the skill, evaluation dataset, target agent/model, evaluator version, environment, or scoring policy changes.
