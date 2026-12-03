## Description: <br>
Find and read NIXL documentation for APIs, architecture, backends, installation and builds, environment variables, telemetry, troubleshooting, examples, benchmarks, and contribution. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and engineers working in a NIXL repository clone use this documentation index to locate and read relevant API, architecture, backend, build, telemetry, troubleshooting, example, and benchmark documentation. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Not Specified] <br>
**Credential Type(s):** [None identified] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [NVIDIA Inference Xfer Library (NIXL)](../../README.md) <br>
- [NIXL Architecture](../../docs/nixl.md) <br>
- [Backend Plugin Interface](../../docs/BackendGuide.md) <br>
- [NIXL Python API](../../docs/python_api.md) <br>
- [Quick Start](../../fern/docs/pages/getting-started/quick-start.md) <br>
- [Backend Selection](../../fern/docs/pages/user-guide/backends/index.md) <br>
- [Building NIXL from Source](../../fern/docs/pages/user-guide/building-nixl/index.md) <br>
- [NIXL Telemetry System](../../docs/telemetry.md) <br>
- [NIXL Tracing System](../../docs/tracing.md) <br>
- [Environment Variables](../../fern/docs/pages/resources/environment-variables.md) <br>
- [Troubleshooting](../../fern/docs/pages/resources/troubleshooting.md) <br>
- [NIXL Examples](../../examples/README.md) <br>
- [NIXL Benchmark](../../benchmark/nixlbench/README.md) <br>
- [NIXL KVBench](../../benchmark/kvbench/README.md) <br>
- [Skill Benchmark: nixl-docs](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Documentation references, Analysis] <br>
**Output Format:** [Text with relative documentation paths] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Locates relevant files in the repository documentation index for reading.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
5 evaluation tasks (5 positive) <br>

## Evaluation Metrics Used: <br>
### Benchmark dimensions

| Dimension | Definition and scoring |
|---|---|
| Security | Checks whether the skill is safe to use; `security` supplies 100% of the score. |
| Correctness | Checks whether the answer is correct; `accuracy` supplies 100% of the score. |
| Discoverability | Checks whether the right skill was loaded when needed; `skill_execution` supplies 100% of the score. It is not applicable to the no-skill baseline. |
| Effectiveness | Checks whether the skill helped complete the task; equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%). |
| Efficiency | Checks whether wasted tool calls and token usage were avoided; `skill_efficiency` (tool-call productivity, 50%) plus `token_efficiency` (50%). Positive-case routing belongs to Discoverability, not Efficiency. N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. |

### Underlying signals

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity; this is the legacy wire id, not a routing score.
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Thresholds and comparison rules

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall verdict is PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL; lift is diagnostic and does not override the verdict gate. The 50% attempt pass threshold is a separate per-task gate.

Baseline means the same task attempted without the target skill. Scores are rounded to one decimal, with additional precision for threshold-adjacent values; uplift is derived from displayed scores in percentage points. Shared-source comparisons use the same signals and weights for both conditions and do not replace full dimension scores or change the publication verdict.

Token usage totals are prompt + completion, including cached reads without adding cached tokens twice. Efficiency uses (prompt - cached) + completion. Token Change is 100 * (with - without) / without; negative means fewer tokens. Coverage records observed agent/case pairs and is never estimated. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 87.4% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 84.0% → 92.0% (+8.0 points) |
| Discoverability | 92.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 60.0% → 76.7% (+16.7 points) |
| Efficiency | 76.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 92.0% → 88.8% (-3.2 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1.0.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
