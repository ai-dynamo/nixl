## Description: <br>
Find and read NIXL documentation for APIs, architecture, backends, installation and builds, environment variables, telemetry, troubleshooting, examples, benchmarks, and contribution. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers and engineers working in a NIXL repository clone use this skill to locate and read relevant documentation, API definitions, backend guides, build instructions, examples, and troubleshooting material. <br>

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
- [Environment Variables](../../fern/docs/pages/resources/environment-variables.md) <br>
- [Troubleshooting](../../fern/docs/pages/resources/troubleshooting.md) <br>
- [NIXL Telemetry System](../../docs/telemetry.md) <br>
- [NIXL Examples](../../examples/README.md) <br>
- [NIXL Benchmark](../../benchmark/nixlbench/README.md) <br>


## Skill Output: <br>
**Output Type(s):** [Documentation guidance, Analysis] <br>
**Output Format:** [Text or Markdown identifying relevant repository documentation and explaining its contents] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Documentation paths are relative to the skill directory; the repository root is ../../. Requires a NIXL repository clone.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
5 evaluation tasks (5 positive) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

| Dimension | Definition and scored signals |
|---|---|
| Security | Whether the skill is safe to use; `security` supplies 100% of the dimension. |
| Correctness | Whether the answer is correct; `accuracy` supplies 100% of the dimension. |
| Discoverability | Whether the right skill was loaded when needed; `skill_execution` supplies 100% of the dimension. Discoverability is not applicable to the no-skill baseline because no installed skill exists to discover. |
| Effectiveness | Whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%). |
| Efficiency | Whether the workflow avoided wasted tool calls and token usage; `skill_efficiency` (tool-call productivity, 50%) plus `token_efficiency` (50%). Only Token Efficiency is comparable between conditions in the reported shared-source comparison; the full dimension scores use different evaluator sources. |

### Underlying signals

- `security` (Security): checks unsafe operations, secret leakage, and unauthorized access.
- `accuracy` (Accuracy): checks final-answer correctness against the reference answer.
- `skill_execution` (Skill Execution): checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `goal_accuracy` (Goal Accuracy): checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): checks whether the expected workflow behavior was followed.
- `skill_efficiency` (Tool Productivity): measures tool-call productivity using the legacy wire identifier; positive-case routing is scored under Discoverability, not Efficiency.
- `token_efficiency` (Token Efficiency): measures actual uncached prompt plus completion usage, contributing 50% of Efficiency.

### Scoring and usage definitions

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more and FAIL at -10 points or less; intermediate values are NEUTRAL. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; diagnostic lift does not override that gate. The 50% attempt pass threshold is a separate per-task gate. N/A sources are omitted, remaining weights are renormalized, and the affected dimension is marked partial.

The no-skill baseline attempts the same task without the target skill. Scores are rounded to one decimal except where threshold-adjacent values require additional precision; uplift is the difference between displayed scores in percentage points.

Reported total tokens equal prompt plus completion; prompt includes cached reads, which are not added twice. Efficiency uses `(prompt - cached) + completion`. Token delta is with-skill usage minus without-skill usage; percentage change is `100 * (with - without) / without`, with negative values indicating fewer tokens. Coverage records observed cases and attempts and is never estimated. <br>


## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 87.8% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 92.0% → 92.0% (±0.0 points) |
| Discoverability | 91.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 80.0% → 80.0% (±0.0 points) |
| Efficiency | 76.0% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 91.3% → 88.6% (-2.7 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
1.0.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
