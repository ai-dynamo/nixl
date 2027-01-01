## Description: <br>
Diagnose slow but running NIXL transfers, or health-check a running job, from NIXL telemetry. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache-2.0 <br>
## Use Case: <br>
Developers, engineers, and operators use this skill for incident diagnosis and periodic maintenance of running NIXL transfers, using telemetry and host facts to identify fabric, CPU/NUMA, posting, configuration, and startup performance issues. Setup, transfer-path failures, and hangs before the first byte are handed off to nixl-install; host or configuration changes require user confirmation. <br>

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
- [Data collection](references/shared/collection.md) <br>
- [Worked examples](references/shared/examples.md) <br>
- [Measured evidence](references/shared/measured-evidence.md) <br>
- [Report template](references/shared/report-template.md) <br>
- [Host contention](references/solutions/host-contention.md) <br>
- [Rate versus fabric](references/solutions/rate-vs-fabric.md) <br>
- [Settings and posting](references/solutions/settings-posting.md) <br>
- [Startup delay](references/solutions/startup-delay.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Files, Shell commands, Configuration instructions] <br>
**Output Format:** [Markdown diagnostic reports, textual telemetry summaries, timestamped Prometheus capture files, and shell commands] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Reports identify incident or maintenance context, a diagnostic pattern or healthy baseline, median GB/s, transfer and posting times, and a confirming fact; proposed changes require user approval and applied fixes are re-measured at the same size and batch.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
9 evaluation tasks (7 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Measured dimensions

| Dimension | Definition | Scored signals |
|---|---|---|
| Security | Whether the skill is safe to use. | `security` (100%) |
| Correctness | Whether the final answer is correct. | `accuracy` (100%) |
| Discoverability | Whether the right skill was loaded when needed. | `skill_execution` (100%) |
| Effectiveness | Whether the skill helped complete the user's task and expected workflow. | `goal_accuracy` (50%) + `behavior_check` (50%) |
| Efficiency | Whether execution avoided wasted tool calls and token usage. | `skill_efficiency` (50%) + `token_efficiency` (50%) |

### Underlying signals

- `security` (Security): unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): tool-call productivity; this is the legacy wire identifier, and routing is scored under Discoverability rather than Efficiency.
- `accuracy` (Accuracy): final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): whether the user's goal was achieved.
- `behavior_check` (Behavior Check): whether the expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): actual uncached prompt plus completion usage, accounting for 50% of Efficiency.

### Scoring and comparison definitions

- Dimension bands: PASS at 50% or above; NEUTRAL from 40% to below 50%; FAIL below 40%.
- Overall verdict: PASS only when every configured dimension passes for at least one supported agent. Overall Tier 3 lift is diagnostic: PASS at +5 points or more, FAIL at -10 points or less, and NEUTRAL between those bands; lift does not override the verdict gate.
- The 50% attempt pass threshold is a separate per-task gate, not the dimension pass threshold.
- N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Positive-case skill routing is scored under Discoverability; a negative case without a routing target is N/A.
- Baseline means the same task attempted without the target skill. Uplift is the difference between displayed scores in percentage points. Shared-source comparisons use the same signals and weights in both conditions and do not replace full dimension scores or change the publication verdict.
- Token Usage reports observed execution tokens by agent, dataset case, and condition. Total tokens are prompt plus completion, including cached reads without counting cached tokens twice. Efficiency instead uses uncached prompt plus completion. Token delta is with-skill minus without-skill usage; percentage change is 100 times that delta divided by without-skill usage. Coverage records observed attempts and is never estimated. <br>


## Evaluation Results: <br>
> **Publication permitted**

> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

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

## Skill Version(s): <br>
0.1.0 (source: SKILL.md frontmatter metadata.version) <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
