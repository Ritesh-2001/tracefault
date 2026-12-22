# TraceFault implementation plan

**Protocol frozen · 20 December 2026** — Start with the [working example](../README.md). The [study settings](../experiments/configs/study.toml) are frozen. This document defines intended behavior and acceptance tests. See [Week 1 status](#week-1-status) and [Week 2 status](#week-2-status) for what exists today.

## What would count as success?

Can a 4-bit 9B judge with structural evidence locate the first unrecoverable failure about as accurately as a 4-bit 27B full-trace judge, with fewer verdict changes under benign perturbations? Evaluate correctness against human annotations. A stable wrong answer remains wrong.

Keep the original paper idea, *Can a Small Local Judge Reliably Localize Agent Failures?* Name the tested size precisely. Run the pinned Qwen3.5 MLX models one at a time, with 4-bit weights and thinking disabled. Use the same task wording and decoding policy. Verify the rendered prefix and label tokens separately per tokenizer.

### Comparison matrix

- **Primary** — C2.9B versus D.27B, on identical eligible trajectories. All unqualified C2 versus D comparisons below refer to this pair.
- **Secondary** — Compare C2.4B with D.27B, C2.9B and B.9B. Report these as exploratory estimates with paired intervals. Do not select the better small model after seeing test accuracy.
- **Controls** — Fit A once per fold. Run B and C1–C3 at each small size. Compare B.4B, B.9B and D.27B to study scale under the same full-trace protocol. Compare C1 to C2 and C2 to C3 within size. Do not pool the two small judges' calibration data.
- **Cost and stability** — Use the same group splits, perturbations and common three-size cohort for scaling plots. Also report pairwise coverage. Record latency, time per trace, peak memory and flip rate by size. Retain the primary cohort even when a secondary run fails.

| Question | Comparison | Measure |
| --- | --- | --- |
| Is localization competitive? | C2 vs D on identical eligible traces | Paired difference in exact-step accuracy |
| Do structural signals help? | C2 vs C1, with A for context | Exact step and within one step |
| Is the windowed approach useful? | C1 vs B | Accuracy, memory and time per trace |
| Does confidence improve? | C3 vs C2 on the same predictions | Brier score, ECE and reliability curve |
| Is the smaller system more stable? | C2 vs D, also report B | Paired differences in flip rate by variant |

C3 only changes C2's reported confidence. Its step, category and flip rate must equal C2's. Reuse predictions. B and C1 also differ in the judgment task and number of calls. To isolate context alone, optionally score each target with full context using the same binary prompt on a fixed subset.

## Week 1 — Build the data and inference contracts

1. **Data access.** After explicit approval, review the [AgentRx access terms](https://huggingface.co/datasets/microsoft/AgentRx), record revision, license, attribution, checksums and counts by domain. The release holds 73 annotated trajectories, not the 115 first proposed. Treat Who&When as optional pending label and license review.
2. **Loaders.** Add loaders/agentrx.py. Split each record into an observable trajectory and a separate gold record keyed by domain and trajectory ID. Join the root failure ID to the labeled step. Preserve source IDs and define a reversible map to ordered positions. Support non-tool turns, messages, tasks and tool results without fabricating calls. Retain the simple JSON input as a compatible format. Exclude annotation summaries and failure reasons from every judge input.
3. **Validation.** Produce a manifest with input hashes, task groups, lengths, unique joins and documented rejection reasons. Use invented fixtures for duplicate IDs, bad joins, gaps, recovered retries and a final-answer failure. Changing gold labels must leave prompts and feature vectors byte-identical.
4. **Model boundary.** Extend judges/base.py with distinct interfaces for full-trace selection, per-step logits and category prediction. Pass task and applicable constraints alongside observations. Return original IDs and structured errors. Keep judges/mlx.py lazy, local-only and injectable. Use fake judges in CI.
5. **Pilot.** Use the pinned snapshot revisions for weights and tokenizer. Record template hashes and runtime versions. Run scripts/check_mlx.py before the dataset pilot. Run B at 4B and 9B then D at 27B sequentially, batch size one. Count rendered tokens including instructions and output allowance. Test median, long and longest inputs. Log peak memory, elapsed time and any swap pressure. Stop on sustained pressure. No silent truncation. Report full-trace coverage and keep reduced-context runs separate. If D fails, report feasibility limits and retain the small-model comparisons separately.
6. **Freeze.** Before inspecting test accuracy, lock the cohort, grouping, prompts, seeds, eligibility, margin, confidence method and failure handling. Use synthetic or excluded development examples for prompt tuning.

**Exit check** — A fake judge can process a complete fixture and emit an auditable prediction. Record real-data and hardware checks as pending until approved.

### Week 1 status

Updated 20 December 2026. The exit check passes on invented fixtures and the loader works on the real release. The protocol is frozen. See the [runbook](RUNBOOK.md) for commands.

| Item | State |
| --- | --- |
| 1. Data access | Downloaded after approval at revision `88e871fecb58b2d090449f37ec80b8865594e0b5`, licensed CC-BY-4.0. File checksums are in the local manifests. |
| 2. Loader | Implemented in loaders/agentrx.py. All 73 annotated traces join with no step text lost. |
| 3. Validation | Manifest and rejection codes implemented. Prompts and input hashes stay identical when labels change. The same test for feature vectors belongs to Week 2. |
| 4. Model boundary | Full-trace and per-step judges implemented. Category prediction has an interface only. |
| 5. Pilot | Run on invented and real traces. D completes the longest trace only with heavy swapping. |
| 6. Freeze | Done on 20 December 2026, before any held-out prediction was scored |

**Cohort**

| Domain | Annotated | Task groups | Unannotated | Median prompt tokens | Longest |
| --- | ---: | ---: | ---: | ---: | ---: |
| tau_retail | 29 | 24 | 0 | 7,361 | 20,656 |
| magentic_one | 44 | 41 | 14 | 11,315 | 84,716 |

- Step numbers start at one in both domains. Eleven root-cause labels were read beside their steps and matched. Prompts were not changed afterwards.
- The 14 unannotated traces can serve as prompt development examples without touching the test cohort.
- Tasks sharing at least 35% of their words are grouped, including through a third task. The threshold was chosen from task text alone.

**Findings**

- Control strings in trace text, such as `<|im_end|>`, became real control tokens after templating. Prompts now escape them, and the judge returns an error if any remain.
- Native label logits are bfloat16, spaced 0.125 apart between 16 and 32. The scorer applies the same output head in float32 to avoid artificial ties.

**Full-trace pilot on invented traces** (Apple M6, 32 GB, mlx 0.33.0, mlx-lm 0.32.2, one run per cell)

| Size | Prompt tokens | Seconds | Peak memory (GB) | Swap change since start (MB) |
| --- | ---: | ---: | ---: | ---: |
| 4B | 1,384 | 0.9 | 3.7 | -8 |
| 4B | 7,591 | 4.2 | 4.1 | -8 |
| 4B | 31,142 | 20.3 | 5.4 | -8 |
| 9B | 1,384 | 1.7 | 6.3 | 0 |
| 9B | 7,591 | 7.6 | 6.7 | 0 |
| 9B | 31,142 | 34.9 | 7.7 | 0 |
| 27B | 1,384 | 6.2 | 17.3 | -16 |
| 27B | 7,591 | 30.5 | 18.4 | -304 |
| 27B | 31,142 | 136.7 | 20.0 | +454 |

**Full-trace pilot on real traces** (same setup, traces chosen by length alone)

| Size | Input | Prompt tokens | Seconds | Peak memory (GB) | Swap change since start (MB) |
| --- | --- | ---: | ---: | ---: | ---: |
| 4B | median | 9,380 | 5.3 | 4.1 | 0 |
| 4B | p90 | 39,883 | 27.7 | 5.2 | 0 |
| 4B | longest | 84,716 | 82.6 | 6.9 | -16 |
| 9B | median | 9,380 | 9.6 | 6.8 | 0 |
| 9B | p90 | 39,883 | 45.5 | 7.8 | -8 |
| 9B | longest | 84,716 | 118.3 | 9.5 | -8 |
| 27B | median | 9,380 | 35.8 | 18.5 | 0 |
| 27B | p90 | 39,883 | 176.9 | 20.6 | +186 |
| 27B | longest | 84,716 | 443.9 | 23.7 | +1,838 |

These are warm single runs with other apps open and 2 to 3 GB of swap already in use, so treat them as rough. Every reply was valid. B fits comfortably at both small sizes. D handled the 90th percentile trace but exceeded the 512 MB swap limit on the longest one. Repeat that trace with other apps closed before relying on D above about 40,000 tokens.

## Frozen protocol

Frozen on 20 December 2026. The pilot ran three held-out traces for speed and kept no verdicts, so no held-out accuracy had been seen. Settings are in [study.toml](../experiments/configs/study.toml), folds and prompt lengths in [cohort.json](../experiments/configs/cohort.json), and hashes in [protocol.lock.json](../experiments/configs/protocol.lock.json). A test fails if any of them change.

**Inputs**

- Every step except a system prompt can be selected. Original step numbers are kept.
- The retail policy is identical in all 29 traces. It is shared constraints for both full-trace and local judges.
- The task shown to judges is the first user message, which is what the agent received.
- The retail simulated-user instruction is stored apart and used only to group tasks. AgentRx's own pipeline includes it, so results are not directly comparable with theirs.

**Primary analysis**

- C2.9B minus D.27B on exact step, as an estimate with a 95% paired bootstrap interval. Resample task groups within each domain 10,000 times.
- Report three views: traces both arms completed, all 73 with failures as misses, and completion rates.
- The five-point margin is a secondary interpretation. Do not claim equivalence.

**Failures**

| Kind | Codes | Matched cohort | All 73 |
| --- | --- | --- | --- |
| Resource | context_exceeded, hardware_limit, resource_abort | Excluded and counted | Miss |
| Invalid reply | invalid_json, unknown_step, truncated_output | Included as a miss | Miss |

D accepts prompts up to 40,000 tokens, rounded from the 39,883-token trace that ran safely in the pilot. That keeps 66 of 73 traces. All seven exclusions are long Magentic traces, so the matched cohort favours shorter runs and the all-73 view penalizes D. Report both. B accepts up to 90,000 tokens and covers all 73. If swap grows by more than 2,048 MB for three checks in a row, stop the run. After two such attempts, record `resource_abort`.

**Categories**

Both domains map to the ten published AgentRx categories. Planning/query drift covers Instruction/Plan Adherence Failure and Intent-Plan Misalignment. Tool/retrieval error covers Invalid Invocation, Misinterpretation of Tool Output and System Failure. The other five are unmapped. AgentRx has no native category for loops or final-answer errors, so those two labels cannot be scored on this dataset.

**What development runs showed**

Prompts were tried once on the 14 unannotated Magentic traces and four invented retail failures, then frozen unchanged. No task there shares more than 27% of its words with a held-out task.

- All full-trace replies that ran were valid at every size.
- The local prompt has a strong letter bias at 4B. It scored every step invalid in the base label order and 10% of steps in the swapped order. Ranking within a trace cancels a constant bias, but raw verdicts mean nothing. Averaging both orders is a preregistered diagnostic.
- Verbal confidence was 0.95 or 1.0 in every case, so expect poor calibration.

**Estimated workload** from frozen prompt lengths and measured speeds

| Work | 4B | 9B | 27B |
| --- | ---: | ---: | ---: |
| One full-trace pass | 0.3 h | 0.4 h | 0.9 h |
| One sliding-window pass (3,236 windows) | 0.8 h | 1.4 h | none |
| Base run | 1.1 h | 1.8 h | 0.9 h |
| Base run plus all perturbations | 6.3 h | 10.6 h | 4.5 h |

The base run takes about 4 hours and the full study about 21 hours, before category and verbal-confidence calls. The cache should stay under 50 MB because it stores scores and short replies, not trace text. Decide how much of the perturbation workload to run before looking at base accuracy.

**Optional sensitivity analysis**

Rerun C2.9B and D.27B on the 29 retail traces with the simulated-user instruction as the task. Label it privileged information and keep it out of the headline results.

## Week 2 — Implement the comparisons

- **A, structural only.** Keep exact repeats, empty output and exit status. Add schema checks only where schemas exist. Compare canonical tool and argument tokens with earlier calls using maximum Jaccard similarity. Measure stagnation as one minus the fraction of distinct output tokens unseen in previous outputs. Handle empty outputs separately. Use explicit missing indicators for unavailable values. Restrict retrieval scores to traces that supply them. Learn a smoothed relative-position prior from training groups only. Include a position-only diagnostic and rerun without the prior.
- **B and D, full trace.** Use the same task, prompt, allowed IDs and decoding policy. Request one critical step and verbal confidence in that exact choice. Validate against available IDs. Count invalid selections as misses and report their frequency. Never use gold labels to repair output.
- **C1, local judge.** Include the task, constraints and clipped previous/current/next observations. Ask whether the target step is invalid. Test that each label adds one distinct token to the exact rendered prefix without changing prefix tokenization. Reject incompatible labels. Normalize the two logits conditionally. Rank by invalid logit minus valid logit. Break ties by earliest position and record ties. A local error need not be the root cause.
- **C2, combined ranking.** Standardize features within training folds. Add the log odds to the structural vector. Fit regularized linear weights by minimizing negative log probability of the gold step under a softmax across each trajectory. Each trace contributes one loss. Use the same fitting procedure for A. Test binary entropy in bits as a separate feature. Keep the original entropy-weighted formula as an optional control.
- **C3, confidence only.** Collect inner out-of-fold C2 top-step probabilities and correctness. Fit a regularized sigmoid to the clipped logit of that probability. Apply to outer-test predictions without reranking. Compare with raw probability and a verbal assessment of the identical selected step. Report insufficient calibration data if only one outcome class exists.

**Exit check** — Unit tests cover boundary windows, swapped label order, extreme logits, normalization, ties and invariant C2/C3 choices. Verify no overlap of parent tasks between training and evaluation.

### Week 2 status

Updated 20 December 2026. All code below is tested on invented data. Nothing has been fitted to or run on the held-out cohort.

| Item | State |
| --- | --- |
| A | features/steps.py computes the 12 observable features and scoring/ranking.py fits them with the position prior. Position-only and no-prior diagnostics are included. |
| B and D | Implemented in judges/mlx.py. Waiting for approval to run. |
| C1 | Highest log odds, earliest step on ties, ties recorded. Waiting for approval to run. |
| C2 | Features plus log odds in the same ranker, with entropy and label-averaged diagnostics |
| C3 | Sigmoid fitted on inner out-of-fold C2 predictions. It only adds a confidence to C2's choice. |
| Runner | judges/batch.py caches every call, resumes after interruption and applies the frozen limits |

Tests confirm that changing a held-out label or trace never changes other predictions it should not reach, that groups stay within one fold and that a trace never informs its own position prior.

Two limits of the data affect A. Magentic traces log no structured tool calls, so the call features are missing there and only text similarity and stagnation apply. Neither domain records exit status, so `nonzero_status` is always zero.

Greedy decoding is close to deterministic, so `rerun_1` and `rerun_2` may show few or no flips. Report that as a property of the setup, not as evidence of robustness.

## Week 3 — Run and evaluate

1. Use five grouped outer folds where group counts permit. Keep related tasks, variants and injected failures together. Fit transformations, priors, tuning and calibration inside training groups. Save split IDs and one held-out prediction per arm and trace. Never treat variants as extra independent samples.
2. Compare the baseline with two fresh reruns, a formatting change, a paraphrase and a binary label swap. Apply swaps only where binary labels exist. Compare systems on shared perturbations only. Record decoding parameters. Bypass prediction caches for reruns. Report changed selections and invalid replies separately. Use a G-coefficient only after defining a meaningful outcome and variance components. Raw step IDs across unrelated traces are unsuitable.
3. For each selected step, run the same separate classifier with the dataset's allowed categories. Report native macro-F1 with the gold step and with the predicted step, plus joint step-and-category correctness. Publish a reviewed mapping to planning/query drift, tool/retrieval error, loop and final-answer error. Record unmapped labels.
4. Calculate exact step and within one ordered position. Break down by length, distance to final step, domain and gold category. Compare predicted and gold relative positions to measure bias. Include sample counts. Use paired group bootstrap intervals. For a prespecified margin m, claim non-inferiority only if the lower confidence bound for C2 minus D exceeds −m. The margin is five percentage points and is a secondary interpretation. A wide interval can leave the question unresolved.
5. Compare mean squared confidence error and ECE using five fixed equal-width bins with counts. Record coverage for missing confidence. Report end-to-end time, calls, input tokens and peak memory, separating cold load, warm inference and cached runs.
6. Cache logits and predictions locally using input hash, model revision, tokenizer, prompt, decoding parameters, window, seed, label order and variant. Include fold and fitted artifact hash for learned outputs. Save incremental results so interrupted runs resume without double counting.

### Analysis details fixed before scoring

Written on 22 December 2026, after all inference and before any held-out accuracy was computed. Completion and error counts were already known, including 13 truncated 27B replies under `reword` and one extra size failure under `format`. These points fill gaps in the frozen protocol and change none of its settings.

- **Intervals.** Percentile bootstrap, 10,000 resamples, seed 42. Task groups are drawn with replacement within each domain. The primary comparison is the only confirmatory one. Everything else is descriptive, with no correction for multiple comparisons.
- **Simple baselines.** Random candidate (expected value), first step, last step, and the preregistered position-only ranker. The last is learned within training folds.
- **Reading the margin.** Two arms that both guess will look close. Mention the five-point margin only if C2.9B and D.27B each beat the position-only ranker in their estimates.
- **C2 stability.** Apply the ranker fitted on base scores to the perturbed scores of its held-out fold. Nothing is refitted, so a change comes from the judge alone.
- **Lost answers.** Report the share of steps that changed among traces answered both times. Report separately the share that changed or were lost, so truncated replies are not hidden.
- **Label swaps** apply only to C1 and C2 and are reported apart from the four shared perturbations.
- **Subgroups.** Length uses thirds of the cohort's candidate counts (up to 25, 26 to 44, 45 or more). Distance to the end uses 0 to 4, 5 to 14 and 15 or more steps. Show counts without intervals.
- **Speed.** Warm inference seconds stored with each call, excluding model loading. Some 4B passes took nearly twice as long as identical ones, so treat its timing as approximate.
- **More data.** If the 95% interval for the primary difference over all 73 traces is wider than 20 points, recommend a second dataset. The rule depends on precision, not on which arm wins. A second dataset would be a separate study with its own freeze, never pooled into these results, and these results are reported either way.

**Category and stated-confidence passes.** Added on 22 December 2026, after step accuracy was seen and before either pass ran. Prompts, categories and the 9B judge were frozen in Week 1.

- The 9B names a category for every distinct step chosen by a main arm, and for the gold step. It is not told who chose the step.
- Macro-F1 averages over the native categories present in the annotations. Failed or missing answers are misses. It is a point estimate without an interval.
- Joint credit needs the exact step and the native category. The broad-label score covers only traces whose gold category has a broad label. Always guessing the most common category is the baseline.
- The 9B states its confidence in C2.9B's chosen step. Compare squared error with C2.9B's raw probability and C3.9B's calibrated one, for the same steps. All of this is descriptive.

**Exit check** — Reproduce tables from cached predictions without inference. Test a known synthetic loop, distractor and bad rewrite. Confirm the injected fault is unrecoverable before treating it as gold. Keep these checks outside headline results.

### Week 3 status

Updated 22 December 2026. The cache was validated, the evaluation code was committed, and only then was accuracy computed. Results are in [RESULTS.md](RESULTS.md). Before that, the script ran on random labels and every arm scored near chance. Afterwards, a ranker given only the window score matched C1 on all 73 traces at both sizes, and no judge showed a step-number offset. The category pass (365 calls) and the stated-confidence pass (73 calls) then ran on the 9B without failures, and rescoring left every earlier number unchanged. Week 3 is complete.

## Week 4 — Ship the evidence

The study is now presented as research on how reliable local judges are, because the evidence does not support an automated root-cause detector. The original hypothesis and its rejection stay in the headline.

| Item | State |
| --- | --- |
| README | Leads with the result, then the method, limits and related work |
| Figures | Five, built from aggregates by `scripts/report.py` |
| Error analysis | Exploratory section in RESULTS.md, from `scripts/analyze_errors.py` |
| CLI | `audit` and `diagnose`. Batch input, AgentRx and LangGraph adapters were dropped, since the main method did not work well enough to package. |
| Privacy | Tracked files and history were scanned for personal paths, emails, tokens and trace text |
| License | MIT, chosen by the owner on 22 December 2026 |

**Later, on fresh data only.** The leading question is whether an answer that survives a rewording is more likely to be right. It came from the scored traces, so fix the rule in advance and control for trace length. Other options are a domain-specific or absent position prior, dependency-guided search, or narrowing the trace in stages. Do not tune any of these on the 73 traces already scored. A newer AgentRx release or Who&When could supply the data, after checks for access, license, labels and overlap.
