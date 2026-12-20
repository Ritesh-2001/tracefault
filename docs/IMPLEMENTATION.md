# TraceFault implementation plan

**Design draft · 19 December 2026** — Start with the [working example](../README.md). The [study settings](../experiments/configs/study.toml) are a draft. This document defines intended behavior and acceptance tests. See [Week 1 status](#week-1-status) for what exists today.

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

Updated 20 December 2026. The exit check passes on invented fixtures and the loader works on the real release. Only the freeze remains. See the [runbook](RUNBOOK.md) for commands.

| Item | State |
| --- | --- |
| 1. Data access | Downloaded after approval at revision `88e871fecb58b2d090449f37ec80b8865594e0b5`, licensed CC-BY-4.0. File checksums are in the local manifests. |
| 2. Loader | Implemented in loaders/agentrx.py. All 73 annotated traces join with no step text lost. |
| 3. Validation | Manifest and rejection codes implemented. Prompts and input hashes stay identical when labels change. The same test for feature vectors belongs to Week 2. |
| 4. Model boundary | Full-trace and per-step judges implemented. Category prediction has an interface only. |
| 5. Pilot | Run on invented and real traces. D completes the longest trace only with heavy swapping. |
| 6. Freeze | Not started. Prompts are drafts. |

**Cohort**

| Domain | Annotated | Task groups | Unannotated | Median prompt tokens | Longest |
| --- | ---: | ---: | ---: | ---: | ---: |
| tau_retail | 29 | 24 | 0 | 7,361 | 20,656 |
| magentic_one | 44 | 41 | 14 | 11,315 | 84,716 |

- Step numbers start at one in both domains. Eleven root-cause labels were read beside their steps and matched. Prompts were not changed afterwards.
- The 14 unannotated traces can serve as prompt development examples without touching the test cohort.
- Tasks sharing at least 35% of their words are grouped, including through a third task. The threshold was chosen from task text alone.

**Decide before the freeze**

- Revisit the five-point margin. With 73 traces the paired interval may be too wide to settle it.
- Set which steps can be selected. Some retail failures are attributed to the user, so excluding user steps would make those labels unreachable.
- Decide whether judges should see the retail simulated-user instruction, which the loader uses as the task. The agent may never have seen it.
- Retail policy text arrives as a system step. The separate constraints field stays empty for now.
- Reconcile category names that differ between domains, such as "Instruction Adherence Failure" and "Instruction/Plan Adherence Failure".
- Set the policy for D on the longest traces. Eleven traces exceed 31,142 tokens.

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

## Week 2 — Implement the comparisons

- **A, structural only.** Keep exact repeats, empty output and exit status. Add schema checks only where schemas exist. Compare canonical tool and argument tokens with earlier calls using maximum Jaccard similarity. Measure stagnation as one minus the fraction of distinct output tokens unseen in previous outputs. Handle empty outputs separately. Use explicit missing indicators for unavailable values. Restrict retrieval scores to traces that supply them. Learn a smoothed relative-position prior from training groups only. Include a position-only diagnostic and rerun without the prior.
- **B and D, full trace.** Use the same task, prompt, allowed IDs and decoding policy. Request one critical step and verbal confidence in that exact choice. Validate against available IDs. Count invalid selections as misses and report their frequency. Never use gold labels to repair output.
- **C1, local judge.** Include the task, constraints and clipped previous/current/next observations. Ask whether the target step is invalid. Test that each label adds one distinct token to the exact rendered prefix without changing prefix tokenization. Reject incompatible labels. Normalize the two logits conditionally. Rank by invalid logit minus valid logit. Break ties by earliest position and record ties. A local error need not be the root cause.
- **C2, combined ranking.** Standardize features within training folds. Add the log odds to the structural vector. Fit regularized linear weights by minimizing negative log probability of the gold step under a softmax across each trajectory. Each trace contributes one loss. Use the same fitting procedure for A. Test binary entropy in bits as a separate feature. Keep the original entropy-weighted formula as an optional control.
- **C3, confidence only.** Collect inner out-of-fold C2 top-step probabilities and correctness. Fit a regularized sigmoid to the clipped logit of that probability. Apply to outer-test predictions without reranking. Compare with raw probability and a verbal assessment of the identical selected step. Report insufficient calibration data if only one outcome class exists.

**Exit check** — Unit tests cover boundary windows, swapped label order, extreme logits, normalization, ties and invariant C2/C3 choices. Verify no overlap of parent tasks between training and evaluation.

## Week 3 — Run and evaluate

1. Use five grouped outer folds where group counts permit. Keep related tasks, variants and injected failures together. Fit transformations, priors, tuning and calibration inside training groups. Save split IDs and one held-out prediction per arm and trace. Never treat variants as extra independent samples.
2. Compare the baseline with two fresh reruns, a formatting change, a paraphrase and a binary label swap. Apply swaps only where binary labels exist. Compare systems on shared perturbations only. Record decoding parameters. Bypass prediction caches for reruns. Report changed selections and invalid replies separately. Use a G-coefficient only after defining a meaningful outcome and variance components. Raw step IDs across unrelated traces are unsuitable.
3. For each selected step, run the same separate classifier with the dataset's allowed categories. Report native macro-F1 with the gold step and with the predicted step, plus joint step-and-category correctness. Publish a reviewed mapping to planning/query drift, tool/retrieval error, loop and final-answer error. Record unmapped labels.
4. Calculate exact step and within one ordered position. Break down by length, distance to final step, domain and gold category. Compare predicted and gold relative positions to measure bias. Include sample counts. Use paired group bootstrap intervals. For a prespecified margin m, claim non-inferiority only if the lower confidence bound for C2 minus D exceeds −m. Five percentage points is provisional. A wide interval can leave the question unresolved.
5. Compare mean squared confidence error and ECE using five fixed equal-width bins with counts. Record coverage for missing confidence. Report end-to-end time, calls, input tokens and peak memory, separating cold load, warm inference and cached runs.
6. Cache logits and predictions locally using input hash, model revision, tokenizer, prompt, decoding parameters, window, seed, label order and variant. Include fold and fitted artifact hash for learned outputs. Save incremental results so interrupted runs resume without double counting.

**Exit check** — Reproduce tables from cached predictions without inference. Test a known synthetic loop, distractor and bad rewrite. Confirm the injected fault is unrecoverable before treating it as gold. Keep these checks outside headline results.

## Week 4 — Ship the evidence

- Preserve today's offline audit. Extend the API and CLI to support normalized batches, AgentRx and optional LangGraph adapters. Require explicit local model paths for inference. Include predicted original step, ordered position, category, calibrated confidence, evidence, coverage, errors and run ID in JSON and Markdown. For each verdict report agreement counts per variant type, missing checks and changed step IDs. Mark stability unmeasured if no checks ran.
- Generate four figures from held-out results under docs/figures. Plot accuracy versus latency, flips versus length, accuracy by category and confidence reliability.
- Expand README with methods, related work including AgentRx, reproduction commands, negative results, limitations and a concise results table. Publish no raw traces or identifying content. Verify core-only install, optional MLX integration, lint, tests and wheel build. Review license and release authorization separately.
- If time is short, defer extra datasets, the AgentRx pipeline reproduction, LangGraph generation and workshop paper. Keep the matched comparison, uncertainty estimates and coverage report.
