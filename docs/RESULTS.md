# Final results

Scored on 22 December 2026 on the 73 annotated AgentRx traces, using the [frozen protocol](IMPLEMENTATION.md#frozen-protocol) and the [analysis details](IMPLEMENTATION.md#analysis-details-fixed-before-scoring) committed beforehand. Values are percentages with 95% paired task-group bootstrap intervals in brackets. Only the primary comparison is confirmatory.

## Main finding

**A 9B judge with structural features did not come close to the 27B judge.** C2.9B found the exact critical step in 9.6% of traces and D.27B in 30.1%, a difference of -20.5 points [-30.1, -11.3]. On the 66 traces both completed, the difference was -22.7 [-33.3, -12.5]. The 27B found 16 steps the 9B method missed, and the 9B method found one the 27B missed.

The 27B is not reliable either. It missed about 7 in 10 traces.

![Exact-step accuracy by arm](figures/accuracy.png)

<!-- accuracy -->
| Arm | All 73 | Completed traces | Within one step | Answered |
| --- | ---: | ---: | ---: | ---: |
| D: 27B full trace | 30.1 [20.3, 40.0] | 33.3 [23.1, 43.9] | 32.9 [22.7, 43.1] | 66/73 |
| B: 9B full trace | 17.8 [9.6, 26.8] | 17.8 [9.6, 26.8] | 26.0 [16.4, 36.1] | 73/73 |
| B: 4B full trace | 17.8 [9.6, 26.8] | 17.8 [9.6, 26.8] | 26.0 [16.7, 36.0] | 73/73 |
| C1: 9B window | 12.3 [5.5, 20.0] | 12.3 [5.5, 20.0] | 19.2 [10.7, 28.2] | 73/73 |
| C1: 4B window | 17.8 [9.5, 27.1] | 17.8 [9.5, 27.1] | 20.5 [11.7, 30.3] | 73/73 |
| C2: 9B window + features | 9.6 [3.9, 16.7] | 9.6 [3.9, 16.7] | 16.4 [8.5, 25.0] | 73/73 |
| C2: 4B window + features | 5.5 [1.3, 11.0] | 5.5 [1.3, 11.0] | 15.1 [7.2, 23.7] | 73/73 |
| A: features only | 4.1 [0.0, 9.3] | 4.1 [0.0, 9.3] | 15.1 [7.8, 23.3] | 73/73 |
| Position only | 2.7 [0.0, 7.0] | 2.7 [0.0, 7.0] | 12.3 [4.4, 21.1] | 73/73 |
| Always the last step | 13.7 [6.8, 21.4] | 13.7 [6.8, 21.4] | 20.5 [11.8, 29.7] | 73/73 |
| Always the first step | 0.0 [0.0, 0.0] | 0.0 [0.0, 0.0] | 1.4 [0.0, 4.3] | 73/73 |
| Random step (expected) | 4.0 [3.2, 4.9] |  |  |  |
<!-- /accuracy -->

Failures count as misses under "All 73". "Within one step" also covers all 73.

<!-- comparisons -->
| Comparison | Matched traces | Difference | All 73, difference |
| --- | ---: | ---: | ---: |
| C2.9B - D.27B | 66 | -22.7 [-33.3, -12.5] | -20.5 [-30.1, -11.3] |
| C2.4B - D.27B | 66 | -27.3 [-37.9, -17.2] | -24.7 [-34.7, -15.4] |
| C2.4B - C2.9B | 73 | -4.1 [-10.5, +1.4] | -4.1 [-10.5, +1.4] |
| C2.4B - B.9B | 73 | -12.3 [-20.5, -5.3] | -12.3 [-20.5, -5.3] |
| C2.9B - A | 73 | +5.5 [-1.4, +13.0] | +5.5 [-1.4, +13.0] |
| C2.9B - A.position_only | 73 | +6.8 [-1.3, +14.9] | +6.8 [-1.3, +14.9] |
| D.27B - A.position_only | 66 | +30.3 [+18.3, +41.8] | +27.4 [+16.4, +38.4] |
<!-- /comparisons -->

The five-point margin does not apply, because the interval lies entirely below -5.

<!-- domains -->
| Domain | Traces | C2.9B | D.27B | Difference |
| --- | ---: | ---: | ---: | ---: |
| magentic_one | 44 | 11.4 | 22.7 | -11.4 [-23.3, +0.0] |
| tau_retail | 29 | 6.9 | 41.4 | -34.5 [-51.9, -18.8] |
<!-- /domains -->

## What helped and what did not

- **Structural features did not help.** Features alone scored about the same as a random step. With them and the position prior, the 4B window judge scored 5.5% instead of 17.8% and the 9B scored 9.6% instead of 12.3%. These two gaps were not planned comparisons and have no interval.
- **The learned position prior looks harmful here.** Every version without it scored higher. These are descriptive diagnostics on 73 traces, so do not pick a new method from them without fresh data.
- **Going from 4B to 9B did not help** when reading the full trace. Both scored 17.8%.
- **Always choosing the last step scores 13.7%**, above C2.9B. A small judge has to beat that to be useful, and none clearly does.

<!-- diagnostics -->
| Diagnostic | All 73 |
| --- | ---: |
| C1.4B.label_averaged | 19.2 [10.8, 28.4] |
| C1.9B.label_averaged | 12.3 [5.5, 20.0] |
| C2.4B.label_averaged | 5.5 [1.3, 11.1] |
| C2.9B.label_averaged | 12.3 [5.5, 20.0] |
| C2.4B.with_entropy | 4.1 [0.0, 9.1] |
| C2.9B.with_entropy | 9.6 [3.9, 16.7] |
| C2.4B.without_position_prior | 8.2 [2.7, 14.5] |
| C2.9B.without_position_prior | 13.7 [5.8, 22.7] |
| A.without_position_prior | 6.8 [1.4, 12.8] |
<!-- /diagnostics -->

## Where judges fail

Accuracy collapses on long traces and when the critical step is far from the end. On average every judge chose a step later than the annotated one, though for C2.4B the interval includes zero.

By number of candidate steps

<!-- length -->
| Arm | up to 25 | 26 to 44 | 45+ |
| --- | ---: | ---: | ---: |
| A | 1/26 | 1/23 | 1/24 |
| B.4B | 9/26 | 4/23 | 0/24 |
| B.9B | 8/26 | 5/23 | 0/24 |
| C1.4B | 9/26 | 3/23 | 1/24 |
| C1.9B | 5/26 | 2/23 | 2/24 |
| C2.4B | 1/26 | 3/23 | 0/24 |
| C2.9B | 5/26 | 2/23 | 0/24 |
| D.27B | 14/26 | 7/23 | 1/24 |
<!-- /length -->

By steps between the critical step and the end

<!-- distance_to_end -->
| Arm | 0 to 4 | 5 to 14 | 15+ |
| --- | ---: | ---: | ---: |
| A | 0/19 | 2/23 | 1/31 |
| B.4B | 8/19 | 4/23 | 1/31 |
| B.9B | 8/19 | 4/23 | 1/31 |
| C1.4B | 7/19 | 4/23 | 2/31 |
| C1.9B | 6/19 | 0/23 | 3/31 |
| C2.4B | 2/19 | 1/23 | 1/31 |
| C2.9B | 6/19 | 0/23 | 1/31 |
| D.27B | 12/19 | 8/23 | 2/31 |
<!-- /distance_to_end -->

![Exact hits by failure category](figures/category.png)

## Naming the failure type

The 9B named one of ten categories at every chosen step and at the human-marked step. All 365 replies were valid.

<!-- categories -->
| Step named by | Macro-F1 | Right category | Right step and category | Broad label |
| --- | ---: | ---: | ---: | ---: |
| gold step | 0.317 | 35.6 [24.3, 46.8] |  | 38.3 [23.9, 53.1] |
| A | 0.145 | 20.5 [12.0, 30.0] | 0.0 [0.0, 0.0] | 38.3 [25.5, 52.2] |
| B.4B | 0.242 | 32.9 [21.7, 44.6] | 12.3 [5.5, 20.0] | 36.2 [22.0, 51.0] |
| B.9B | 0.214 | 27.4 [16.9, 38.5] | 11.0 [4.3, 18.2] | 31.9 [17.8, 47.7] |
| C1.4B | 0.185 | 23.3 [14.3, 32.9] | 11.0 [4.2, 18.4] | 25.5 [13.0, 39.6] |
| C1.9B | 0.158 | 21.9 [12.7, 31.9] | 6.8 [1.4, 12.9] | 36.2 [22.7, 51.0] |
| C2.4B | 0.203 | 21.9 [12.7, 32.0] | 2.7 [0.0, 6.8] | 42.6 [27.3, 58.7] |
| C2.9B | 0.189 | 20.5 [11.9, 30.1] | 5.5 [1.4, 11.0] | 36.2 [22.9, 51.0] |
| D.27B | 0.251 | 31.5 [20.8, 42.5] | 16.4 [8.7, 24.7] | 34.0 [20.9, 47.8] |
| Always Misinterpretation of Tool Output | 0.051 | 30.1 [18.8, 41.8] |  |  |
<!-- /categories -->

- **Even at the correct step, the 9B named the right category only 35.6% of the time.** Always guessing the most common category scores 30.1%, so the gain is small and the intervals overlap widely. Macro-F1 does improve, from 0.051 to 0.317, because the 9B recognizes several categories instead of one.
- **Finding the step and naming the failure together is rare.** Even with the 27B's steps, both were right in 16.4% of traces. With C2.9B's steps it was 5.5%.
- **Broad labels did not rescue it.** The two broad labels cover 47 traces, and 25 of those are tool or retrieval errors. The 9B matched the broad label at the correct step in 38.3%.

## Stability

<!-- stability -->
| Arm | Reruns | Format | Reword | Reword, changed or lost |
| --- | ---: | ---: | ---: | ---: |
| B.4B | 0.0 | 26.0 [17.8, 34.7] | 54.8 [43.8, 65.7] | 54.8 [43.8, 65.7] |
| C1.4B | 0.0 | 34.2 [22.9, 45.8] | 37.0 [25.0, 48.6] | 37.0 [25.0, 48.6] |
| C2.4B | 0.0 | 24.7 [15.3, 34.2] | 27.4 [17.1, 38.4] | 27.4 [17.1, 38.4] |
| B.9B | 0.0 | 42.5 [31.0, 53.5] | 52.1 [41.6, 62.3] | 52.1 [41.6, 62.3] |
| C1.9B | 0.0 | 30.1 [20.3, 40.8] | 54.8 [43.4, 66.2] | 54.8 [43.4, 66.2] |
| C2.9B | 0.0 | 26.0 [16.0, 36.1] | 30.1 [20.0, 40.6] | 30.1 [20.0, 40.6] |
| D.27B | 0.0 | 7.7 [1.7, 13.6] | 32.1 [20.0, 44.4] | 45.5 [33.8, 57.1] |
<!-- /stability -->

The first two columns count traces answered both times. Reruns never changed an answer, which reflects greedy decoding and is not evidence of robustness. Rewording changed 27% to 55% of the choices, depending on the arm. For the 27B it also truncated 13 replies, so 45.5% of its answers changed or were lost.

Under rewording C2 changes less often than the full-trace small judges, but it is also less accurate. Repeatable is not the same as correct.

![Changed or lost answers by trace length](figures/flips-length.png)

Label swaps are a separate check. Swapping which letter means "invalid" changed about half of all choices, so the binary window scores depend heavily on the letter.

<!-- label_swap -->
| Arm | Steps changed by swapping labels |
| --- | ---: |
| C1.4B | 56.2 [43.7, 68.0] |
| C2.4B | 50.7 [39.4, 62.0] |
| C1.9B | 52.1 [40.8, 63.4] |
| C2.9B | 47.9 [37.0, 59.2] |
<!-- /label_swap -->

## Confidence

<!-- calibration -->
| Arm | Traces | Mean confidence | Accuracy | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| B.4B | 73 | 98.2 | 17.8 | 0.787 | 0.803 |
| B.9B | 73 | 97.3 | 17.8 | 0.778 | 0.795 |
| D.27B | 66 | 94.7 | 33.3 | 0.597 | 0.614 |
| C2.4B | 73 | 12.1 | 5.5 | 0.062 | 0.066 |
| C3.4B | 73 | 8.4 | 5.5 | 0.057 | 0.029 |
| C2.9B | 73 | 12.9 | 9.6 | 0.083 | 0.033 |
| C3.9B | 73 | 10.0 | 9.6 | 0.083 | 0.006 |
| C2.9B.stated | 73 | 97.9 | 9.6 | 0.875 | 0.883 |
<!-- /calibration -->

`C2.9B.stated` is the 9B asked directly how sure it is about the step C2.9B chose. It answered 97.9% on average for steps that were right 9.6% of the time. C2.9B's own probability had far lower squared error, by 0.79 [0.67, 0.89].

Full-trace judges state 95% to 98% confidence and are right 18% to 33% of the time. Calibration lowered C2's ECE, but its effect on squared error was too small to distinguish from zero. C2 and C3 confidence is honest mainly because it is low almost everywhere.

![Confidence against accuracy](figures/reliability.png)

## Cost

<!-- cost -->
| Judge | Traces | Calls | Median s/trace | p90 s/trace | Peak GB |
| --- | ---: | ---: | ---: | ---: | ---: |
| B.4B | 73 | 73 | 5.7 | 27.5 | 7.5 |
| C.4B | 73 | 3,236 | 28.7 | 70.1 | 5.3 |
| B.9B | 73 | 73 | 9.6 | 43.9 | 10.1 |
| C.9B | 73 | 3,236 | 53.9 | 130.8 | 7.6 |
| D.27B | 66 | 66 | 35.9 | 100.6 | 20.5 |
<!-- /cost -->

Times are warm inference on one Apple M6 with 32 GB, without model loading. The 27B row leaves out its seven longest traces. Some 4B passes took nearly twice as long as identical ones, so its times are approximate. Sliding windows save memory but not time, because each step needs its own call. On the 66 traces the 27B completed, the median was 50.9 seconds for 9B windows and 35.9 for the 27B.

![Accuracy against latency](figures/accuracy-latency.png)

## When can you trust an answer? (exploratory)

Stated confidence does not separate right answers from wrong ones, so we looked for a better signal in data we already had. **For the 9B, an answer that survived both the format change and the rewording was far more likely to be right.** These counts cover full-trace answers.

| Judge | Right when stable | Right when not | Gap | Gap adjusted for length |
| --- | ---: | ---: | ---: | ---: |
| 4B | 9/27 | 4/46 | 24.6 [4.7, 45.5] | 16.2 |
| 9B | 11/27 | 2/46 | 36.4 [17.8, 55.7] | 31.9 |
| 27B | 15/34 | 7/32 | 22.2 [0.5, 42.9] | 9.9 |

Short traces are easier and also steadier, so the last column compares traces of similar length. The 9B gap largely remains. More than half of the 27B gap disappears, so its signal is weak.

Agreement between model sizes points the same way. The 9B was right in 13 of 35 traces where the 4B or 27B chose the same step, and in 0 of 38 where neither did.

Three cautions apply. This question was asked after seeing the results. A stable answer from the 9B was still wrong 16 times out of 27. No stable answer was right on traces with 45 or more steps. The next study should fix this rule in advance and test it on new traces. `scripts/analyze_trust.py` reproduces the numbers.

## Should an unstable answer go to the 27B? (exploratory)

A natural use of that signal is a cascade: accept the 9B's answer when it survives both checks, otherwise ask the 27B. We replayed this on the saved answers. **It was slower and less accurate than always asking the 27B.**

| Policy | Exact step, all 73 | Minutes on the 66 traces the 27B completed |
| --- | ---: | ---: |
| 9B only | 13 (17.8%) | 13.4 |
| Always the 27B | 22 (30.1%) | 51.8 |
| 9B, unstable answers go to the 27B | 19 (26.0%) | 69.8 |
| Same, but accepting 27 answers at random | 18.7 expected (25.6%) | 46.4 |
| Same, but accepting the 27 shortest traces | 16 (21.9%) | 43.5 |

The cascade scored 4.1 points below the 27B [-8.8, 0.0] and 0.5 above random acceptance [-3.3, 4.2]. Using the 4B instead gave the same 19 correct answers in 60.4 minutes. Three of the 27 accepted answers are on traces the 27B could not run, so the timing column covers 24. These times already skip the second check when the first one changes the answer.

There are two reasons it fails.

- **The small models added no correct answers of their own.** Whenever the 4B or 9B was right, the 27B was right too. On these traces no rule for choosing between a small model and the 27B could beat the 27B alone.
- **Stability finds easy traces, not cases where the small model is enough.** On the 27 answers the gate accepted, the 9B was right 11 times and the 27B 14 times. The checks also cost time on every trace.

So stability looks more useful for **deciding when to withhold an answer** than for routing to a larger model, for example on a machine that cannot run the 27B. A confirmatory test would need about 130 independent traces to detect 30% against 10% accuracy with 80% power, and more when tasks are related. `scripts/simulate_cascade.py` reproduces the table.

## Why judges miss (exploratory)

These questions were chosen after seeing the results, so the answers are hypotheses to test on new data. `scripts/analyze_errors.py` reproduces them.

**Judges blame the end of the run.** The 27B chose a step that was too late 36 times and too early 8 times. It picked one of the last three steps in 34 of 66 answers, while the annotated step was there in 15 of 73 traces. A likely reason is that the visible failure appears late, while its cause is earlier.

**Some kinds of step are rarely blamed.** In nine of 29 retail traces the annotated step belongs to the user, and the 27B chose a user step once. In ten of 44 Magentic traces it is an orchestrator instruction to another agent, which the 27B never chose.

**One position prior cannot fit both domains.** Counts of the annotated step by tenth of the trace, from start to end

| Domain | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tau_retail | 0 | 2 | 2 | 1 | 1 | 3 | 6 | 6 | 5 | 3 |
| magentic_one | 9 | 3 | 9 | 3 | 3 | 3 | 2 | 1 | 4 | 7 |

Retail errors come late and Magentic errors often come early. The prior was shared across domains, and its learned weight changed sign between folds.

**The ranker improved the average rank but lost the top spot.** With features, the annotated step ranked above 72% of other steps on average for the 9B, against 68% for the window score alone. For the 4B it was 68% against 64%. Exact accuracy still fell. The features carry a weak signal that moves the right step up the list without putting it first. Two of the twelve, malformed arguments and exit status, never varied in this data.

## How this was checked

- **Independent recomputation.** Separate code with its own prior, scaling, optimizer, penalty selection and bootstrap reproduced all 73 choices for C2.9B and for D.27B, the same -20.5 points, and an interval of [-30.0, -11.3]. It shared the data loader and the feature definitions.
- **A different test agrees.** An exact McNemar test on the 17 traces where only one arm was right gives p = 0.0003. It ignores task grouping, so the bootstrap remains the main analysis.
- **No leakage found.** No task group crosses folds, random labels scored near chance, and tests confirm that held-out labels do not affect their own predictions.
- **Complete runs.** All 39,927 judge calls match the frozen plan, with none missing or extra. The 438 later calls match theirs.
- **Models.** On-device tests of the scoring code pass on all three sizes.

These checks show the numbers follow from the data and the method. They cannot show that the result holds for other models, domains or annotators.

## Limits

- There are 73 traces from two domains. Subgroup counts are small.
- Seven long Magentic traces exceed the 27B's frozen prompt limit. They count as misses over all 73.
- One annotation defines each critical step. Agreement between annotators was not measured here.
- All models are 4-bit Qwen3.5 with thinking disabled. Results may differ for other models or settings.
- AgentRx's own pipeline shows judges the simulated-user instruction and this study does not, so the numbers are not directly comparable. The current AgentRx paper describes 170 trajectories, more than the pinned release used here.
- The category pass used only the 9B, as frozen. Some categories have one to five traces, so macro-F1 is noisy.

## Is more data needed?

The rule set before scoring recommends a second dataset if the primary interval is wider than 20 points. It is 18.8 points wide and excludes zero, so the primary question does not need more data. A new dataset would be useful for testing a new hypothesis, such as dropping the position prior.
