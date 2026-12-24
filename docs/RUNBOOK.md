# Runbook

What each command does, what it should print and what a failure means. Run everything from the repository root. Nothing here downloads files unless it says so. See the [implementation plan](IMPLEMENTATION.md) for the reasons behind each step.

## Quick checks (under a second each)

Run these after any code change. They need no model or dataset.

| Command | Expected output |
| --- | --- |
| `uv run --no-sync pytest -q` | All tests pass and 3 are skipped. The skipped tests load a model. |
| `uv run --no-sync ruff check .` | `All checks passed!` |
| `uv run --no-sync ruff format --check .` | `N files already formatted` |

## 1. Check the cached models

```sh
uv run --no-sync python scripts/check_mlx.py
```

Loads 4B, 9B and 27B one at a time and asks whether 8 is larger than 2. Expect two lines per size, the pinned revision on `Device(gpu, 0)` and then the two label logits with `reply='A'`. An error means a snapshot is missing, Metal is unavailable or a label is not a single token.

## 2. Test the judges on Metal

```sh
TRACEFAULT_METAL=4B uv run --no-sync pytest -q tests/test_metal.py
```

Repeat with `9B` and `27B`, never two at once. Expect `3 passed`. On the M6 this took about 9, 16 and 59 seconds. The tests check that control tokens in trace text are escaped, that label logits agree with the native model and that both judges return valid results on invented traces. They do not check whether the answers are right.

## 3. Download AgentRx (needs approval)

The dataset is gated. The owner must accept its terms on Hugging Face and log in first.

```sh
uvx hf download microsoft/AgentRx --repo-type dataset \
  --revision 88e871fecb58b2d090449f37ec80b8865594e0b5 \
  --local-dir ~/local-data/datasets/tracefault/agentrx
```

Expect four `.jsonl` files, about 5 MB in total. An access error means the terms have not been accepted. Keep these files out of Git.

## 4. Join traces to labels

`tracefault.loaders.manifest.build` joins each trace to its root-cause label and records hashes, step counts, task groups and rejection reasons. It copies no trace text.

| Domain | Usable | Task groups | Rejected |
| --- | ---: | ---: | --- |
| tau_retail | 29 | 24 | none |
| magentic_one | 44 | 41 | 14 `missing_annotation` |

Any other count means the files or the loader changed. Investigate before running a model.

## 5. Measure speed and memory

```sh
uv run --no-sync python scripts/pilot.py 27B \
  --data ~/local-data/datasets/tracefault/agentrx \
  --out ~/local-data/runs/tracefault/metrics/pilot-agentrx.jsonl
```

Runs the full-trace judge on the median, 90th percentile and longest real traces, chosen by length alone. Replace `--data` with `--tokens 2000 8000 32000` to use invented traces. Run one size at a time with other apps closed, because competing work distorts the timings.

Expect one JSON line per trace.

| Field | Meaning |
| --- | --- |
| `prompt_tokens` | Full prompt length. The three real traces are 9,380, 39,883 and 84,716 tokens. |
| `output_tokens` | Reply length, normally 14 to 16 |
| `seconds` | Time to read the prompt and reply, excluding model loading |
| `peak_memory_gb` | Highest MLX memory use during that trace |
| `swap_growth_mb` | System-wide swap change since the script started. Near zero is healthy. |
| `error` | `null`, or a code such as `context_exceeded`, `truncated_output`, `invalid_json` or `unknown_step` |

The model's verdict is deliberately left out so the pilot cannot reveal accuracy before the protocol is frozen.

A line starting with `stop:` is a safety stop, not a crash. The script stops in these cases.

- The next trace is projected to need more than 24 GB.
- A finished trace used more than 24 GB or left swap more than 512 MB higher.
- Swap stays more than 2,048 MB higher for three checks in a row, five seconds apart. This one ends the run mid-trace with exit code 3.

On the M6 the 27B run currently ends with a `stop:` line after the longest trace, with swap about 1.8 GB higher.

Record a safety stop as a feasibility limit for that size. Do not raise the limits just to get a result.

## 6. Try prompts on development traces

```sh
uv run --no-sync python scripts/dev_prompts.py 9B \
  --data ~/local-data/datasets/tracefault/agentrx \
  --out ~/local-data/runs/tracefault/dev/9B.jsonl
```

Uses only the 14 unannotated Magentic traces and four invented retail failures. Expect lines like `9B wrong-count base: 7 of 8, intended 7`, meaning the model chose step 7, the last step is 8 and the planted error is at step 7. `intended None` means the trace has no label. Took about 7 minutes at 4B and 12 at 9B. For 27B add `--skip-windows --max-prompt-tokens 20000`, where `hardware_limit` marks skipped traces.

## 7. Verify the frozen protocol

```sh
uv run --no-sync python scripts/freeze.py --data ~/local-data/datasets/tracefault/agentrx
```

Loads no model. Expect `protocol matches the freeze`, then 73, 73 and 66 full traces within the limits for 4B, 9B and 27B. Any other message means an input, prompt, setting or model file changed. Do not pass `--write`, which replaces the freeze.

## 8. Run the judges (full runs need approval)

```sh
uv run --no-sync python scripts/run_judges.py 9B local_step \
  --data ~/local-data/datasets/tracefault/agentrx \
  --out ~/local-data/runs/tracefault/predictions
```

Without `--execute` this loads no model. Expect `9B local_step base: 3236 calls, 3236 to run`, then a dry-run notice. `full_trace` plans 73 calls. Add `--variant` for `rerun_1`, `rerun_2`, `format`, `reword` or `swap_labels`.

With `--execute` it prints one JSON line per 100 windows or 5 full traces, giving calls done, cached, ran and errors, plus minutes, peak memory and swap growth. It never prints verdicts. Press `Ctrl+C` to pause and repeat the same command to resume. A `stop:` line with exit code 3 is a safety stop. Close other apps and repeat the command once. After a second stop on the same call, the next run records `resource_abort` and moves on.

For the 27B, 7 of the 73 full traces should be recorded as `hardware_limit` errors. That is expected.

To run one variant for every model in order, use the stage script. It keeps the Mac awake, checks the freeze first, logs to `~/local-data/runs/tracefault/logs` and retries after a safety stop. Repeat the command to resume.

```sh
zsh scripts/run_stage.sh base
```

To try the runner safely, replace `--data ...` with `--invented`. Use a separate `--out` folder. Expect 42 local calls or 4 full-trace calls.

## 9. Evaluate the cached results

```sh
uv run --no-sync python scripts/evaluate.py --check \
  --data ~/local-data/datasets/tracefault/agentrx \
  --runs ~/local-data/runs/tracefault/predictions
```

Loads no model and scores nothing. Expect one line per cache, with 365 results for each full-trace file and 19,416 for each sliding-window file. Any missing, extra or mismatched result stops the script.

To score, replace `--check` with `--out ~/local-data/runs/tracefault/evaluation`. This takes about 20 seconds. It writes aggregates to `results.json` and per-trace choices to `predictions.jsonl`. Keep the second file out of Git.

To rebuild the tables in [RESULTS.md](RESULTS.md) and its figures, run

```sh
uv run --no-sync python scripts/report.py ~/local-data/runs/tracefault/evaluation/results.json
```

## 10. Category and stated-confidence passes

```sh
uv run --no-sync python scripts/run_judges.py 9B category \
  --data ~/local-data/datasets/tracefault/agentrx \
  --out ~/local-data/runs/tracefault/predictions \
  --predictions ~/local-data/runs/tracefault/evaluation/predictions.jsonl
```

Run step 9 first, because these passes revisit the steps it chose. Expect `365 calls` for `category`, or `73 calls` for `verbal_confidence`. Add `--execute` to run them, which took about 12 and 2 minutes. Then repeat step 9, which picks up both files and adds them to the results.

## 11. Exploratory error analysis

```sh
uv run --no-sync python scripts/analyze_errors.py \
  --data ~/local-data/datasets/tracefault/agentrx \
  --runs ~/local-data/runs/tracefault/predictions \
  --predictions ~/local-data/runs/tracefault/evaluation/predictions.jsonl
```

Loads no model and prints aggregate JSON after the cache checks. Allow a minute or two. `scripts/analyze_trust.py` takes the same `--data` and `--runs` and reports whether stable or shared answers are more often right. `scripts/simulate_cascade.py` takes the same two options and replays sending unstable small-model answers to the 27B. Expect 19 correct for the 9B gate against 22 for the 27B alone.

## 12. Diagnose one trace

```sh
uv run --no-sync tracefault diagnose examples/wrong_refund.json --model <local model folder>
```

Loads the model once and asks three times, with the base, reformatted and reworded prompts. Expect step 6 from the 4B and 9B, unchanged in both checks. Use `--no-checks` for a single call or `--format json` for machine-readable output. A trace with no usable answer exits with code 1.
