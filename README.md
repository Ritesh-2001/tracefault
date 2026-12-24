# TraceFault

**When can you trust a local LLM to find the step that broke an AI agent run?**

TraceFault is a benchmark study of accuracy, stability and overconfidence. It asks Qwen3.5 models at 4B, 9B and 27B to find the first unrecoverable step in 73 human-annotated failures from [Microsoft AgentRx](https://huggingface.co/datasets/microsoft/AgentRx). Everything ran offline on one 32 GB Mac.

## What we found

We expected a 9B model reading short windows, helped by structural features, to come close to a 27B model reading the full trace. **It did not.**

![Exact-step accuracy by method](docs/figures/accuracy.png)

| Question | Answer |
| --- | --- |
| Can the 9B method match the 27B? | No. It found the exact step in 9.6% of traces against 30.1%, a difference of -20.5 points (95% interval -30.1 to -11.3). |
| Does it beat a simple rule? | No sign of it. Always blaming the last step scores 13.7%. |
| Is the 27B reliable? | No. It missed about 7 in 10 traces, and found 1 of the 24 longest, seven of which exceeded its size limit. |
| Do answers survive rewording? | Often not. Rewording the prompt changed 27% to 55% of answers, depending on the method. |
| Do models know when they are wrong? | No. Full-trace judges stated 95% to 98% confidence and were right 18% to 33% of the time. |
| Is there a better sign to trust? | Perhaps. When the 9B's answer survived two prompt changes it was right in 11 of 27 traces, against 2 of 46 when it did not. This needs a test on new data. |
| Can that sign save 27B calls? | Not here. Sending only unstable 9B answers to the 27B was slower and less accurate than always using the 27B. |

The first row is the confirmatory result. The rest are descriptive. See the [full results](docs/RESULTS.md).

## Why you can trust the numbers

- **The rules came first.** Prompts, folds, limits and the main comparison were frozen and hashed before scoring. Tests fail if they change.
- **All planned runs finished before accuracy was computed**, about 40,000 model calls including every rerun and prompt change.
- **Fair evaluation.** Similar tasks stay in the same fold, all fitting happens inside training folds, and intervals resample task groups.
- **Failures count.** Traces too long for the 27B and truncated replies are reported, not dropped.
- **Checks for bugs.** Separately written code reproduced every choice in the main comparison, and random labels scored near chance.

The main limits are 73 traces from two domains, one model family and one annotation per trace.

## How it works

| Arm | What it reads |
| --- | --- |
| A | Structural features only, such as repeated calls and stagnation |
| B | The full trace, at 4B and 9B |
| C1 | Three steps at a time, scoring how likely the middle one is wrong |
| C2 | C1 plus the features in a small trained ranker. **The 9B version is the main method.** |
| C3 | The same choice as C2 with calibrated confidence |
| D | The full trace at 27B, as the reference |

The [implementation plan](docs/IMPLEMENTATION.md) has the frozen protocol. The [runbook](docs/RUNBOOK.md) lists every command and its expected output.

## Try it

With uv and Python 3.12, check a trace for structural signals without a model.

```sh
uv sync --locked
uv run tracefault audit examples/retry.json --format markdown
```

With the MLX extra and a local model folder, ask which step broke a run and whether the answer holds up.

```sh
uv sync --locked --extra mlx
uv run --no-sync tracefault diagnose examples/wrong_refund.json --model <local model folder>
```

```text
**Suspected step 6** (assistant), 6 of 9 in order

- Stability: unchanged in 2 of 2 completed checks
- Stated confidence: 100%, not calibrated
```

That example is short, invented and easy. On real traces, treat the answer as a lead to inspect. The report leaves out trace text and never downloads a model.

## Related work

- [AgentRx](https://arxiv.org/abs/2602.02475) provides the annotated failures and a constraint-based diagnosis method. Its judges see more information than ours, so the numbers are not directly comparable.
- [Who&When](https://arxiv.org/abs/2505.00212) introduced step-level failure attribution for multi-agent systems. Its best method found the exact step 14.2% of the time.
- [MASPrism](https://arxiv.org/abs/2605.07509) attributes failures using a 0.6B model's internal signals, without generating text. It reports strong results, so our finding applies to the methods tested here and not to small models in general.
- [FALAT](https://arxiv.org/abs/2606.00765) traces dependencies between steps and argues that steps should not be judged independently.
- [Who&When Pro](https://arxiv.org/abs/2607.09996) offers 12,326 traces with injected failures, a possible source of new test data.
- [When Should the Judge Be Asked?](https://arxiv.org/abs/2612.08485) uses a rule score to decide when to call an LLM judge. Our cascade check uses the judge's own stability instead.
- [Consistency Is Not Correction](https://arxiv.org/abs/2611.21651) shows that a signal can rank answers well without improving outcomes. Our cascade result fits that pattern.

TraceFault's focus is measuring accuracy, verdict stability and confidence together under a protocol fixed in advance. We have not done a systematic review and make no claim to be first.

## Development

The core runs without MLX. The following environment adds research packages and native MLX-LM on Apple Silicon. No setup command here fetches weights or benchmarks.

```sh
uv sync --locked --extra mlx --extra research
uv run --no-sync pytest -q
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
```

The optional `synthetic` extra adds LangGraph. Use `uv run --no-sync` after syncing extras to keep that environment unchanged. See [AGENTS.md](AGENTS.md) for the experiment protocol and [study.toml](experiments/configs/study.toml) for the frozen settings.

### Optional model download (about 25 GB)

Preview the pinned revisions with `uv run --no-sync python scripts/setup_models.py`. To download and test each model sequentially, explicitly add `--download`. Add `--size 4B`, `--size 9B` or `--size 27B` to select just one. Uses HF_HOME or ~/local-data/huggingface by default. Completed files are reused.

### Offline model check

With the pinned snapshots in the shared Hugging Face cache and the MLX extra installed, run the following from the project root. Set `HF_HOME` to the shared cache root if needed.

```sh
uv run --no-sync python scripts/check_mlx.py
```

The script starts one process per size and checks Metal, next-token scores and short generation. Pass a single size such as `4B` to test just that model. This is a smoke test, not a long-context benchmark.

### Judge tests and memory pilot

Tests that load a model are skipped by default. Enable them for one cached size at a time.

```sh
TRACEFAULT_METAL=4B uv run --no-sync pytest -q tests/test_metal.py
uv run --no-sync python scripts/pilot.py 4B --tokens 2000 8000 32000
```

The pilot measures speed and memory, not accuracy. The [runbook](docs/RUNBOOK.md) explains each command and its expected output. See also the [measurements](docs/IMPLEMENTATION.md#week-1-status).

## License and data

The code is available under the [MIT License](LICENSE). AgentRx is licensed CC-BY-4.0. This repository contains trace IDs, hashes and aggregate results, but no benchmark trace text. Test fixtures and examples are invented. Model licenses apply separately.
