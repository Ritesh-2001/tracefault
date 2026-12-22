# TraceFault

**Can a small local language model identify the first unrecoverable step in a failed agent run? How often does its verdict change?**

TraceFault is a research tool for root-cause localization with small language models (SLMs). The planned study combines structural checks with local Qwen3.5 judges at 4B and 9B. A 27B judge reads the full trace for comparison. The goal is to report each predicted step alongside its stability under reruns and small changes to the prompt or trace format.

**Current status** — The offline prototype checks normalized tool calls for exact repetition, nonzero exit status and blank output. It produces JSON and Markdown. The library also has an AgentRx loader, a full-trace judge and a per-step label scorer for local MLX models. The loader joins all 73 annotated traces in the pinned AgentRx release. The [protocol](docs/IMPLEMENTATION.md#frozen-protocol) is frozen, with hashes that tests check. All planned inference is complete and scored.

**Result** — No, not with this method. The 9B window judge with structural features found the exact step in 9.6% of traces, against 30.1% for the 27B full-trace judge, a difference of -20.5 points (95% interval -30.1 to -11.3). Always choosing the last step scores 13.7%. Rewording the prompt changed 27% to 55% of choices, depending on the arm. Even at the human-marked step, the 9B named the right failure category in 35.6% of traces. See the [results](docs/RESULTS.md).

## Where TraceFault fits

[AgentEvals](https://github.com/langchain-ai/agentevals) evaluates trajectories, [DeepEval](https://deepeval.com/docs/getting-started-agents) can evaluate individual components and [Ragas](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/agents/) measures tool-call accuracy. [AgentRx](https://www.microsoft.com/en-us/research/blog/systematic-debugging-for-ai-agents-introducing-the-agentrx-framework/) is the closest research comparison because it explicitly localizes critical failures.

TraceFault studies whether a small local judge can distinguish a recoverable mistake from the step that derailed the run. For example, a planned report might say “Step 6, unchanged in 3 of 4 checks.” Agreement measures repeatability. A consistent verdict can still be wrong. When no checks have run, the report should say “stability unmeasured.”

## Try it on a two-step retry

From the repository root with uv and Python 3.12 available, run

```sh
uv sync --locked
uv run tracefault audit examples/retry.json
uv run tracefault audit examples/retry.json --format markdown
```

| Step | Signals |
| ---: | --- |
| 1 | nonzero_status, empty_output |
| 2 | repeated_call |

The second call repeats the first query and succeeds. The retry is a useful debugging clue, but blaming it would be a mistake. Real trajectories can also contain early mistakes that the agent recovers from.

The same audit works from Python.

```python
from pathlib import Path
from tracefault import Trace, audit

trace = Trace.model_validate_json(Path("examples/retry.json").read_bytes())
report = audit(trace)
print(report.model_dump_json(indent=2))
```

Each file holds one trajectory with a string `trajectory_id` and a nonempty `steps` list. Each step has a positive, increasing `number`, a `tool` name, an `arguments` object, a string `output` and an optional integer `status`. Repeated calls match by tool and arguments, ignoring object key order. The report omits raw arguments and outputs.

## Research plan

How small can the judge be? Compare [Qwen3.5-9B](https://huggingface.co/mlx-community/Qwen3.5-9B-4bit) against [Qwen3.5-27B](https://huggingface.co/mlx-community/Qwen3.5-27B-4bit) first. Then test whether [Qwen3.5-4B](https://huggingface.co/mlx-community/Qwen3.5-4B-4bit) can approach the same accuracy at lower latency and memory cost. The middle size helps distinguish a benefit of extra capacity from a benefit of structural evidence.

See the [implementation plan](docs/IMPLEMENTATION.md) for the detailed protocol, tests and weekly milestones.

The main endpoint is the exact critical step. A second pass will classify the predicted step using the source dataset's categories. The study also asks how often small formatting or wording changes alter a verdict.

| Arm | Evidence and decision |
| --- | --- |
| A | Structural features only |
| B | 4B and 9B independently reading the full trace |
| C1 | Each small judge reading the previous, current and next steps |
| C2 | C1 plus structural features |
| C3 | C2 with calibrated confidence and identical step choices |
| D | 27B judge reading the full trace |

Use 4-bit MLX models with thinking disabled for all three sizes. Fit A once per fold. Fit C2 and C3 separately for each small size. D is a comparison point. Human annotations determine correctness. Calibration can change confidence without changing rankings, so measure both.

### Four-week roadmap

1. **Inputs and feasibility.** Check access, attribution and trace-to-label alignment for [Microsoft AgentRx](https://huggingface.co/datasets/microsoft/AgentRx). Count usable traces and profile token lengths. Validate label tokens and logits. Pilot B and test D on the longest trace before launching full runs.
2. **Localization.** Add fuzzy repetition, schema validation, stagnation and a training-only position prior. Fit A and C1–C3 with grouped folds. Cache raw model outputs so scoring experiments can reuse inference.
3. **Evaluation.** Run D sequentially on the same eligible traces. Measure position bias, stability and calibration. Classify failures in a separate pass. Record latency and peak memory.
4. **Release preparation.** Review errors, publishable examples and limitations. Produce a reproducible CLI walkthrough, JSON and Markdown reports, and four plots covering accuracy versus latency, flips by trace length, accuracy by category and confidence reliability.

Optional extensions include Who&When after license and label review, synthetic LangGraph traces with injected failures and an AgentRx pipeline comparison. Keep synthetic results separate from the primary study.

### Evaluation decisions

- Keep each trajectory and all its variants together across five outer folds. Tune within training folds. Report held-out Step@1, Step@±1, category macro-F1 and paired bootstrap intervals by trajectory.
- Report C2 at 9B minus D at 27B as an effect estimate with a 95% paired task-group bootstrap interval. The five-point margin is a secondary reading, and 73 traces may not settle it. Never describe an inconclusive result as equivalence.
- Report accuracy on traces both arms completed, accuracy over all 73 with failures counted as misses, and completion rates. Keep resource failures separate from invalid replies.
- Compare confidence in the selected step with exact correctness using ECE and reliability plots. Compare verbalized confidence and calibrated probabilities for the same target.
- Test four shared variants per trajectory plus a label swap for binary judges. Report flip rates separately for reruns and changed prompts. Use a generalizability coefficient only with a justified variance model for a defined outcome.
- Break down errors by trace length, relative position and distance from the final step. Record coverage and exclusions. Keep a separate analysis for truncated inputs.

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

## Distribution

Local development only. A code license must be chosen before public release. Dataset and model licenses apply separately.
