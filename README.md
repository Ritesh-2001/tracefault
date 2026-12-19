# TraceFault

**Can a small local language model identify the first unrecoverable step in a failed agent run? How often does its verdict change?**

TraceFault is a research tool for root-cause localization with small language models (SLMs). The planned study pairs a local 7B judge with structural checks. A 32B judge serves as a reference. The goal is to report each predicted step alongside its stability under reruns and small changes to the prompt or trace format.

**Current status** — The offline prototype checks normalized tool calls for exact repetition, nonzero exit status and blank output. It produces JSON and Markdown. Window selection and binary log odds have unit tests. Model inference, benchmark adapters, learned rankings and category predictions are planned. There are no benchmark results yet.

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

The planned MLX pair is [Qwen2.5-7B-Instruct 4-bit](https://huggingface.co/mlx-community/Qwen2.5-7B-Instruct-4bit) and [Qwen2.5-32B-Instruct 4-bit](https://huggingface.co/mlx-community/Qwen2.5-32B-Instruct-4bit). Shared model family and quantization reduce differences between the judges. Run one at a time. The 7B model is the SLM under study.

See the [implementation plan](docs/IMPLEMENTATION.md) for the detailed protocol, tests and weekly milestones.

The main endpoint is the exact critical step. A second pass will classify the predicted step using the source dataset's categories. The study also asks how often small formatting or wording changes alter a verdict.

| Arm | Evidence and decision |
| --- | --- |
| A | Structural features only |
| B | Qwen2.5-7B-Instruct reading the full trace |
| C1 | Same 7B judge reading the previous, current and next steps |
| C2 | C1 plus structural features |
| C3 | C2 with calibrated confidence and identical step choices |
| D | Qwen2.5-32B-Instruct reading the full trace |

Use 4-bit MLX models for both sizes. D is a comparison point. Human annotations determine correctness. Calibration can change confidence without changing rankings, so measure both.

### Four-week roadmap

1. **Inputs and feasibility.** Check access, attribution and trace-to-label alignment for [Microsoft AgentRx](https://huggingface.co/datasets/microsoft/AgentRx). Count usable traces and profile token lengths. Validate label tokens and logits. Pilot B and test D on the longest trace before launching full runs.
2. **Localization.** Add fuzzy repetition, schema validation, stagnation and a training-only position prior. Fit A and C1–C3 with grouped folds. Cache raw model outputs so scoring experiments can reuse inference.
3. **Evaluation.** Run D sequentially on the same eligible traces. Measure position bias, stability and calibration. Classify failures in a separate pass. Record latency and peak memory.
4. **Release preparation.** Review errors, publishable examples and limitations. Produce a reproducible CLI walkthrough, JSON and Markdown reports, and four plots covering accuracy versus latency, flips by trace length, accuracy by category and confidence reliability.

Optional extensions include Who&When after license and label review, synthetic LangGraph traces with injected failures and an AgentRx pipeline comparison. Keep synthetic results separate from the primary study.

### Evaluation decisions

- Keep each trajectory and all its variants together across five outer folds. Tune within training folds. Report held-out Step@1, Step@±1, category macro-F1 and paired bootstrap intervals by trajectory.
- Before viewing results, justify a non-inferiority margin for C2 minus D. Five percentage points is a candidate. If the interval crosses the margin, report an inconclusive comparison.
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

The optional `synthetic` extra adds LangGraph. Use `uv run --no-sync` after syncing extras to keep that environment unchanged. See [AGENTS.md](AGENTS.md) for the experiment protocol and [study.toml](experiments/configs/study.toml) for proposed settings.

## Distribution

Local development only. A code license must be chosen before public release. Dataset and model licenses apply separately.
