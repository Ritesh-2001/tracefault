"""Measure full-trace feasibility for one cached model on invented traces. Never fetch files.

Runs lengths in increasing order and stops before or after memory pressure. Run one size at a
time with nothing else active. Results describe speed and memory, not accuracy.
"""

import argparse
import json
import os
import random
import re
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path

from tracefault.judges import prompts
from tracefault.judges.mlx import LocalJudge, MLXRuntime
from tracefault.judges.run import predict_full_trace
from tracefault.schemas import Trajectory, Turn

ROOT = Path(__file__).resolve().parents[1]
STUDY = tomllib.loads((ROOT / "experiments/configs/study.toml").read_text())
WORDS = [
    "order",
    "page",
    "status",
    "report",
    "table",
    "value",
    "search",
    "result",
    "update",
    "record",
    "window",
    "total",
]


def swap_mb() -> float:
    text = subprocess.run(
        ["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True, check=True
    ).stdout
    return float(re.search(r"used = ([\d.]+)M", text)[1])


def invented(runtime, tokens: int, seed: int) -> Trajectory:
    """Build a trace of 500-word steps whose rendered prompt is close to the target length."""
    rng = random.Random(seed)

    def make(count):
        steps = [
            Turn(
                number=i + 1,
                role="tool" if i % 2 else "assistant",
                content=" ".join(
                    f"{rng.choice(WORDS)} {rng.randrange(1000)}" for _ in range(250)
                ),
            )
            for i in range(count)
        ]
        return Trajectory(
            domain="synthetic",
            trajectory_id=f"length-{tokens}",
            task="Find the total.",
            steps=steps,
        )

    def length(trajectory):
        return len(runtime.encode(runtime.render(prompts.full_trace(trajectory))))

    one, two = length(make(1)), length(make(2))
    return make(max(1, round((tokens - one) / (two - one)) + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=list(STUDY["models"]))
    parser.add_argument("--tokens", type=int, nargs="+", default=[2000, 8000, 32000])
    parser.add_argument("--max-memory-gb", type=float, default=24.0)
    parser.add_argument("--max-swap-growth-mb", type=float, default=512.0)
    parser.add_argument("--out", type=Path, help="Append JSON Lines here as well as printing")
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(Path.home() / "local-data/huggingface"))
    from huggingface_hub import snapshot_download

    spec = STUDY["models"][args.size]
    path = snapshot_download(
        spec["id"],
        revision=spec["revision"],
        local_files_only=True,
        allow_patterns=STUDY["inference"]["allow_patterns"],
    )
    baseline = swap_mb()
    runtime = MLXRuntime(Path(path))
    judge = LocalJudge(runtime)
    judge.select(invented(runtime, 1000, STUDY["seed"]))  # Compile kernels before timing.
    identity = {"id": spec["id"], "revision": spec["revision"], **runtime.info()}
    points = []
    for tokens in sorted(args.tokens):
        if len(points) > 1:
            # Memory grows about linearly with length, so project before committing to a run.
            (t0, m0), (t1, m1) = points[-2:]
            projected = m1 + (m1 - m0) / (t1 - t0) * (tokens - t1)
            if projected > args.max_memory_gb:
                print(f"stop: {tokens} tokens projected at {projected:.1f} GB", flush=True)
                break
        record = predict_full_trace(judge, invented(runtime, tokens, STUDY["seed"]), identity)
        usage = record.usage
        peak = (usage.peak_memory_bytes or 0) / 1e9
        grown = swap_mb() - baseline
        row = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "size": args.size,
            "prompt_tokens": usage.prompt_tokens,
            "output_tokens": usage.output_tokens,
            "seconds": round(usage.seconds, 2),
            "peak_memory_gb": round(peak, 2),
            "swap_growth_mb": round(grown, 1),
            "error": record.error.code if record.error else None,
            "judge": identity,
        }
        line = json.dumps(row)
        print(line, flush=True)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("a") as handle:
                handle.write(line + "\n")
        if peak > args.max_memory_gb or grown > args.max_swap_growth_mb:
            print("stop: memory limit or swap growth reached", flush=True)
            break
        points.append((usage.prompt_tokens, peak))


if __name__ == "__main__":
    main()
