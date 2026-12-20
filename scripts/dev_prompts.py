"""Check draft prompts and time sliding windows on development traces only.

Uses the unannotated Magentic traces and the invented retail examples. Held-out traces are never
loaded into a model here. Run one size at a time with nothing else active.
"""

import argparse
import json
import os
import tomllib
from pathlib import Path

from tracefault.judges.base import windows
from tracefault.judges.mlx import LocalJudge, MLXRuntime
from tracefault.loaders.agentrx import join, parse_trajectory, read_records
from tracefault.schemas import JudgeError, Trajectory

ROOT = Path(__file__).resolve().parents[1]
STUDY = tomllib.loads((ROOT / "experiments/configs/study.toml").read_text())


def development(folder: Path) -> list[tuple[Trajectory, int | None]]:
    invented = read_records(ROOT / "experiments/dev/retail_invented.jsonl")
    rows = [(parse_trajectory(r, "dev_retail"), r["intended_step"]) for r in invented]
    data = join(
        read_records(folder / "magentic_dataset.jsonl"),
        read_records(folder / "magentic_one.jsonl"),
        "magentic_one",
    )
    return rows + [(t, None) for t in data.unlabelled]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=list(STUDY["models"]))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-prompt-tokens", type=int)
    parser.add_argument("--every", type=int, default=10, help="Score every Nth Magentic window")
    parser.add_argument("--skip-windows", action="store_true")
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
    judge = LocalJudge(MLXRuntime(Path(path)), args.max_prompt_tokens)
    rows = development(args.data)
    judge.select(rows[0][0])  # Compile kernels before timing.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as handle:

        def record(kind, trajectory, result, **extra):
            row = {"size": args.size, "kind": kind, "trajectory_id": trajectory.trajectory_id}
            row |= {"steps": len(trajectory.steps), **extra, **result.model_dump()}
            handle.write(json.dumps(row) + "\n")
            handle.flush()

        for trajectory, intended in rows:
            for variant in ("base", "format", "reword") if intended else ("base",):
                result = judge.select(trajectory, variant)
                record("full_trace", trajectory, result, variant=variant, intended=intended)
                shown = result.code if isinstance(result, JudgeError) else result.number
                print(
                    args.size,
                    trajectory.trajectory_id[:26],
                    f"{variant}: {shown} of {trajectory.steps[-1].number}, intended {intended}",
                    flush=True,
                )
            if args.skip_windows:
                continue
            for i, (target, window) in enumerate(windows(trajectory)):
                if intended is None and i % args.every:
                    continue
                for swap in (False, True):
                    result = judge.score(trajectory, window, target, swap_labels=swap)
                    record(
                        "window",
                        trajectory,
                        result,
                        target=target,
                        swap=swap,
                        intended=intended,
                    )
            if intended:
                target, window = next(w for w in windows(trajectory) if w[0] == intended)
                record("category", trajectory, judge.classify(trajectory, window, target))
                record("verbal", trajectory, judge.confidence(trajectory, window, target))


if __name__ == "__main__":
    main()
