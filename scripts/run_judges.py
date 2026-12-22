"""Run cached judge calls for one model. Shows the plan and stops unless --execute is given.

Full-dataset runs need the owner's approval first. Output reports progress and error counts, never
verdicts or accuracy.
"""

import argparse
import json
import os
import time
import tomllib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from tracefault.judges.batch import PASSES, VARIANTS, Runner, plan, plan_steps
from tracefault.judges.cache import ResultCache
from tracefault.judges.guard import Breach, swap_mb, watch
from tracefault.loaders.agentrx import join, parse_trajectory, read_records
from tracefault.protocol import verify
from tracefault.schemas import Trajectory

ROOT = Path(__file__).resolve().parents[1]
MAIN_ARMS = ("A", "B.4B", "B.9B", "C1.4B", "C1.9B", "C2.4B", "C2.9B", "D.27B")
STUDY = tomllib.loads((ROOT / "experiments/configs/study.toml").read_text())


def cohort(folder: Path) -> list[Trajectory]:
    """Load the frozen cohort, shortest first, refusing any input that changed."""
    frozen = json.loads((ROOT / "experiments/configs/cohort.json").read_text())["trajectories"]
    loaded = {}
    for domain, spec in STUDY["data"]["domains"].items():
        paths = (folder / spec["trajectories"], folder / spec["annotations"])
        data = join(*(read_records(p) for p in paths), domain)
        loaded |= {t.key: t for t in data.trajectories}
    if {k: t.input_hash() for k, t in loaded.items()} != {
        (r["domain"], r["trajectory_id"]): r["input_hash"] for r in frozen
    }:
        raise SystemExit("Cohort differs from the freeze")
    frozen.sort(key=lambda r: r["full_trace_tokens"])
    return [loaded[r["domain"], r["trajectory_id"]] for r in frozen]


def chosen_steps(kind: str, folder: Path, predictions: Path) -> dict[str, set[int]]:
    """Steps to revisit: every main arm's choice plus the gold step, or only C2.9B's choice."""
    arms = MAIN_ARMS if kind == "category" else ("C2.9B",)
    targets: dict[str, set[int]] = {}
    for line in predictions.read_text().splitlines():
        row = json.loads(line)
        if row["arm"] in arms and row["number"] is not None:
            targets.setdefault(row["trajectory_id"], set()).add(row["number"])
    if kind == "category":
        for domain, spec in STUDY["data"]["domains"].items():
            paths = (folder / spec["trajectories"], folder / spec["annotations"])
            for gold in join(*(read_records(p) for p in paths), domain).gold:
                targets.setdefault(gold.trajectory_id, set()).add(gold.number)
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("size", choices=list(STUDY["models"]))
    parser.add_argument("kind", choices=["full_trace", "local_step", *PASSES])
    parser.add_argument("--variant", choices=VARIANTS, default="base")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="AgentRx folder for the frozen cohort")
    source.add_argument("--invented", action="store_true", help="Smoke test, not held-out data")
    parser.add_argument("--out", type=Path, required=True, help="Folder for the result cache")
    parser.add_argument("--predictions", type=Path, help="predictions.jsonl, for the passes")
    parser.add_argument("--execute", action="store_true", help="Load the model and run")
    args = parser.parse_args()
    verify(ROOT)
    spec = STUDY["models"][args.size]
    if args.kind == "local_step" and "C1" not in spec["arms"]:
        raise SystemExit(f"{args.size} has no sliding-window arm")
    if args.kind in PASSES:
        if args.size != STUDY["inference"]["category_judge"] or args.variant != "base":
            raise SystemExit("The passes use the frozen category judge without variants")
        if args.invented or not args.predictions:
            raise SystemExit("The passes need --data and --predictions")
    if args.invented:
        records = read_records(ROOT / "experiments/dev/retail_invented.jsonl")
        trajectories = [parse_trajectory(r, "dev_retail") for r in records]
    else:
        trajectories = cohort(args.data)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(Path.home() / "local-data/huggingface"))
    from importlib.metadata import version

    identity = {
        "id": spec["id"],
        "revision": spec["revision"],
        "max_prompt_tokens": spec["max_prompt_tokens"],
        **{name: version(name) for name in ("mlx", "mlx-lm", "transformers")},
    }
    if args.kind in PASSES:
        targets = chosen_steps(args.kind, args.data, args.predictions)
        calls = list(plan_steps(trajectories, args.kind, targets, identity))
    else:
        calls = list(plan(trajectories, args.kind, args.variant, identity))
    name = f"{'invented' if args.invented else 'cohort'}-{args.size}-{args.kind}.jsonl"
    cache = ResultCache(args.out / name)
    missing = sum(c.key not in cache.results for c in calls)
    print(f"{args.size} {args.kind} {args.variant}: {len(calls)} calls, {missing} to run")
    if not args.execute or not missing:
        if missing:
            print("Dry run. Add --execute to start.")
        return

    from huggingface_hub import snapshot_download

    from tracefault.judges.mlx import LocalJudge, MLXRuntime

    path = snapshot_download(
        spec["id"],
        revision=spec["revision"],
        local_files_only=True,
        allow_patterns=STUDY["inference"]["allow_patterns"],
    )
    limits = STUDY["limits"]
    baseline = swap_mb()
    breach = Breach(baseline, limits["max_swap_growth_mb"], limits["swap_checks"])
    runtime = MLXRuntime(Path(path))
    judge = LocalJudge(runtime, spec["max_prompt_tokens"])
    runner = Runner(judge, cache, identity, limits["attempts"])
    watch(
        breach,
        limits["swap_check_seconds"],
        runner.stop,
        lambda: runtime.mx.get_peak_memory() / 1e9,
        limits["max_memory_gb"],
    )
    began, size = time.monotonic(), 5 if args.kind == "full_trace" else 100
    totals, peak = Counter(), 0
    for start in range(0, len(calls), size):
        batch = calls[start : start + size]
        totals.update(runner.run(batch))
        usage = [cache.results[c.key]["result"].get("usage") or {} for c in batch]
        peak = max([peak, *(u.get("peak_memory_bytes") or 0 for u in usage)])
        progress = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "done": f"{start + len(batch)}/{len(calls)}",
            **totals,
            "minutes": round((time.monotonic() - began) / 60, 1),
            "peak_memory_gb": round(peak / 1e9, 2),
            "swap_growth_mb": round(swap_mb() - baseline, 1),
        }
        print(json.dumps(progress), flush=True)


if __name__ == "__main__":
    main()
