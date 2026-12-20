"""Write or verify the frozen cohort, folds and protocol hashes. Runs no model.

The cohort file holds identifiers, hashes, prompt lengths and folds. It holds no trace text, gold
steps or categories.
"""

import argparse
import json
import os
import tomllib
from pathlib import Path

from tracefault.judges import prompts
from tracefault.judges.base import windows
from tracefault.loaders.agentrx import join, read_records
from tracefault.protocol import LOCK, current, digest, verify
from tracefault.scoring.splits import assign_folds

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "experiments/configs"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Create the freeze. Default: verify"
    )
    parser.add_argument("--data", type=Path, required=True, help="AgentRx folder")
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ.setdefault("HF_HOME", str(Path.home() / "local-data/huggingface"))
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    study = tomllib.loads((CONFIG / "study.toml").read_text())
    models = {}
    for size, spec in study["models"].items():
        path = Path(
            snapshot_download(
                spec["id"],
                revision=spec["revision"],
                local_files_only=True,
                allow_patterns=study["inference"]["allow_patterns"],
            )
        )
        models[size] = {
            name: digest((path / name).read_bytes())
            for name in ("config.json", "tokenizer.json", "chat_template.jinja")
        }
    if len({(m["tokenizer.json"], m["chat_template.jinja"]) for m in models.values()}) != 1:
        raise RuntimeError("Expected one tokenizer and chat template across sizes")
    tokenizer = AutoTokenizer.from_pretrained(path)

    def length(messages):
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=study["inference"]["enable_thinking"],
        )
        return len(tokenizer.encode(text, add_special_tokens=False))

    rows, files = [], {}
    for domain, spec in study["data"]["domains"].items():
        paths = [args.data / spec["trajectories"], args.data / spec["annotations"]]
        files |= {p.name: digest(p.read_bytes()) for p in paths}
        data = join(*(read_records(p) for p in paths), domain)
        for trajectory in data.trajectories:
            local = [
                length(prompts.local_step(trajectory, w, t)) for t, w in windows(trajectory)
            ]
            rows.append(
                {
                    "domain": domain,
                    "trajectory_id": trajectory.trajectory_id,
                    "input_hash": trajectory.input_hash(),
                    "group": data.groups[trajectory.trajectory_id],
                    "candidates": len(trajectory.candidates),
                    "full_trace_tokens": length(prompts.full_trace(trajectory)),
                    "window_tokens": sum(local),
                    "longest_window_tokens": max(local),
                }
            )
    if len({r["trajectory_id"] for r in rows}) != len(rows):
        raise RuntimeError("Trajectory IDs repeat across domains")
    folds = assign_folds(
        {r["trajectory_id"]: r["group"] for r in rows},
        {r["trajectory_id"]: r["domain"] for r in rows},
        study["outer_folds"],
        study["seed"],
    )
    for row in rows:
        row["fold"] = folds[row["trajectory_id"]]
    cohort = json.dumps(
        {"revision": study["data"]["revision"], "files": files, "trajectories": rows}, indent=1
    )
    target = CONFIG / "cohort.json"
    if args.write:
        target.write_text(cohort + "\n")
        lock = {"models": models, **current(ROOT)}
        (ROOT / LOCK).write_text(json.dumps(lock, indent=1) + "\n")
        print("wrote", target.name, "and", Path(LOCK).name)
    else:
        if target.read_text() != cohort + "\n":
            raise SystemExit("Cohort differs from the freeze")
        if json.loads((ROOT / LOCK).read_text())["models"] != models:
            raise SystemExit("Model files differ from the freeze")
        verify(ROOT)
        print("protocol matches the freeze")
    for size, spec in study["models"].items():
        limit = spec["max_prompt_tokens"]
        kept = sum(r["full_trace_tokens"] <= limit for r in rows)
        print(f"{size}: {kept} of {len(rows)} full traces within {limit} tokens")


if __name__ == "__main__":
    main()
