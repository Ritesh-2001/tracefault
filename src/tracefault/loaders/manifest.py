"""Summarize a joined dataset without copying any trace text."""

import hashlib
from collections import Counter
from pathlib import Path
from typing import Any

from .agentrx import Dataset, join, read_records


def entries(dataset: Dataset) -> list[dict[str, Any]]:
    rows = []
    for trajectory, gold in zip(dataset.trajectories, dataset.gold, strict=True):
        if trajectory.key != gold.key:
            raise ValueError("Trajectory and gold records are misaligned")
        rows.append(
            {
                "domain": trajectory.domain,
                "trajectory_id": trajectory.trajectory_id,
                "input_hash": trajectory.input_hash(),
                "group": dataset.groups[trajectory.trajectory_id],
                "steps": len(trajectory.steps),
                "characters": sum(len(s.model_dump_json()) for s in trajectory.steps),
                "has_task": bool(trajectory.task),
            }
        )
    return rows


def build(trajectories: Path, annotations: Path, domain: str, revision: str) -> dict[str, Any]:
    dataset = join(read_records(trajectories), read_records(annotations), domain)
    return {
        "domain": domain,
        "revision": revision,
        "files": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (trajectories, annotations)
        },
        "usable": len(dataset.trajectories),
        "groups": len(set(dataset.groups.values())),
        "rejected": dict(Counter(r.reason for r in dataset.rejections)),
        "rejections": [r.model_dump() for r in dataset.rejections],
        "entries": entries(dataset),
    }
