"""Exploratory: would a stability gate make a useful local cascade? Loads no model.

Accept a small judge's answer if it survives the format and reword checks, otherwise use the 27B.
This replays saved answers from traces whose accuracy was already seen, so it can suggest a rule
for fresh data but cannot confirm one.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import full_trace, load
from run_judges import ROOT, STUDY, cohort

from tracefault.loaders.agentrx import join, read_records

# A changed answer on the first check makes the second unnecessary.
CHECKS = ("reword", "format")
LARGE = "27B"


def replay(rows):
    """Score each policy on one row per trace.

    A row has small and large (right or not), stable, length, base (seconds), checks (seconds in
    CHECKS order), first_changed and large_seconds. The controls accept as many small answers as
    the stability gate, at random or on the shortest traces.
    """

    def column(name):
        return np.array([r[name] for r in rows], dtype=float)

    small, large, stable = column("small"), column("large"), column("stable").astype(bool)
    base, big = column("base"), column("large_seconds")
    checks = np.array([r["checks"] for r in rows], dtype=float)
    early = checks[:, 0] + np.where(column("first_changed").astype(bool), 0, checks[:, 1])
    share = stable.mean()
    shortest = np.zeros(len(rows), dtype=bool)
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["length"], rows[i]["id"]))
    shortest[order[: int(stable.sum())]] = True
    correct = {
        "small_only": small,
        "large_only": large,
        "stability_gate": np.where(stable, small, large),
        "random_gate": share * small + (1 - share) * large,
        "length_gate": np.where(shortest, small, large),
        "either_right": np.maximum(small, large),
    }
    seconds = {
        "small_only": base,
        "large_only": big,
        "stability_gate": base + early + np.where(stable, 0, big),
        "stability_gate_all_checks": base + checks.sum(axis=1) + np.where(stable, 0, big),
        "random_gate": share * base + (1 - share) * (base + big),
        "length_gate": np.where(shortest, base, big),
    }
    return correct, seconds, stable


def paired(values, rows, seed=42, resamples=10000):
    """Mean difference in points with an interval that resamples task groups within a domain."""
    cells = {}
    for row, value in zip(rows, values, strict=True):
        cell = cells.setdefault(row["domain"], {}).setdefault(row["group"], np.zeros(2))
        cell += (value, 1)
    rng = np.random.default_rng(seed)
    total = np.zeros((resamples, 2))
    for domain in sorted(cells):
        matrix = np.array([cells[domain][g] for g in sorted(cells[domain])])
        n = len(matrix)
        total += rng.multinomial(n, np.full(n, 1 / n), size=resamples) @ matrix
    bounds = np.quantile(total[:, 0] / total[:, 1], [0.025, 0.975])
    return [round(100 * float(x), 1) for x in (np.mean(values), *bounds)]


def summarize(rows):
    correct, seconds, stable = replay(rows)
    gate = correct["stability_gate"]
    small, large = correct["small_only"], correct["large_only"]
    return {
        "traces": len(rows),
        "accepted": int(stable.sum()),
        "right": {k: round(float(v.sum()), 1) for k, v in correct.items()},
        "accuracy": {k: round(100 * float(v.mean()), 1) for k, v in correct.items()},
        "minutes": {k: round(float(v.sum()) / 60, 1) for k, v in seconds.items()},
        "gate_minus": {
            k: paired(gate - correct[k], rows)
            for k in ("small_only", "large_only", "random_gate", "length_gate")
        },
        "on_accepted": {"small": int(small[stable].sum()), "large": int(large[stable].sum())},
        "on_escalated": {
            "small": int(small[~stable].sum()),
            "large": int(large[~stable].sum()),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    trajectories = cohort(args.data)
    caches, calls = load(args.runs, trajectories)
    gold = {}
    for domain, spec in STUDY["data"]["domains"].items():
        paths = (args.data / spec["trajectories"], args.data / spec["annotations"])
        data = join(*(read_records(p) for p in paths), domain)
        gold |= {g.trajectory_id: g.number for g in data.gold}
    frozen = json.loads((ROOT / "experiments/configs/cohort.json").read_text())
    frozen = {r["trajectory_id"]: r for r in frozen["trajectories"]}

    def read(size, variant):
        cache, planned = caches[size, "full_trace"], calls[size, "full_trace", variant]
        numbers = {k: v.number for k, v in full_trace(planned, cache).items()}
        seconds = {}
        for call in planned:
            usage = cache.results[call.key]["result"].get("usage") or {}
            seconds[call.trajectory.trajectory_id] = usage.get("seconds") or 0.0
        return numbers, seconds

    large, large_seconds = read(LARGE, "base")
    refused = {k for k, number in large.items() if number is None}
    result = {}
    for size in STUDY["models"]:
        if size == LARGE:
            continue
        base, seconds = read(size, "base")
        checks = [read(size, v) for v in CHECKS]
        rows = [
            {
                "id": k,
                "domain": frozen[k]["domain"],
                "group": frozen[k]["group"],
                "length": frozen[k]["candidates"],
                "small": number == gold[k],
                "large": large[k] == gold[k],
                "stable": all(c[0][k] == number for c in checks),
                "first_changed": checks[0][0][k] != number,
                "base": seconds[k],
                "checks": [c[1][k] for c in checks],
                "large_seconds": large_seconds[k],
            }
            for k, number in base.items()
        ]
        # The 27B refused its longest traces and has no time for them, so also report the rest.
        result[size] = {
            "all": summarize(rows),
            "completed_by_27B": summarize([r for r in rows if r["id"] not in refused]),
        }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
