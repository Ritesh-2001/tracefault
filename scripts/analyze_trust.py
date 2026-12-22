"""Exploratory: does a stable or shared answer tell us when to trust a judge? Loads no model.

Chosen after seeing held-out accuracy, so treat every number as a hypothesis for fresh data.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from evaluate import full_trace, load
from run_judges import ROOT, STUDY, cohort

from tracefault.loaders.agentrx import join, read_records

CHANGES = ("format", "reword")


def gap(rows, seed=42, resamples=10000):
    """Accuracy when the signal is present and absent, with a grouped interval on the gap.

    Each row is (domain, group, signal, correct). Resamples missing either side are dropped.
    """
    cells = {}
    for domain, group, signal, correct in rows:
        cell = cells.setdefault(domain, {}).setdefault(group, np.zeros(4))
        cell[0 if signal else 2] += correct
        cell[1 if signal else 3] += 1
    rng = np.random.default_rng(seed)
    total = np.zeros((resamples, 4))
    for domain in sorted(cells):
        matrix = np.array([cells[domain][g] for g in sorted(cells[domain])])
        n = len(matrix)
        total += rng.multinomial(n, np.full(n, 1 / n), size=resamples) @ matrix
    total = total[(total[:, 1] > 0) & (total[:, 3] > 0)]
    low, high = np.quantile(
        total[:, 0] / total[:, 1] - total[:, 2] / total[:, 3], [0.025, 0.975]
    )
    a, n, b, m = (int(x) for x in sum(c for d in cells.values() for c in d.values()))
    return {
        "with_signal": f"{a}/{n}",
        "without_signal": f"{b}/{m}",
        "gap": round(100 * (a / n - b / m), 1),
        "interval": [round(100 * float(low), 1), round(100 * float(high), 1)],
    }


def within_length(rows, lengths):
    """Counts inside each length third, plus one gap weighted across thirds.

    Short traces are easier and steadier, so a real signal must survive this comparison.
    """
    table, weighted, weights = {}, 0.0, 0.0
    for label in ("up to 25", "26 to 44", "45+"):
        inside = [r for r, x in zip(rows, lengths, strict=True) if x == label]
        yes = [r[3] for r in inside if r[2]]
        no = [r[3] for r in inside if not r[2]]
        table[label] = [f"{sum(yes)}/{len(yes)}", f"{sum(no)}/{len(no)}"]
        if yes and no:
            weight = len(yes) * len(no) / len(inside)
            weighted += weight * (np.mean(yes) - np.mean(no))
            weights += weight
    return {"by_length": table, "length_adjusted_gap": round(100 * weighted / weights, 1)}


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
    picks = {
        size: {
            v: {
                k: x.number
                for k, x in full_trace(
                    calls[size, "full_trace", v], caches[size, "full_trace"]
                ).items()
            }
            for v in ("base", *CHANGES)
        }
        for size in STUDY["models"]
    }

    def third(name):
        count = frozen[name]["candidates"]
        return "up to 25" if count <= 25 else "26 to 44" if count <= 44 else "45+"

    def report(size, signal):
        names = [k for k, number in picks[size]["base"].items() if number is not None]
        found = rows(size, signal)
        return gap(found) | within_length(found, [third(k) for k in names])

    def rows(size, signal):
        base = picks[size]["base"]
        return [
            (frozen[k]["domain"], frozen[k]["group"], signal(k), number == gold[k])
            for k, number in base.items()
            if number is not None
        ]

    result = {"stable_under_format_and_reword": {}, "agrees_with_another_size": {}}
    for size in STUDY["models"]:
        base = picks[size]["base"]
        others = [picks[s]["base"] for s in STUDY["models"] if s != size]
        result["stable_under_format_and_reword"][size] = report(
            size, lambda k, p=picks[size], b=base: all(p[v][k] == b[k] for v in CHANGES)
        )
        result["agrees_with_another_size"][size] = report(
            size, lambda k, o=others, b=base: any(p[k] == b[k] for p in o)
        )
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
