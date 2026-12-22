"""Exploratory look at why judges miss. Loads no model and prints aggregates only.

These questions were chosen after seeing held-out accuracy, so the answers suggest hypotheses.
They do not confirm anything and must not be used to tune a method on the same traces.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from evaluate import load
from run_judges import MAIN_ARMS, ROOT, STUDY, cohort

from tracefault.features.steps import NAMES
from tracefault.loaders.agentrx import join, read_records
from tracefault.scoring.arms import examples, window_odds
from tracefault.scoring.ranking import Settings, fit_folds


def percentile(scores, gold: int) -> float:
    """Share of other steps ranked below the gold step. Ties count half and chance is 0.5."""
    scores = np.asarray(scores)
    others = np.delete(scores, gold)
    return float(np.mean((others < scores[gold]) + 0.5 * (others == scores[gold])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args()
    trajectories = cohort(args.data)
    caches, calls = load(args.runs, trajectories)
    gold = {}
    for domain, spec in STUDY["data"]["domains"].items():
        paths = (args.data / spec["trajectories"], args.data / spec["annotations"])
        gold |= {
            g.trajectory_id: g for g in join(*(read_records(p) for p in paths), domain).gold
        }
    frozen = json.loads((ROOT / "experiments/configs/cohort.json").read_text())
    frozen = {r["trajectory_id"]: r for r in frozen["trajectories"]}
    by_id = {t.trajectory_id: t for t in trajectories}
    picks = {}
    for line in args.predictions.read_text().splitlines():
        row = json.loads(line)
        if row["arm"] in MAIN_ARMS and row["number"] is not None:
            picks.setdefault(row["arm"], {})[row["trajectory_id"]] = row["number"]
    picks["gold"] = {k: g.number for k, g in gold.items()}
    result = {"direction": {}, "role": {}, "candidate_roles": {}}
    for arm, chosen in picks.items():
        direction, roles = Counter(), Counter()
        for name, number in chosen.items():
            t = by_id[name]
            at, truth = t.position(number), t.position(gold[name].number)
            direction["early" if at < truth else "late" if at > truth else "exact"] += 1
            direction["in_last_three"] += len(t.steps) - at < 3
            role = next(s.role for s in t.steps if s.number == number)
            roles[f"{t.domain}/{role}"] += 1
        result["direction"][arm] = {"n": len(chosen), **direction}
        result["role"][arm] = dict(roles.most_common(8))
    shares = Counter(f"{t.domain}/{s.role}" for t in trajectories for s in t.steps)
    result["candidate_roles"] = dict(shares.most_common(8))
    result["gold_decile"] = {
        d: np.bincount(
            [
                min(
                    10 * by_id[k].candidates.index(g.number) // len(by_id[k].candidates),
                    9,
                )
                for k, g in gold.items()
                if g.domain == d
            ],
            minlength=10,
        ).tolist()
        for d in STUDY["data"]["domains"]
    }
    result["gold_percentile"], result["weights"] = {}, {}
    for size in ("4B", "9B"):
        odds, _ = window_odds(calls[size, "local_step", "base"], caches[size, "local_step"])
        for label, scores, prior in (
            ("A", None, True),
            (f"C2.{size}", odds, True),
            (f"C2.{size}.without_position_prior", odds, False),
        ):
            rows = examples(trajectories, gold, frozen, scores)
            fitted = fit_folds(rows, Settings(use_prior=prior))
            ranks = {
                e.trajectory_id: percentile(fitted[e.fold][0].scores(e), e.gold) for e in rows
            }
            result["gold_percentile"][label] = ranks
            names = [*NAMES, *(["log_odds"] if scores else []), *(["prior"] if prior else [])]
            weights = np.array([m.weights for m, _ in fitted.values()])
            result["weights"][label] = {
                n: [
                    round(float(w.mean()), 2),
                    round(float(w.min()), 2),
                    round(float(w.max()), 2),
                ]
                for n, w in zip(names, weights.T, strict=True)
            }
        result["gold_percentile"][f"C1.{size}"] = {
            k: percentile(
                [odds[k][n] for n in t.candidates], t.candidates.index(gold[k].number)
            )
            for k, t in by_id.items()
        }
    result["gold_percentile"] = {
        k: {
            "mean": round(float(np.mean(list(v.values()))), 3),
            "by_domain": {
                d: round(float(np.mean([v[i] for i in v if by_id[i].domain == d])), 3)
                for d in STUDY["data"]["domains"]
            },
        }
        for k, v in result["gold_percentile"].items()
    }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
