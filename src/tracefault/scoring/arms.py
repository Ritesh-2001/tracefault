"""Build each arm's predictions from features and cached judge scores. Needs the research extra."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict
from typing import Any

import numpy as np

from tracefault.features.steps import NAMES, step_features
from tracefault.judges.batch import Call
from tracefault.judges.cache import ResultCache
from tracefault.schemas import Gold, Trajectory

from . import invalid_log_odds
from .ranking import Example, Settings, apply_folds, choose, cross_fit, fit_folds

Odds = dict[int, float]


def entropy_bits(log_odds: float) -> float:
    """Binary entropy of the two-label distribution."""
    p = 1 / (1 + math.exp(-abs(log_odds))) if abs(log_odds) < 700 else 1.0
    return 0.0 if p >= 1 else -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


def window_odds(
    calls: Iterable[Call], cache: ResultCache
) -> tuple[dict[str, Odds], dict[str, str]]:
    """Collect log odds per trace. One failed window fails the trace, with its reason kept."""
    odds: dict[str, Odds] = {}
    failures: dict[str, str] = {}
    for call in calls:
        identifier = call.trajectory.trajectory_id
        row = cache.results.get(call.key)
        if row is None:
            raise LookupError(f"Missing cached result for {identifier} step {call.target}")
        if row["ok"]:
            result = row["result"]
            odds.setdefault(identifier, {})[call.target] = invalid_log_odds(
                result["valid"], result["invalid"]
            )
        else:
            failures.setdefault(identifier, row["result"]["code"])
    return {k: v for k, v in odds.items() if k not in failures}, failures


def average_orders(base: Mapping[str, Odds], swapped: Mapping[str, Odds]) -> dict[str, Odds]:
    """Cancel letter bias by averaging both label orders. A preregistered diagnostic."""
    return {
        k: {n: (v + swapped[k][n]) / 2 for n, v in steps.items()}
        for k, steps in base.items()
        if k in swapped
    }


def rank_local(odds: Mapping[str, Odds]) -> list[dict[str, Any]]:
    """C1 picks the highest log odds with no fitting."""
    rows = []
    for identifier, steps in odds.items():
        numbers = sorted(steps)
        top, tied = choose(np.array([steps[n] for n in numbers]))
        rows.append({"trajectory_id": identifier, "number": numbers[top], "tied": tied})
    return rows


def examples(
    trajectories: Iterable[Trajectory],
    gold: Mapping[str, Gold],
    cohort: Mapping[str, Mapping[str, Any]],
    odds: Mapping[str, Odds] | None = None,
    names: tuple[str, ...] = NAMES,
    entropy: bool = False,
) -> list[Example]:
    """Assemble ranking inputs. Traces without judge scores are left out when odds are used."""
    rows = []
    for trajectory in trajectories:
        identifier = trajectory.trajectory_id
        if odds is not None and identifier not in odds:
            continue
        features = step_features(trajectory)
        numbers = tuple(trajectory.candidates)
        columns = [[features[n][name] for n in numbers] for name in names]
        if odds is not None:
            scores = [odds[identifier][n] for n in numbers]
            columns.append(scores)
            if entropy:
                columns.append([entropy_bits(s) for s in scores])
        matrix = np.array(columns, dtype=float).T if columns else np.empty((len(numbers), 0))
        rows.append(
            Example(
                trajectory_id=identifier,
                group=cohort[identifier]["group"],
                fold=cohort[identifier]["fold"],
                numbers=numbers,
                features=matrix,
                gold=numbers.index(gold[identifier].number),
            )
        )
    return rows


def rank_learned(rows: list[Example], settings: Settings) -> list[dict[str, Any]]:
    """Cross-fitted choices for A or C2, with C3's calibrated confidence for the same choice."""
    return [asdict(r) for r in cross_fit(rows, settings).values()]


def learned_arms(
    trajectories: list[Trajectory],
    gold: Mapping[str, Gold],
    cohort: Mapping[str, Mapping[str, Any]],
    odds: Mapping[str, Odds] | None,
    settings: Settings,
) -> dict[str, list[dict[str, Any]]]:
    """Return A and its diagnostics without odds, or C2 and its diagnostics with them."""

    def run(use_prior=True, **options):
        chosen = Settings(**{**asdict(settings), "use_prior": use_prior})
        return rank_learned(examples(trajectories, gold, cohort, odds, **options), chosen)

    if odds is None:
        return {
            "A": run(),
            "A.position_only": run(names=()),
            "A.without_position_prior": run(use_prior=False),
        }
    return {
        "C2": run(),
        "C2.with_entropy": run(entropy=True),
        "C2.without_position_prior": run(use_prior=False),
    }


def perturbed_choices(
    trajectories: list[Trajectory],
    gold: Mapping[str, Gold],
    cohort: Mapping[str, Mapping[str, Any]],
    base: Mapping[str, Odds],
    variants: Mapping[str, Mapping[str, Odds]],
    settings: Settings,
) -> dict[str, list[dict[str, Any]]]:
    """C2 under each perturbation, using the rankers fitted on base scores. Nothing is refitted."""
    fitted = fit_folds(examples(trajectories, gold, cohort, base), settings)
    return {
        name: [
            asdict(r)
            for r in apply_folds(fitted, examples(trajectories, gold, cohort, odds)).values()
        ]
        for name, odds in variants.items()
    }
