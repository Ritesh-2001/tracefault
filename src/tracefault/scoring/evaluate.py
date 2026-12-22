"""Accuracy, calibration and stability with paired task-group bootstrap intervals.

Needs the research extra. Works on verdicts and annotations only, never on trace text.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

Status = Literal["ok", "invalid", "resource"]


@dataclass(frozen=True)
class Verdict:
    """One arm's answer for one trace. Only an ok verdict has a step."""

    status: Status
    number: int | None = None
    confidence: float | None = None

    def __post_init__(self):
        if (self.status == "ok") != (self.number is not None):
            raise ValueError("Exactly the ok verdicts must name a step")


@dataclass(frozen=True)
class Item:
    """What scoring needs to know about one annotated trace. Positions are one-based."""

    trajectory_id: str
    domain: str
    group: str
    gold: int
    category: str
    positions: Mapping[int, int]
    candidates: int


Verdicts = Mapping[str, Verdict]


def exact(item: Item, verdict: Verdict) -> bool:
    return verdict.number == item.gold


def near(item: Item, verdict: Verdict) -> bool:
    """Within one ordered position. Step numbers may have gaps, so they are not compared."""
    if verdict.number is None:
        return False
    return abs(item.positions[verdict.number] - item.positions[item.gold]) <= 1


def interval(
    items: Sequence[Item],
    values: Sequence[float],
    resamples: int = 10000,
    level: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Mean over traces with a percentile interval from resampling task groups within domain."""
    if len(items) != len(values):
        raise ValueError("Expected one value per trace")
    if not items:
        return {"estimate": None, "low": None, "high": None, "n": 0, "groups": 0}
    sums: dict[str, dict[str, list[float]]] = {}
    for item, value in zip(items, values, strict=True):
        cell = sums.setdefault(item.domain, {}).setdefault(item.group, [0.0, 0.0])
        cell[0] += float(value)
        cell[1] += 1
    rng = np.random.default_rng(seed)
    totals = np.zeros((resamples, 2))
    for domain in sorted(sums):
        cells = np.array([sums[domain][g] for g in sorted(sums[domain])])
        n = len(cells)
        totals += rng.multinomial(n, np.full(n, 1 / n), size=resamples) @ cells
    tail = (1 - level) / 2
    low, high = np.quantile(totals[:, 0] / totals[:, 1], [tail, 1 - tail])
    return {
        "estimate": float(np.mean(np.asarray(values, dtype=float))),
        "low": float(low),
        "high": float(high),
        "n": len(items),
        "groups": sum(len(g) for g in sums.values()),
    }


def accuracy(items: Sequence[Item], verdicts: Verdicts, **options) -> dict[str, Any]:
    """Score one arm over every trace, over completed traces, and count what went wrong."""
    done = [i for i in items if verdicts[i.trajectory_id].status != "resource"]

    def rate(rows, hit):
        return interval(rows, [hit(i, verdicts[i.trajectory_id]) for i in rows], **options)

    statuses = [verdicts[i.trajectory_id].status for i in items]
    return {
        "all": rate(items, exact),
        "completed": rate(done, exact),
        "all_within_one": rate(items, near),
        "resource_failures": statuses.count("resource"),
        "invalid_replies": statuses.count("invalid"),
    }


def compare(
    items: Sequence[Item], first: Verdicts, second: Verdicts, margin: float, **options
) -> dict[str, Any]:
    """Paired exact-step difference, first minus second, on both preregistered cohorts."""
    matched = [
        i
        for i in items
        if "resource" not in (first[i.trajectory_id].status, second[i.trajectory_id].status)
    ]

    def difference(rows):
        pairs = [
            (exact(i, first[i.trajectory_id]), exact(i, second[i.trajectory_id])) for i in rows
        ]
        result = interval(rows, [int(a) - int(b) for a, b in pairs], **options)
        result |= {
            "first": float(np.mean([a for a, _ in pairs])) if pairs else None,
            "second": float(np.mean([b for _, b in pairs])) if pairs else None,
            "only_first_correct": sum(a and not b for a, b in pairs),
            "only_second_correct": sum(b and not a for a, b in pairs),
            "above_margin": result["low"] is not None and result["low"] > -margin,
        }
        return result

    return {"matched": difference(matched), "all": difference(items)}


def chance(items: Sequence[Item], **options) -> dict[str, Any]:
    """Expected exact-step accuracy of a uniformly random candidate."""
    return interval(items, [1 / i.candidates for i in items], **options)


def fixed_position(items: Sequence[Item], candidates: Mapping[str, Sequence[int]], index: int):
    """Always choose the candidate at one index, such as the first or the last."""
    return {
        i.trajectory_id: Verdict("ok", sorted(candidates[i.trajectory_id])[index])
        for i in items
    }


def calibration(
    items: Sequence[Item], verdicts: Verdicts, bins: int = 5, **options
) -> dict[str, Any]:
    """Mean squared confidence error and ECE over equal-width bins, for answered traces."""
    rows = [i for i in items if verdicts[i.trajectory_id].confidence is not None]
    confidence = np.array([verdicts[i.trajectory_id].confidence for i in rows], dtype=float)
    correct = np.array([exact(i, verdicts[i.trajectory_id]) for i in rows], dtype=float)
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    table, ece = [], 0.0
    for b in range(bins):
        inside = index == b
        count = int(inside.sum())
        row = {"low": b / bins, "high": (b + 1) / bins, "n": count}
        if count:
            row |= {
                "confidence": float(confidence[inside].mean()),
                "accuracy": float(correct[inside].mean()),
            }
            ece += count / len(rows) * abs(row["confidence"] - row["accuracy"])
        table.append(row)
    return {
        "coverage": len(rows),
        "brier": interval(rows, (confidence - correct) ** 2, **options),
        "ece": ece if rows else None,
        "mean_confidence": float(confidence.mean()) if rows else None,
        "accuracy": float(correct.mean()) if rows else None,
        "bins": table,
    }


def compare_brier(items: Sequence[Item], first: Verdicts, second: Verdicts, **options):
    """Paired difference in squared confidence error where both arms chose the same step."""
    rows, values = [], []
    for i in items:
        a, b = first[i.trajectory_id], second[i.trajectory_id]
        if a.confidence is None or b.confidence is None:
            continue
        if a.number != b.number:
            raise ValueError("Confidence comparisons need identical choices")
        hit = float(exact(i, a))
        rows.append(i)
        values.append((a.confidence - hit) ** 2 - (b.confidence - hit) ** 2)
    return interval(rows, values, **options)


def stability(
    items: Sequence[Item], base: Verdicts, variant: Verdicts, **options
) -> dict[str, Any]:
    """How often a perturbation changes the step, with lost answers counted separately."""
    answered = [i for i in items if base[i.trajectory_id].status == "ok"]
    after = {i.trajectory_id: variant[i.trajectory_id] for i in answered}
    both = [i for i in answered if after[i.trajectory_id].status == "ok"]

    def moved(i):
        return after[i.trajectory_id].number != base[i.trajectory_id].number

    statuses = [v.status for v in after.values()]
    return {
        "changed": interval(both, [moved(i) for i in both], **options),
        "changed_or_lost": interval(answered, [moved(i) for i in answered], **options),
        "lost_invalid": statuses.count("invalid"),
        "lost_resource": statuses.count("resource"),
    }


def position_bias(items: Sequence[Item], verdicts: Verdicts, **options) -> dict[str, Any]:
    """Mean of predicted minus gold relative position. Negative means too early."""
    rows = [i for i in items if verdicts[i.trajectory_id].status == "ok"]

    def shift(i):
        span = max(len(i.positions) - 1, 1)
        chosen = verdicts[i.trajectory_id].number
        return (i.positions[chosen] - i.positions[i.gold]) / span

    return interval(rows, [shift(i) for i in rows], **options)


def length_bin(item: Item) -> str:
    """Thirds of the frozen cohort's candidate counts."""
    return (
        "up to 25" if item.candidates <= 25 else "26 to 44" if item.candidates <= 44 else "45+"
    )


def distance_bin(item: Item) -> str:
    steps = len(item.positions) - item.positions[item.gold]
    return "0 to 4" if steps <= 4 else "5 to 14" if steps <= 14 else "15+"


def breakdown(items: Sequence[Item], verdicts: Verdicts, key) -> dict[str, dict[str, int]]:
    """Exact hits and trace counts per subgroup. Small counts, so no intervals."""
    table: dict[str, dict[str, int]] = {}
    for i in items:
        cell = table.setdefault(key(i), {"correct": 0, "n": 0})
        cell["correct"] += exact(i, verdicts[i.trajectory_id])
        cell["n"] += 1
    return dict(sorted(table.items()))


def macro_f1(truth: Sequence[str], guesses: Sequence[str | None]) -> float:
    """Mean F1 over the categories present in the annotations. A missing guess is a miss."""
    if len(truth) != len(guesses) or not truth:
        raise ValueError("Expected one guess per trace")
    scores = []
    for name in sorted(set(truth)):
        hits = sum(t == g == name for t, g in zip(truth, guesses, strict=True))
        scores.append(2 * hits / (truth.count(name) + list(guesses).count(name)))
    return float(np.mean(scores))


def categories(
    items: Sequence[Item],
    chosen: Mapping[str, int | None],
    labels: Mapping[tuple[str, int], str | None],
    broad: Mapping[str, str],
    **options,
) -> dict[str, Any]:
    """Score the category named at each chosen step, alone and jointly with the exact step."""
    truth, guesses, joint = [], [], []
    for i in items:
        number = chosen[i.trajectory_id]
        guess = None if number is None else labels[i.trajectory_id, number]
        truth.append(i.category)
        guesses.append(guess)
        joint.append(number == i.gold and guess == i.category)
    mapped = [
        (i, broad.get(g or "") == broad[t])
        for i, t, g in zip(items, truth, guesses, strict=True)
        if t in broad
    ]
    return {
        "macro_f1": macro_f1(truth, guesses),
        "category": interval(
            items, [t == g for t, g in zip(truth, guesses, strict=True)], **options
        ),
        "joint": interval(items, joint, **options),
        "broad": interval([i for i, _ in mapped], [hit for _, hit in mapped], **options),
        "unlabelled": guesses.count(None),
        "guesses": {str(n): guesses.count(n) for n in sorted(set(guesses), key=str)},
    }
