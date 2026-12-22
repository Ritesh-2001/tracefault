"""Grouped cross-fitting for A, C2 and C3. Needs the research extra.

Every preprocessing step, prior, penalty and calibrator is fitted without the outer test fold.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize

from tracefault.calibration.sigmoid import Sigmoid, fit_sigmoid


@dataclass(frozen=True)
class Example:
    """One trace. Rows follow candidate order and gold is a row index."""

    trajectory_id: str
    group: str
    fold: int
    numbers: tuple[int, ...]
    features: np.ndarray
    gold: int


@dataclass(frozen=True)
class Settings:
    l2_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0)
    position_bins: int = 10
    position_smoothing: float = 1.0
    use_prior: bool = True
    calibration_penalty: float = 1.0


@dataclass(frozen=True)
class Ranked:
    trajectory_id: str
    number: int
    probability: float
    tied: bool
    fold: int
    l2: float
    confidence: float | None = None


def choose(scores: np.ndarray) -> tuple[int, bool]:
    """Return the best row, taking the earliest on ties."""
    if not np.all(np.isfinite(scores)):
        raise ValueError("Expected finite scores")
    best = np.flatnonzero(scores == scores.max())
    return int(best[0]), len(best) > 1


def softmax(scores: np.ndarray) -> np.ndarray:
    shifted = np.exp(scores - scores.max())
    return shifted / shifted.sum()


def bins(count: int, total: int) -> np.ndarray:
    return np.minimum(np.arange(count) * total // count, total - 1)


def position_prior(examples: Sequence[Example], settings: Settings) -> np.ndarray:
    """Smoothed log probability of each relative-position bin holding the gold step."""
    counts = np.full(settings.position_bins, settings.position_smoothing)
    for e in examples:
        counts[bins(len(e.numbers), settings.position_bins)[e.gold]] += 1
    return np.log(counts / counts.sum())


@dataclass(frozen=True)
class Model:
    weights: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    prior: np.ndarray | None
    l2: float

    def scores(self, example: Example) -> np.ndarray:
        x = with_prior(example, self.prior)
        return (x - self.mean) / self.scale @ self.weights


def with_prior(example: Example, prior: np.ndarray | None) -> np.ndarray:
    if prior is None:
        return example.features
    column = prior[bins(len(example.numbers), len(prior))]
    return np.column_stack([example.features, column])


def fit(train: Sequence[Example], l2: float, settings: Settings) -> Model:
    """Minimize the mean per-trace softmax loss plus an L2 penalty."""
    prior = position_prior(train, settings) if settings.use_prior else None
    rows = []
    for e in train:
        # A trace must not inform its own prior, or the prior's weight would be inflated.
        others = [o for o in train if o.group != e.group]
        rows.append(
            with_prior(e, position_prior(others, settings) if prior is not None else None)
        )
    stacked = np.vstack(rows)
    mean, scale = stacked.mean(axis=0), stacked.std(axis=0)
    scale = np.where(scale < 1e-12, 1.0, scale)
    data = [((x - mean) / scale, e.gold) for x, e in zip(rows, train, strict=True)]

    def objective(w):
        loss, gradient = 0.0, np.zeros_like(w)
        for x, gold in data:
            s = x @ w
            top = s.max()
            loss += top + np.log(np.exp(s - top).sum()) - s[gold]
            gradient += x.T @ softmax(s) - x[gold]
        n = len(data)
        return loss / n + l2 / 2 * w @ w, gradient / n + l2 * w

    result = minimize(objective, np.zeros(len(mean)), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Ranking fit failed: {result.message}")
    return Model(result.x, mean, scale, prior, l2)


def loss(model: Model, example: Example) -> float:
    return -float(np.log(max(softmax(model.scores(example))[example.gold], 1e-300)))


def select_and_fit(
    train: Sequence[Example], settings: Settings
) -> tuple[Model, list[tuple[float, bool]]]:
    """Pick the penalty on inner folds, then refit on all training traces.

    Also returns inner out-of-fold top-step probabilities and correctness for calibration.
    """
    folds = sorted({e.fold for e in train})
    if len(folds) < 2:
        raise ValueError("Expected at least two inner folds")
    best = None
    for l2 in sorted(settings.l2_grid, reverse=True):
        losses, held_out = [], []
        for fold in folds:
            model = fit([e for e in train if e.fold != fold], l2, settings)
            for e in (e for e in train if e.fold == fold):
                losses.append(loss(model, e))
                probabilities = softmax(model.scores(e))
                top, _ = choose(probabilities)
                held_out.append((float(probabilities[top]), top == e.gold))
        # Penalties run from large to small, so a strict comparison keeps the larger on ties.
        if best is None or np.mean(losses) < best[0]:
            best = (np.mean(losses), l2, held_out)
    return fit(train, best[1], settings), best[2]


Fitted = dict[int, tuple[Model, Sigmoid | None]]


def fit_folds(examples: Sequence[Example], settings: Settings) -> Fitted:
    """Fit one ranker and calibrator per outer fold, never using that fold."""
    owners = {}
    for e in examples:
        if owners.setdefault(e.group, e.fold) != e.fold:
            raise ValueError(f"Group {e.group} spans folds")
    fitted = {}
    for fold in sorted({e.fold for e in examples}):
        model, held_out = select_and_fit([e for e in examples if e.fold != fold], settings)
        fitted[fold] = model, fit_sigmoid(held_out, settings.calibration_penalty)
    return fitted


def apply_folds(fitted: Fitted, examples: Sequence[Example]) -> dict[str, Ranked]:
    """Predict each trace with the model that never saw its fold."""
    result = {}
    for e in examples:
        model, calibrator = fitted[e.fold]
        probabilities = softmax(model.scores(e))
        top, tied = choose(probabilities)
        ranked = Ranked(
            e.trajectory_id, e.numbers[top], float(probabilities[top]), tied, e.fold, model.l2
        )
        if calibrator is not None:
            ranked = replace(ranked, confidence=calibrator(ranked.probability))
        result[e.trajectory_id] = ranked
    return result


def cross_fit(examples: Sequence[Example], settings: Settings) -> dict[str, Ranked]:
    """Predict each trace once, with every fitted quantity learned from other folds."""
    return apply_folds(fit_folds(examples, settings), examples)
