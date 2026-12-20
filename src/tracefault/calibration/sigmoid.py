"""Confidence calibration for an already selected step. It can never change the selection."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

CLIP = 1e-6


def logit(probability: float) -> float:
    p = min(max(probability, CLIP), 1 - CLIP)
    return float(np.log(p / (1 - p)))


@dataclass(frozen=True)
class Sigmoid:
    slope: float
    intercept: float

    def __call__(self, probability: float) -> float:
        return float(expit(self.slope * logit(probability) + self.intercept))


def fit_sigmoid(pairs: Sequence[tuple[float, bool]], penalty: float) -> Sigmoid | None:
    """Fit a sigmoid shrunk toward the raw probability. None if only one outcome was seen."""
    y = np.array([float(correct) for _, correct in pairs])
    if len(set(y.tolist())) < 2:
        return None
    z = np.array([logit(p) for p, _ in pairs])

    def objective(w):
        s = w[0] * z + w[1]
        error = expit(s) - y
        value = np.sum(np.logaddexp(0, s) - y * s)
        shrink = np.array([w[0] - 1, w[1]])
        gradient = np.array([error @ z, error.sum()]) + penalty * shrink
        return value + penalty / 2 * shrink @ shrink, gradient

    result = minimize(objective, np.array([1.0, 0.0]), jac=True, method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Calibration fit failed: {result.message}")
    return Sigmoid(*result.x.tolist())
