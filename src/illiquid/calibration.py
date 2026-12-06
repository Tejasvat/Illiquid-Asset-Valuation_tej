"""Locally adaptive residual-scale model fitted by a pinball-loss linear program."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from illiquid.constants import SCALE_EXPONENT_CLIP


def fit_scale(features: np.ndarray, targets: np.ndarray, level: float,
              lower=None, upper=None) -> np.ndarray:
    """Fit ``theta`` so that ``exp(features @ theta)`` tracks the ``level`` quantile of ``targets``.

    The pinball (check) loss is linear in the parameters, so the problem is a
    linear program: minimise ``sum(level * e+ + (1 - level) * e-)`` subject to
    ``features @ theta + e+ - e- = targets`` with non-negative slacks.

    ``lower``/``upper`` bound the coefficients.  They encode the sign prior of the
    scale model (uncertainty rises with tenor and falls with size and quote
    depth); with only a few dozen calibration points an unconstrained fit can and
    does flip those signs on noise, which silently narrows intervals out of sample.
    """
    features = np.atleast_2d(np.asarray(features, dtype=float))
    targets = np.asarray(targets, dtype=float)
    n, d = features.shape
    if n == 0:
        return np.zeros(d)
    # guard against non-positive targets (log scale) before taking logs upstream
    targets = np.maximum(targets, 1e-9)

    cost = np.concatenate([np.zeros(d), np.full(n, level), np.full(n, 1.0 - level)])
    a_eq = np.hstack([features, np.eye(n), -np.eye(n)])
    b_eq = targets
    lower = np.full(d, -np.inf) if lower is None else np.asarray(lower, dtype=float)
    upper = np.full(d, np.inf) if upper is None else np.asarray(upper, dtype=float)
    bounds = [(float(lower[i]), float(upper[i])) for i in range(d)] + [(0.0, None)] * (2 * n)
    result = linprog(cost, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not result.success or not np.all(np.isfinite(result.x[:d])):
        return np.zeros(d)
    return result.x[:d]


def predict_scale(features: np.ndarray, theta: np.ndarray) -> np.ndarray:
    features = np.atleast_2d(np.asarray(features, dtype=float))
    exponent = np.clip(features @ np.asarray(theta, dtype=float), -SCALE_EXPONENT_CLIP, SCALE_EXPONENT_CLIP)
    return np.exp(exponent)
