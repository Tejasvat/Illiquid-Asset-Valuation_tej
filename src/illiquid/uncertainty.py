"""Conformal prediction: split, normalised (adaptive) and Mondrian variants."""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(values: np.ndarray, level: float) -> float:
    """Finite-sample conformal quantile ``ceil((n+1) * level) / n`` of ``values``."""
    values = np.asarray(values, dtype=float)
    n = values.size
    if n == 0:
        raise ValueError("cannot calibrate on an empty set")
    k = math.ceil((n + 1) * level)
    k = min(max(k, 1), n)
    return float(np.sort(values)[k - 1])


class ConformalCalibrator:
    """Split conformal with an adaptive scale and optional Mondrian (per-group) quantiles."""

    def __init__(self, levels=(0.80, 0.90, 0.95), mondrian: bool = True,
                 min_group_size: int = 30, shrink: float = 30.0):
        self.levels = tuple(levels)
        self.mondrian = mondrian
        self.min_group_size = min_group_size
        # Partial pooling: a group quantile is blended with the global quantile
        # by n / (n + shrink).  A small group on its own is too noisy to use
        # raw, and a global quantile alone ignores that groups differ.
        self.shrink = float(shrink)
        self.global_q: dict[float, float] = {}
        self.group_q: dict[str, dict[float, float]] = {}
        self.n_calibration = 0

    def fit(self, residuals, scale, groups=None):
        residuals = np.asarray(residuals, dtype=float)
        scale = np.asarray(scale, dtype=float)
        if residuals.size == 0:
            raise ValueError("cannot calibrate conformal intervals on an empty set")
        normalised = residuals / np.maximum(scale, 1e-12)
        self.n_calibration = int(residuals.size)
        for level in self.levels:
            self.global_q[level] = conformal_quantile(normalised, level)
        if self.mondrian and groups is not None:
            groups = np.asarray(groups)
            for group in np.unique(groups):
                subset = normalised[groups == group]
                if subset.size >= self.min_group_size:
                    weight = subset.size / (subset.size + self.shrink)
                    self.group_q[str(group)] = {
                        level: weight * conformal_quantile(subset, level)
                        + (1.0 - weight) * self.global_q[level]
                        for level in self.levels
                    }
        return self

    def quantile(self, group: str | None, level: float) -> float:
        if self.mondrian and group is not None and group in self.group_q:
            return self.group_q[group][level]
        return self.global_q[level]

    def half_width(self, scale, group: str | None, level: float) -> np.ndarray:
        scale = np.asarray(scale, dtype=float)
        return self.quantile(group, level) * scale

    def interval(self, point, scale, group: str | None, level: float):
        point = np.asarray(point, dtype=float)
        half = self.half_width(scale, group, level)
        return point - half, point + half
