"""Credit spread surface: per-rating spread curves plus fitted sector/size premia.

The bucket curves are fitted to *price* residuals, not to implied parallel
spreads.  An implied parallel spread is a duration-weighted average of the whole
spread curve, so fitting to it systematically flattens a sloped curve and biases
long-dated valuations.  Fitting on prices removes that bias at the source.

Every level here is estimated from the liquid corporate quotes supplied at run
time.  A bucket too thin to support its own curve is filled by interpolating
across the rating ladder; a bucket with no quotes at all falls back to the
nearest fitted bucket and is flagged so its intervals widen.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares

from illiquid.constants import FIT_MAX_NFEV, FIT_TOL, MIN_QUOTES_PER_BUCKET
from illiquid.curve import DiscountCurve, nss_zero, padded_cashflows
from illiquid.schema import RATING_ORDINAL


def implied_parallel_spread(dirty: float, times, amounts, curve: DiscountCurve) -> float:
    """Parallel zero-spread that reprices a bond to its observed dirty price."""
    times = np.asarray(times, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    mask = amounts > 0.0
    t = times[mask]
    a = amounts[mask]
    base = curve.zero(t)

    def gap(spread: float) -> float:
        return float(np.sum(a * np.exp(-(base + spread) * t)) - dirty)

    return brentq(gap, -0.25, 1.5, xtol=FIT_TOL, maxiter=200)


def _unpack(theta: np.ndarray) -> np.ndarray:
    return np.concatenate([theta[:4], [theta[4], theta[4] + np.exp(theta[5])]])


def _initial_bucket_level(times, amounts, base_zero, dirty) -> float:
    levels = []
    for i in range(times.shape[0]):
        mask = amounts[i] > 0.0
        t = times[i][mask]
        a = amounts[i][mask]
        base = base_zero[i][mask]

        def gap(spread: float) -> float:
            return float(np.sum(a * np.exp(-(base + spread) * t)) - dirty[i])

        try:
            levels.append(brentq(gap, -0.25, 1.5, xtol=FIT_TOL, maxiter=200))
        except ValueError:
            continue
    return float(np.median(levels)) if levels else 0.01


def _fit_bucket(times, amounts, base_zero, dirty, delta) -> np.ndarray | None:
    """Least-squares NSS spread curve fitted to price residuals."""
    n = times.shape[0]
    if n < MIN_QUOTES_PER_BUCKET:
        return None
    level = _initial_bucket_level(times, amounts, base_zero, dirty)
    x0 = np.array([level, -0.2 * level, 0.1 * level, 0.0, 1.5, np.log(5.0)])
    lower = np.array([-0.10, -0.5, -0.5, -0.5, 0.05, -3.0])
    upper = np.array([1.00, 0.5, 0.5, 0.5, 25.0, 4.0])
    x0 = np.clip(x0, lower + 1e-9, upper - 1e-9)
    delta_col = np.asarray(delta, dtype=float).reshape(n, 1)

    def residual(theta):
        params = _unpack(theta)
        if not np.all(np.isfinite(params)):
            return np.full(n, 1e6)
        spread = nss_zero(times, params) + delta_col
        df = np.exp(-(base_zero + spread) * times)
        model = np.sum(amounts * df, axis=1)
        if not np.all(np.isfinite(model)):
            return np.full(n, 1e6)
        return model - dirty

    try:
        result = least_squares(
            residual, x0, bounds=(lower, upper),
            xtol=FIT_TOL, ftol=FIT_TOL, gtol=FIT_TOL, max_nfev=FIT_MAX_NFEV,
        )
    except Exception:  # pragma: no cover - defensive
        return None
    params = _unpack(result.x)
    return params if np.all(np.isfinite(params)) else None


def _spread_error(times, amounts, base_zero, dirty, params) -> tuple[float, float]:
    """Price residual converted to a spread residual through the bond's DV01."""
    mask = amounts > 0.0
    t = times[mask]
    a = amounts[mask]
    spread = nss_zero(t, params)
    df = np.exp(-(base_zero[mask] + spread) * t)
    model = float(np.sum(a * df))
    dv01 = float(np.sum(a * t * df))
    if dv01 <= 0.0:
        return 0.0, np.inf
    return (model - dirty) / dv01, dv01


class SpreadSurface:
    """Spread at (rating, tenor) plus additive sector/size premia."""

    def __init__(self, curves, sector_names, coef, quote_counts, hit_rate):
        self.curves: dict[str, np.ndarray] = curves
        self.sector_names = list(sector_names)
        self.coef = np.asarray(coef, dtype=float)
        self.quote_counts = dict(quote_counts)
        self.hit_rate = hit_rate

    def base_spread(self, rating: str, times):
        times = np.asarray(times, dtype=float)
        if rating in self.curves:
            return nss_zero(times, self.curves[rating])
        if not self.curves:
            return np.zeros_like(times)
        by_ordinal = dict(sorted((RATING_ORDINAL[r], p) for r, p in self.curves.items()))
        ordinals = np.array(list(by_ordinal.keys()), dtype=float)
        target = RATING_ORDINAL[rating]
        if target <= ordinals[0]:
            return nss_zero(times, by_ordinal[int(ordinals[0])])
        if target >= ordinals[-1]:
            return nss_zero(times, by_ordinal[int(ordinals[-1])])
        upper_idx = int(np.searchsorted(ordinals, target))
        lo, hi = ordinals[upper_idx - 1], ordinals[upper_idx]
        alpha = (target - lo) / (hi - lo)
        return (1.0 - alpha) * nss_zero(times, by_ordinal[int(lo)]) + alpha * nss_zero(
            times, by_ordinal[int(hi)]
        )

    def is_fallback_bucket(self, rating: str) -> bool:
        return rating not in self.curves

    def quote_count(self, rating: str) -> int:
        return int(self.quote_counts.get(rating, 0))

    def _design(self, sector: str, size: float) -> np.ndarray:
        row = np.zeros(1 + len(self.sector_names) + 1, dtype=float)
        row[0] = 1.0
        if sector in self.sector_names:
            row[1 + self.sector_names.index(sector)] = 1.0
        row[-1] = np.log(max(size, 1e-9))
        return row

    def delta(self, sector: str, size: float) -> float:
        if self.coef.size == 0:
            return 0.0
        return float(self._design(sector, size) @ self.coef)


def fit_spread_surface(quotes, curve: DiscountCurve) -> SpreadSurface:
    """Estimate the credit surface from liquid corporate quotes only."""
    times, amounts, _ = padded_cashflows(quotes)
    base_zero = curve.zero(times)
    dirty = np.array([bond.dirty_price for bond in quotes], dtype=float)

    by_rating: dict[str, list[int]] = {}
    for i, bond in enumerate(quotes):
        by_rating.setdefault(bond.rating, []).append(i)
    quote_counts = {rating: len(idx) for rating, idx in by_rating.items()}

    curves: dict[str, np.ndarray] = {}
    for rating, idx in by_rating.items():
        params = _fit_bucket(times[idx], amounts[idx], base_zero[idx], dirty[idx], np.zeros(len(idx)))
        if params is not None:
            curves[rating] = params

    sector_names = sorted({bond.sector for bond in quotes})
    coef = np.zeros(1 + len(sector_names) + 1)

    # Stage 2: price residual of every fitted-bucket quote, expressed in spreads.
    observations: list[tuple[str, float, float]] = []
    for rating, idx in by_rating.items():
        if rating not in curves:
            continue
        for i in idx:
            err, dv01 = _spread_error(times[i], amounts[i], base_zero[i], dirty[i], curves[rating])
            if np.isfinite(err) and np.isfinite(dv01) and dv01 > 0.0:
                observations.append((quotes[i].sector, float(quotes[i].size), float(err)))

    if len(observations) >= len(coef):
        design = np.zeros((len(observations), len(coef)))
        for i, (sector, size, _) in enumerate(observations):
            design[i, 0] = 1.0
            if sector in sector_names:
                design[i, 1 + sector_names.index(sector)] = 1.0
            design[i, -1] = np.log(max(size, 1e-9))
        target = np.array([o[2] for o in observations], dtype=float)
        coef, *_ = np.linalg.lstsq(design, target, rcond=None)

    # Stage 3: refit the bucket curves with the sector/size adjustment in place.
    surface = SpreadSurface(curves, sector_names, coef, quote_counts, 0.0)
    for rating, idx in by_rating.items():
        if rating not in curves:
            continue
        delta = np.array([surface.delta(quotes[i].sector, quotes[i].size) for i in idx])
        params = _fit_bucket(times[idx], amounts[idx], base_zero[idx], dirty[idx], delta)
        if params is not None:
            curves[rating] = params

    hit_rate = len(curves) / len(by_rating) if by_rating else 0.0
    return SpreadSurface(curves, sector_names, coef, quote_counts, hit_rate)
