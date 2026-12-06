"""Risk-free discount curve: Nelson-Siegel-Svensson fit with a data-driven fallback."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq, least_squares

from illiquid import conventions as cv
from illiquid.constants import (
    CURVE_GRID_MAX_TENOR,
    FIT_MAX_NFEV,
    FIT_TOL,
    FORWARD_GRID_POINTS,
    FORWARD_PENALTY_WEIGHT,
)


def nss_zero(t, params):
    """Nelson-Siegel-Svensson zero rate for times ``t`` and ``params``.

    ``params`` is either a length-6 vector ``(b0, b1, b2, b3, tau1, tau2)`` or an
    ``(N, 6)`` array broadcast against an ``(N, K)`` grid of times.
    """
    t = np.asarray(t, dtype=float)
    p = np.asarray(params, dtype=float)
    b0, b1, b2, b3 = p[..., 0], p[..., 1], p[..., 2], p[..., 3]
    tau1, tau2 = p[..., 4], p[..., 5]
    safe = np.clip(t, 1e-9, None)
    x1 = safe / tau1
    x2 = safe / tau2
    e1 = np.exp(-x1)
    e2 = np.exp(-x2)
    f1 = (1.0 - e1) / x1
    f2 = f1 - e1
    f3 = (1.0 - e2) / x2 - e2
    return b0 + b1 * f1 + b2 * f2 + b3 * f3


class DiscountCurve:
    """Discount factors from either a fitted NSS parameter set or bootstrapped nodes."""

    def __init__(self, params=None, nodes=None, source="nss"):
        if params is None and nodes is None:
            raise ValueError("a curve needs either NSS parameters or nodes")
        self.params = None if params is None else np.asarray(params, dtype=float)
        self.source = source
        if nodes is not None:
            tenors = np.asarray([n[0] for n in nodes], dtype=float)
            zeros = np.asarray([n[1] for n in nodes], dtype=float)
            order = np.argsort(tenors)
            self._tenors = tenors[order]
            self._zeros = zeros[order]
        else:
            self._tenors = None
            self._zeros = None

    def zero(self, t):
        t = np.asarray(t, dtype=float)
        if self.params is not None:
            return nss_zero(t, self.params)
        return np.interp(t, self._tenors, self._zeros)

    def df(self, t):
        t = np.asarray(t, dtype=float)
        return np.exp(-self.zero(t) * t)

    def forward(self, t):
        """Instantaneous forward rates on the supplied grid."""
        t = np.asarray(t, dtype=float)
        z = self.zero(t)
        if t.size < 2:
            return z
        dz = np.gradient(z, t)
        return z + t * dz

    def is_arbitrage_free(self, max_tenor: float = CURVE_GRID_MAX_TENOR) -> bool:
        grid = np.linspace(1e-6, max_tenor, FORWARD_GRID_POINTS)
        z = self.zero(grid)
        if not np.all(np.isfinite(z)):
            return False
        d = np.exp(-z * grid)
        if not np.all(np.diff(d) < 0.0):
            return False
        return bool(np.all(self.forward(grid) >= -1e-8))


def padded_cashflows(bonds, as_of=None):
    """Stack per-bond cash flows into rectangular arrays for vectorised pricing.

    Returns ``(times, amounts, accrued)``.  The schedule is walked exactly once
    per bond: pricing a 5,000-bond book used to rebuild every schedule a second
    time just to get accrued interest, which dominated its runtime.
    """
    rows = [cv.bond_flows(bond, as_of) for bond in bonds]
    width = max((len(r[0]) for r in rows), default=0)
    if width == 0:
        raise ValueError("no bond in the set has a future cash flow")
    n = len(rows)
    times = np.ones((n, width), dtype=float)
    amounts = np.zeros((n, width), dtype=float)
    accrued = np.zeros(n, dtype=float)
    for i, (t_row, a_row, acc) in enumerate(rows):
        k = len(t_row)
        if k:
            times[i, :k] = t_row
            amounts[i, :k] = a_row
        accrued[i] = acc
    return times, amounts, accrued


def ytm_from_dirty(dirty: float, times, amounts, lo: float = -0.5, hi: float = 2.0) -> float:
    """Continuously compounded yield to maturity implied by a dirty price."""
    times = np.asarray(times, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    mask = amounts > 0.0

    def gap(y: float) -> float:
        return float(np.sum(amounts[mask] * np.exp(-y * times[mask])) - dirty)

    return brentq(gap, lo, hi, xtol=FIT_TOL, maxiter=200)


def price_from_ytm(ytm: float, times, amounts) -> float:
    times = np.asarray(times, dtype=float)
    amounts = np.asarray(amounts, dtype=float)
    return float(np.sum(amounts * np.exp(-ytm * times)))


def _unpack(theta: np.ndarray) -> np.ndarray:
    b = theta[:4]
    tau1 = theta[4]
    tau2 = tau1 + np.exp(theta[5])
    return np.concatenate([b, [tau1, tau2]])


def _initial_guess(bonds, times, amounts) -> np.ndarray:
    yields = []
    for i, bond in enumerate(bonds):
        mask = amounts[i] > 0.0
        try:
            y = ytm_from_dirty(bond.dirty_price, times[i][mask], amounts[i][mask])
            if np.isfinite(y):
                yields.append(float(y))
        except ValueError:  # pragma: no cover - defensive
            continue
    level = float(np.median(yields)) if yields else 0.04
    return np.array([level, -0.005, 0.01, 0.0, 2.0, np.log(6.0)])


def _curve_residual(theta, times, amounts, observed):
    params = _unpack(theta)
    if not np.all(np.isfinite(params)):
        return np.full(times.shape[0] + FORWARD_GRID_POINTS, 1e6)
    z = nss_zero(times, params)
    if not np.all(np.isfinite(z)):
        return np.full(times.shape[0] + FORWARD_GRID_POINTS, 1e6)
    model = np.sum(amounts * np.exp(-z * times), axis=1)
    price_residual = model - observed
    grid = np.linspace(1e-6, CURVE_GRID_MAX_TENOR, FORWARD_GRID_POINTS)
    zg = nss_zero(grid, params)
    forward = zg + grid * np.gradient(zg, grid)
    penalty = np.minimum(forward, 0.0) * FORWARD_PENALTY_WEIGHT
    return np.concatenate([price_residual, penalty])


def bootstrap_curve(bonds, times, amounts) -> DiscountCurve:
    """Fallback: monotone zero curve through the quotes' own yields."""
    nodes: list[tuple[float, float]] = []
    for i, bond in enumerate(bonds):
        mask = amounts[i] > 0.0
        if not np.any(mask):
            continue
        try:
            y = ytm_from_dirty(bond.dirty_price, times[i][mask], amounts[i][mask])
        except ValueError:
            continue
        tenor = float(np.max(times[i][mask]))
        if tenor > 0.0 and np.isfinite(y):
            nodes.append((tenor, float(y)))
    if not nodes:
        raise ValueError("no usable quotes for the bootstrap fallback")
    nodes.sort()
    tenors = np.array([n[0] for n in nodes])
    zeros = np.maximum.accumulate(np.array([n[1] for n in nodes]))
    return DiscountCurve(nodes=list(zip(tenors, zeros)), source="bootstrap")


def fit_curve(bonds) -> DiscountCurve:
    """Fit the risk-free curve to liquid government quotes."""
    times, amounts, _ = padded_cashflows(bonds)
    observed = np.array([bond.dirty_price for bond in bonds], dtype=float)
    x0 = _initial_guess(bonds, times, amounts)
    lower = np.array([-0.15, -0.5, -0.5, -0.5, 0.05, -3.0])
    upper = np.array([0.35, 0.5, 0.5, 0.5, 20.0, 4.0])
    x0 = np.clip(x0, lower + 1e-6, upper - 1e-6)
    try:
        result = least_squares(
            _curve_residual,
            x0,
            args=(times, amounts, observed),
            bounds=(lower, upper),
            xtol=FIT_TOL,
            ftol=FIT_TOL,
            gtol=FIT_TOL,
            max_nfev=FIT_MAX_NFEV,
            method="trf",
        )
        curve = DiscountCurve(params=_unpack(result.x), source="nss")
        if curve.is_arbitrage_free():
            return curve
    except Exception:  # pragma: no cover - defensive
        pass
    return bootstrap_curve(bonds, times, amounts)
