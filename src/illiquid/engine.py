"""Pricing engine: vectorised cash-flow discounting on the fitted curve + credit surface."""

from __future__ import annotations

import numpy as np

from illiquid import conventions as cv
from illiquid.curve import DiscountCurve, price_from_ytm, padded_cashflows, ytm_from_dirty
from illiquid.credit import SpreadSurface


def price_book(bonds, curve: DiscountCurve, surface: SpreadSurface) -> dict[str, np.ndarray]:
    """Value a book of illiquid bonds in one pass over a rectangular cash-flow matrix.

    Returns arrays aligned to ``bonds``: ``dirty``, ``clean``, ``accrued``,
    ``tenor`` and ``spread``.
    """
    times, amounts, accrued = padded_cashflows(bonds)
    n = len(bonds)
    dirty = np.zeros(n)
    spread_used = np.zeros(n)
    tenor = np.array([cv.tenor_years(b.as_of, b.maturity) for b in bonds])

    groups: dict[str, list[int]] = {}
    for i, bond in enumerate(bonds):
        groups.setdefault(bond.rating, []).append(i)

    zero_grid = curve.zero(times)
    for rating, idx in groups.items():
        rows = np.asarray(idx)
        t = times[rows]
        a = amounts[rows]
        base = surface.base_spread(rating, t)
        delta = np.array([surface.delta(bonds[i].sector, bonds[i].size) for i in idx])[:, None]
        total = base + delta
        df = np.exp(-(zero_grid[rows] + total) * t)
        dirty[rows] = np.sum(a * df, axis=1)
        spread_used[rows] = np.mean(total, axis=1)

    return {
        "dirty": dirty,
        "clean": dirty - accrued,
        "accrued": accrued,
        "tenor": tenor,
        "spread": spread_used,
    }


def price_one(bond, curve: DiscountCurve, surface: SpreadSurface) -> float:
    """Clean price of a single instrument."""
    times, amounts, accrued = padded_cashflows([bond])
    t = times[0]
    a = amounts[0]
    spread = surface.base_spread(bond.rating, t) + surface.delta(bond.sector, bond.size)
    df = np.exp(-(curve.zero(t) + spread) * t)
    return float(np.sum(a * df)) - float(accrued[0])


def price_bracket(bond, curve: DiscountCurve, surface: SpreadSurface) -> tuple[float, float]:
    """Clean price bracket from discounting each date at the extreme of its own zero rate.

    Because every cash flow is discounted at a rate at most the maximum (and at
    least the minimum) of the applicable zero rates, the model price must lie
    inside this bracket: it is a hard check on the discounting path.
    """
    times, amounts, accrued = padded_cashflows([bond])
    t = times[0]
    a = amounts[0]
    mask = a > 0.0
    t = t[mask]
    a = a[mask]
    spread = surface.base_spread(bond.rating, t) + surface.delta(bond.sector, bond.size)
    rates = curve.zero(t) + spread
    low = float(np.sum(a * np.exp(-np.max(rates) * t)))
    high = float(np.sum(a * np.exp(-np.min(rates) * t)))
    return low - float(accrued[0]), high - float(accrued[0])


def ytm_from_clean(clean: float, bond) -> float:
    """Continuously compounded YTM implied by a clean price."""
    times, amounts, accrued = padded_cashflows([bond])
    mask = amounts[0] > 0.0
    return ytm_from_dirty(clean + float(accrued[0]), times[0][mask], amounts[0][mask])


def reprice_from_ytm(ytm: float, bond) -> float:
    """Clean price obtained by discounting at a flat yield (must match the engine)."""
    times, amounts, accrued = padded_cashflows([bond])
    mask = amounts[0] > 0.0
    dirty = price_from_ytm(ytm, times[0][mask], amounts[0][mask])
    return dirty - float(accrued[0])


def clean_to_dirty(clean: float, bond) -> float:
    return clean + cv.accrued_interest(bond)


def dirty_to_clean(dirty: float, bond) -> float:
    return dirty - cv.accrued_interest(bond)
