from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from illiquid import conventions as cv
from illiquid.curve import DiscountCurve, fit_curve, nss_zero
from illiquid.schema import Bond

AS_OF = date(2026, 11, 30)
TRUE_PARAMS = np.array([0.045, -0.012, 0.008, 0.003, 1.6, 9.0])


def _govt(tenor: float, coupon: float = 0.045, instrument_id: str = "G") -> Bond:
    months = int(round(tenor * 12))
    maturity = cv.add_months(AS_OF, months)
    return Bond(
        instrument_id=instrument_id, as_of=AS_OF, issue_date=cv.add_months(maturity, -120),
        maturity=maturity, coupon=coupon, frequency=2, day_count="ACT/ACT",
        currency="USD", rating="AAA", sector="Government", size=5000.0,
    )


def _price_on_curve(bond: Bond, params) -> float:
    times, amounts = cv.cashflows(bond)
    t = np.array(times)
    a = np.array(amounts)
    return float(np.sum(a * np.exp(-nss_zero(t, params) * t)))


def _synthetic_quotes(params, tenors, remove: int = 0) -> list[Bond]:
    bonds = []
    for i, tenor in enumerate(tenors):
        bond = _govt(tenor, instrument_id=f"G{i:02d}")
        dirty = _price_on_curve(bond, params)
        bonds.append(Bond(**{**bond.__dict__, "dirty_price": dirty}))
    return bonds


def test_discount_factor_at_zero_is_one():
    curve = DiscountCurve(params=TRUE_PARAMS)
    assert float(curve.df(0.0)) == pytest.approx(1.0)
    # the Nelson-Siegel limit at t=0 is b0 + b1, not b0
    assert float(curve.zero(0.0)) == pytest.approx(TRUE_PARAMS[0] + TRUE_PARAMS[1])


def test_curve_is_arbitrage_free():
    curve = DiscountCurve(params=TRUE_PARAMS)
    assert curve.is_arbitrage_free()
    grid = np.linspace(0.0, 30.0, 200)
    discounts = curve.df(grid)
    assert np.all(discounts > 0.0)
    assert np.all(np.diff(discounts) < 0.0)
    assert np.all(curve.forward(grid) > 0.0)


def test_fit_recovers_a_noiseless_curve():
    tenors = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]
    quotes = _synthetic_quotes(TRUE_PARAMS, tenors)
    curve = fit_curve(quotes)
    grid = np.linspace(0.1, 30.0, 120)
    truth = np.exp(-nss_zero(grid, TRUE_PARAMS) * grid)
    assert np.max(np.abs(curve.df(grid) - truth)) < 1e-3


def test_fit_survives_noisy_quotes_and_stays_arbitrage_free():
    rng = np.random.default_rng(7)
    tenors = [0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]
    quotes = _synthetic_quotes(TRUE_PARAMS, tenors)
    noisy = []
    for bond in quotes:
        noisy.append(Bond(**{**bond.__dict__, "dirty_price": bond.dirty_price + rng.normal(0, 0.05)}))
    curve = fit_curve(noisy)
    assert curve.is_arbitrage_free()


def test_inverted_market_still_produces_a_valid_curve():
    inverted = np.array([0.052, -0.020, -0.010, 0.0, 1.2, 7.0])
    tenors = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 30.0]
    curve = fit_curve(_synthetic_quotes(inverted, tenors))
    assert curve.is_arbitrage_free()
