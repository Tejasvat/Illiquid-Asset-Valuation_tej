from __future__ import annotations

from datetime import date

import numpy as np

from illiquid import conventions as cv
from illiquid import engine
from illiquid.curve import DiscountCurve
from illiquid.credit import SpreadSurface
from illiquid.schema import Bond

AS_OF = date(2026, 11, 30)


def _curve(level: float = 0.04) -> DiscountCurve:
    return DiscountCurve(params=np.array([level, 0.0, 0.0, 0.0, 1.0, 2.0]))


def _surface(spread: float = 0.01) -> SpreadSurface:
    return SpreadSurface(
        curves={"BBB": np.array([spread, 0.0, 0.0, 0.0, 1.0, 2.0])},
        sector_names=["Industrials"], coef=np.zeros(3),
        quote_counts={"BBB": 8}, hit_rate=1.0,
    )


def _bond(maturity, coupon=0.05, frequency=2, day_count="30/360", instrument_id="E1"):
    return Bond(
        instrument_id=instrument_id, as_of=AS_OF, issue_date=date(2000, 1, 1),
        maturity=maturity, coupon=coupon, frequency=frequency, day_count=day_count,
        currency="USD", rating="BBB", sector="Industrials", size=250.0,
    )


def test_bond_maturing_in_three_days_prices_cleanly():
    bond = _bond(date(2026, 12, 3), coupon=0.06)
    times, amounts = cv.cashflows(bond)
    assert len(times) == 1
    price = engine.price_one(bond, _curve(), _surface())
    assert np.isfinite(price)
    assert 95.0 < price < 101.0


def test_hundred_year_tenor_prices_finitely():
    bond = _bond(date(2126, 11, 30), coupon=0.05)
    price = engine.price_one(bond, _curve(), _surface())
    assert np.isfinite(price)
    assert price > 0.0


def test_leap_day_coupon_prices_cleanly():
    bond = _bond(date(2028, 2, 29), coupon=0.04)
    times, amounts = cv.cashflows(bond)
    assert len(times) == len(amounts) >= 2
    assert np.isfinite(engine.price_one(bond, _curve(), _surface()))


def test_negative_rate_curve_produces_finite_prices():
    bond = _bond(date(2036, 11, 30), coupon=0.01)
    price = engine.price_one(bond, _curve(level=-0.004), _surface(spread=0.008))
    assert np.isfinite(price)
    assert price > 100.0  # discount factors above one


def test_zero_coupon_schedule_has_no_accrued_interest():
    bond = _bond(date(2036, 11, 30), coupon=0.0, frequency=0)
    assert cv.accrued_interest(bond) == 0.0
    assert np.isfinite(engine.price_one(bond, _curve(), _surface()))


def test_bucket_without_liquid_quotes_falls_back_to_the_nearest_curve():
    surface = SpreadSurface(
        curves={"A": np.array([0.008, 0.0, 0.0, 0.0, 1.0, 2.0])},
        sector_names=["Industrials"], coef=np.zeros(3),
        quote_counts={"A": 12}, hit_rate=1.0,
    )
    assert surface.is_fallback_bucket("CCC")
    spread = surface.base_spread("CCC", np.array([1.0, 5.0, 10.0]))
    assert np.allclose(spread, 0.008)


def test_missing_cash_flows_raise_rather_than_price_a_matured_bond():
    bond = _bond(date(2026, 11, 30), coupon=0.05)
    try:
        engine.price_one(bond, _curve(), _surface())
    except ValueError as exc:
        assert "cash flow" in str(exc)
    else:  # a bond maturing today has no future flow: it must not be priced
        raise AssertionError("matured bond was priced instead of rejected")
