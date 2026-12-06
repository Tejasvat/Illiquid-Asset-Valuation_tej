from __future__ import annotations

from datetime import date

import numpy as np
import pytest

from illiquid import conventions as cv
from illiquid import engine
from illiquid.curve import DiscountCurve
from illiquid.credit import SpreadSurface
from illiquid.schema import Bond

AS_OF = date(2026, 1, 15)
FLAT = 0.05


def _flat_curve() -> DiscountCurve:
    return DiscountCurve(params=np.array([FLAT, 0.0, 0.0, 0.0, 1.0, 2.0]))


def _surface() -> SpreadSurface:
    return SpreadSurface(
        curves={"AAA": np.array([0.0, 0.0, 0.0, 0.0, 1.0, 2.0])},
        sector_names=["Government"],
        coef=np.zeros(3),
        quote_counts={"AAA": 10},
        hit_rate=1.0,
    )


def _bond(maturity, coupon, frequency=2, day_count="30/360", rating="AAA", instrument_id="B1"):
    return Bond(
        instrument_id=instrument_id, as_of=AS_OF, issue_date=date(2000, 1, 15),
        maturity=maturity, coupon=coupon, frequency=frequency, day_count=day_count,
        currency="USD", rating=rating, sector="Government", size=500.0,
    )


def test_zero_coupon_equals_par_times_discount_factor():
    bond = _bond(date(2036, 1, 15), 0.0, frequency=0)
    curve = _flat_curve()
    year_fraction = cv.year_fraction(AS_OF, bond.maturity, bond.day_count)
    expected = 100.0 * float(curve.df(year_fraction))
    assert engine.price_one(bond, curve, _surface()) == pytest.approx(expected, abs=1e-10)


def test_par_bond_prices_to_one_hundred():
    curve = _flat_curve()
    coupon = 2.0 * (np.exp(FLAT * 0.5) - 1.0)
    bond = _bond(date(2036, 1, 15), coupon, day_count="30/360")
    assert engine.price_one(bond, curve, _surface()) == pytest.approx(100.0, abs=1e-9)


def test_ytm_round_trip_is_exact():
    bond = _bond(date(2036, 1, 15), 0.043)
    curve = _flat_curve()
    clean = engine.price_one(bond, curve, _surface())
    ytm = engine.ytm_from_clean(clean, bond)
    assert engine.reprice_from_ytm(ytm, bond) == pytest.approx(clean, abs=1e-9)


def test_price_decreases_monotonically_in_spread():
    bond = _bond(date(2036, 1, 15), 0.06)
    prices = []
    for spread in (0.0, 0.005, 0.01, 0.02, 0.05):
        surface = SpreadSurface(
            curves={"AAA": np.array([spread, 0.0, 0.0, 0.0, 1.0, 2.0])},
            sector_names=["Government"], coef=np.zeros(3),
            quote_counts={"AAA": 10}, hit_rate=1.0,
        )
        prices.append(engine.price_one(bond, _flat_curve(), surface))
    assert all(a > b for a, b in zip(prices, prices[1:]))


def test_price_stays_inside_the_yield_bracket():
    bond = _bond(date(2041, 1, 15), 0.07)
    curve = _flat_curve()
    surface = _surface()
    clean = engine.price_one(bond, curve, surface)
    low, high = engine.price_bracket(bond, curve, surface)
    assert low - 1e-9 <= clean <= high + 1e-9


def test_dirty_and_clean_are_consistent():
    bond = _bond(date(2036, 1, 15), 0.05)
    clean = engine.price_one(bond, _flat_curve(), _surface())
    accrued = cv.accrued_interest(bond)
    assert engine.clean_to_dirty(clean, bond) - accrued == pytest.approx(clean)


def test_book_pricing_matches_single_bond_pricing():
    bonds = [_bond(date(2036, 1, 15), 0.05, instrument_id=f"B{i}") for i in range(4)]
    curve, surface = _flat_curve(), _surface()
    batch = engine.price_book(bonds, curve, surface)["clean"]
    single = [engine.price_one(b, curve, surface) for b in bonds]
    assert np.allclose(batch, single, atol=1e-10)
