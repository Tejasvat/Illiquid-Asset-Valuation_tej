from __future__ import annotations

from datetime import date

from illiquid import conventions as cv
from illiquid.schema import Bond


def _bond(maturity, coupon=0.05, frequency=2, day_count="30/360", as_of=date(2026, 1, 15)):
    return Bond(
        instrument_id="T", as_of=as_of, issue_date=date(2010, 1, 1), maturity=maturity,
        coupon=coupon, frequency=frequency, day_count=day_count, currency="USD",
        rating="A", sector="Industrials", size=500.0,
    )


def test_thirty_360_us_month_end_rules():
    assert cv.thirty_360_us(date(2019, 2, 28), date(2019, 3, 31)) == 30.0
    assert cv.thirty_360_us(date(2019, 1, 31), date(2019, 2, 28)) == 28.0
    assert cv.thirty_360_us(date(2020, 2, 29), date(2021, 2, 28)) == 360.0


def test_act_act_full_year_is_one():
    assert cv.year_fraction(date(2024, 1, 1), date(2025, 1, 1), "ACT/ACT") == 1.0
    assert abs(cv.year_fraction(date(2024, 3, 1), date(2024, 9, 1), "ACT/ACT") - 184 / 366) < 1e-12


def test_act_365f_is_day_fraction_over_365():
    assert cv.year_fraction(date(2026, 1, 1), date(2026, 12, 31), "ACT/365F") == 364 / 365


def test_schedule_lands_exactly_on_maturity():
    bond = _bond(date(2031, 8, 31))
    _, dates = cv.coupon_schedule(bond.maturity, bond.frequency, bond.as_of)
    assert dates[-1] == date(2031, 8, 31)
    assert all(d.day in (29, 30, 31, 28) for d in dates)
    gaps = [(dates[i + 1] - dates[i]).days for i in range(len(dates) - 1)]
    assert max(gaps) - min(gaps) <= 3  # semi-annual spacing with month-length variation


def test_accrued_is_zero_on_a_coupon_date():
    bond = _bond(date(2031, 1, 15))
    assert cv.accrued_interest(bond) == 0.0


def test_accrued_is_half_a_coupon_mid_period():
    bond = _bond(date(2031, 1, 15), coupon=0.06)
    mid = _bond(date(2031, 1, 15), coupon=0.06, as_of=date(2026, 4, 15))
    assert abs(cv.accrued_interest(mid) - 1.5) < 1e-9


def test_zero_coupon_has_one_cash_flow_of_par():
    bond = _bond(date(2036, 1, 15), coupon=0.0, frequency=0)
    times, amounts = cv.cashflows(bond)
    assert len(times) == 1
    assert amounts[0] == 100.0
    assert cv.accrued_interest(bond) == 0.0


def test_leap_day_maturity_is_handled():
    bond = _bond(date(2028, 2, 29))
    times, amounts = cv.cashflows(bond)
    assert len(times) == len(amounts) > 0
