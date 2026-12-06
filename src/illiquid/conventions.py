"""Financial conventions: day counts, coupon schedules, accrued interest.

These are market rules (fixed arithmetic), not fitted parameters.
"""

from __future__ import annotations

import calendar
from datetime import date

from illiquid.constants import BASIS_30_360, BASIS_ACT, MAX_COUPON_PERIODS, PAR


def is_month_end(day: date) -> bool:
    return day.day == calendar.monthrange(day.year, day.month)[1]


def add_months(day: date, months: int) -> date:
    """Shift by whole months, clamping to the end of the target month (EOM rule)."""
    total = (day.year * 12 + day.month - 1) + months
    year, month_index = divmod(total, 12)
    month = month_index + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(day.day, last_day))


def thirty_360_us(start: date, end: date) -> float:
    """US 30/360 (NASD) day count between two dates."""
    d1, d2 = start.day, end.day
    if is_month_end(start) and start.month == 2 and is_month_end(end) and end.month == 2:
        d2 = 30
    if is_month_end(start) and start.month == 2:
        d1 = 30
    if d2 == 31 and d1 >= 30:
        d2 = 30
    if d1 == 31:
        d1 = 30
    return float((end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1))


def act_act_isda(start: date, end: date) -> float:
    """ACT/ACT (ISDA) year fraction, split across calendar years."""
    if start == end:
        return 0.0
    if start.year == end.year:
        return (end - start).days / _year_length(start.year)
    fraction = (date(start.year + 1, 1, 1) - start).days / _year_length(start.year)
    fraction += (end - date(end.year, 1, 1)).days / _year_length(end.year)
    fraction += float(end.year - start.year - 1)
    return fraction


def _year_length(year: int) -> float:
    return 366.0 if calendar.isleap(year) else 365.0


def year_fraction(start: date, end: date, day_count: str) -> float:
    if day_count == "30/360":
        return thirty_360_us(start, end) / BASIS_30_360
    if day_count == "ACT/365F":
        return (end - start).days / BASIS_ACT
    if day_count == "ACT/ACT":
        return act_act_isda(start, end)
    raise ValueError(f"unsupported day_count {day_count!r}")


def coupon_schedule(maturity: date, frequency: int, as_of: date) -> tuple[date | None, list[date]]:
    """Return ``(previous_coupon_date, dates_after_as_of)`` for one instrument.

    Dates are generated backwards from maturity so the final coupon always lands
    exactly on the stated maturity date.
    """
    if frequency == 0:
        return None, ([maturity] if maturity > as_of else [])

    step = 12 // frequency
    dates: list[date] = []
    current = maturity
    guard = 0
    while current > as_of and guard < MAX_COUPON_PERIODS:
        dates.append(current)
        current = add_months(current, -step)
        guard += 1
    if guard >= MAX_COUPON_PERIODS:  # pragma: no cover - defensive
        raise ValueError("coupon schedule exceeded the period guard")
    dates.reverse()
    previous = current
    return previous, dates


def accrued_interest(bond, as_of: date | None = None) -> float:
    """Accrued interest per 100 face, on the bond's own day-count basis."""
    as_of = as_of or bond.as_of
    if bond.frequency == 0:
        return 0.0
    previous, dates = coupon_schedule(bond.maturity, bond.frequency, as_of)
    if previous is None or not dates:
        return 0.0
    nxt = dates[0]
    period = year_fraction(previous, nxt, bond.day_count)
    if period <= 0.0:  # pragma: no cover - defensive
        return 0.0
    elapsed = year_fraction(previous, as_of, bond.day_count)
    return bond.coupon * PAR / bond.frequency * (elapsed / period)


def cashflows(bond, as_of: date | None = None) -> tuple[list[float], list[float]]:
    """Return ``(times_in_years, amounts_per_100_face)`` after ``as_of``."""
    as_of = as_of or bond.as_of
    _, dates = coupon_schedule(bond.maturity, bond.frequency, as_of)
    times: list[float] = []
    amounts: list[float] = []
    coupon_payment = bond.coupon * PAR / bond.frequency if bond.frequency else 0.0
    for when in dates:
        times.append(year_fraction(as_of, when, bond.day_count))
        amounts.append(coupon_payment)
    if not times:  # matured on or before as_of
        return [], []
    amounts[-1] += PAR
    return times, amounts


def bond_flows(bond, as_of: date | None = None):
    """One-pass ``(times, amounts, accrued)`` for a bond."""
    as_of = as_of or bond.as_of
    previous, dates = coupon_schedule(bond.maturity, bond.frequency, as_of)
    if not dates:
        return [], [], 0.0
    times = [year_fraction(as_of, when, bond.day_count) for when in dates]
    payment = bond.coupon * PAR / bond.frequency if bond.frequency else 0.0
    amounts = [payment] * len(dates)
    amounts[-1] += PAR
    accrued = 0.0
    if bond.frequency and previous is not None:
        period = year_fraction(previous, dates[0], bond.day_count)
        if period > 0.0:
            accrued = payment * (year_fraction(previous, as_of, bond.day_count) / period)
    return times, amounts, accrued


def tenor_years(as_of: date, maturity: date) -> float:
    return (maturity - as_of).days / BASIS_ACT
