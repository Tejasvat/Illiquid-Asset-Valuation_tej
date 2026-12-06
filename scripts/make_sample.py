"""Seeded market simulator used to produce the demo and test data.

Deliberately independent of ``src/illiquid``: the schedules, day counts and
discounting below are a second implementation, so a bug in the engine's
conventions cannot cancel itself out against the data it is scored on.
"""

from __future__ import annotations

import argparse
import calendar
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

PAR = 100.0
RATINGS = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
SECTORS = ("Financials", "Industrials", "Energy", "Utilities", "Technology", "Consumer")
BASE_SPREAD_BP = {"AAA": 35, "AA": 58, "A": 85, "BBB": 140, "BB": 265, "B": 410, "CCC": 690}
#: How much more dispersed an illiquid mark is than a liquid quote for the same
#: tenor and size.  Declared, not fitted.
ILLIQUID_DISPERSION = 1.20


def add_months(day: date, months: int) -> date:
    total = day.year * 12 + day.month - 1 + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    last = calendar.monthrange(year, month)[1]
    return date(year, month, min(day.day, last))


def thirty_360(start: date, end: date) -> float:
    d1, d2 = start.day, end.day
    if d1 == 31:
        d1 = 30
    if d2 == 31 and d1 == 30:
        d2 = 30
    return float((end.year - start.year) * 360 + (end.month - start.month) * 30 + (d2 - d1))


def act_act(start: date, end: date) -> float:
    if start == end:
        return 0.0
    if start.year == end.year:
        return (end - start).days / (366.0 if calendar.isleap(start.year) else 365.0)
    total = (date(start.year + 1, 1, 1) - start).days / (366.0 if calendar.isleap(start.year) else 365.0)
    total += (end - date(end.year, 1, 1)).days / (366.0 if calendar.isleap(end.year) else 365.0)
    return total + (end.year - start.year - 1)


def year_fraction(start: date, end: date, basis: str) -> float:
    if basis == "30/360":
        return thirty_360(start, end) / 360.0
    if basis == "ACT/365F":
        return (end - start).days / 365.0
    return act_act(start, end)


def schedule(maturity: date, frequency: int, as_of: date):
    if frequency == 0:
        return None, ([maturity] if maturity > as_of else [])
    step = 12 // frequency
    dates = []
    current = maturity
    while current > as_of and len(dates) < 400:
        dates.append(current)
        current = add_months(current, -step)
    dates.reverse()
    return current, dates


def accrued(bond: dict) -> float:
    freq = bond["frequency"]
    if freq == 0:
        return 0.0
    previous, dates = schedule(bond["maturity"], freq, bond["as_of"])
    if previous is None or not dates:
        return 0.0
    period = year_fraction(previous, dates[0], bond["day_count"])
    return bond["coupon"] * PAR / freq * (year_fraction(previous, bond["as_of"], bond["day_count"]) / period)


def price_dispersion(tenor: float, size: float) -> float:
    """Dispersion of a fair mark around its model value (price points per 100).

    Identical functional form for liquid quotes and for the illiquid book so that
    the residual scale is learnable from the liquid side; the book carries a
    single declared illiquidity multiplier on top.
    """
    return 0.025 + 0.055 * min(tenor, 12.0) / 12.0 + 0.035 * np.sqrt(500.0 / size)


def nss(t, params) -> np.ndarray:
    b0, b1, b2, b3, t1, t2 = params
    t = np.asarray(t, dtype=float)
    safe = np.clip(t, 1e-9, None)
    e1 = np.exp(-safe / t1)
    e2 = np.exp(-safe / t2)
    f1 = (1.0 - e1) / (safe / t1)
    f2 = f1 - e1
    f3 = (1.0 - e2) / (safe / t2) - e2
    return b0 + b1 * f1 + b2 * f2 + b3 * f3


def fair_clean(bond: dict, curve_params, spread_levels, sector_delta, size_coef) -> float:
    _, dates = schedule(bond["maturity"], bond["frequency"], bond["as_of"])
    if not dates:
        return np.nan
    times = np.array([year_fraction(bond["as_of"], d, bond["day_count"]) for d in dates])
    payment = bond["coupon"] * PAR / bond["frequency"] if bond["frequency"] else 0.0
    amounts = np.full(len(dates), payment)
    amounts[-1] += PAR
    base = spread_levels[bond["rating"]]
    spread = base * (1.0 + 0.10 * (times - 5.0) / 10.0)
    spread = spread + sector_delta.get(bond["sector"], 0.0) + size_coef * (np.log(1000.0) - np.log(bond["size"]))
    dirty = float(np.sum(amounts * np.exp(-(nss(times, curve_params) + spread) * times)))
    return dirty - accrued(bond)


def _curve_params(rng: np.random.Generator, regime: str):
    if regime == "inverted":
        b0 = rng.uniform(0.045, 0.060)
        b1 = rng.uniform(-0.022, -0.008)
        b2 = rng.uniform(-0.020, -0.004)
    elif regime == "lowrate":
        b0 = rng.uniform(-0.002, 0.010)
        b1 = rng.uniform(-0.006, 0.004)
        b2 = rng.uniform(-0.004, 0.006)
    else:
        b0 = rng.uniform(0.030, 0.055)
        b1 = rng.uniform(-0.014, 0.004)
        b2 = rng.uniform(-0.006, 0.012)
    b3 = rng.uniform(-0.006, 0.006)
    t1 = rng.uniform(0.8, 2.5)
    t2 = rng.uniform(6.0, 14.0)
    return (b0, b1, b2, b3, t1, t2)


def _make_bond(rng, as_of, tenor, rating, sector, size, basis, coupon=None):
    frequency = 2
    maturity = add_months(as_of, int(round(tenor * 12)))
    issue = add_months(maturity, -int(round(frequency and 120)))
    if coupon is None:
        coupon = round(rng.uniform(0.015, 0.075), 4)
    return dict(
        as_of=as_of, issue_date=issue, maturity=maturity, coupon=coupon,
        frequency=frequency, day_count=basis, currency="USD",
        rating=rating, sector=sector, size=round(float(size), 1),
    )


def make_market(seed: int, regime: str = "normal", n_govt: int = 20,
                n_corp: int = 1200, n_book: int = 1200, n_large: int = 5000) -> dict:
    rng = np.random.default_rng(seed)
    as_of = date(2026, 11, 30)
    curve_params = _curve_params(rng, regime)

    crisis = 3.2 if regime == "crisis" else 1.0
    spread_levels = {
        r: BASE_SPREAD_BP[r] / 10000.0 * crisis * rng.uniform(0.85, 1.15) for r in RATINGS
    }
    sector_delta = {s: float(rng.normal(0.0, 0.0008)) for s in SECTORS}
    size_coef = float(rng.uniform(0.0009, 0.0016))

    govt_rows = []
    for i in range(n_govt):
        tenor = float(np.round(rng.uniform(0.5, 30.0), 2))
        bond = _make_bond(rng, as_of, tenor, "AAA", "Government", 5000.0, "ACT/ACT")
        bond["coupon"] = round(0.045, 4)
        clean = fair_clean(bond, curve_params, {r: 0.0 for r in RATINGS},
                           {s: 0.0 for s in SECTORS}, 0.0)
        dirty = clean + accrued(bond) + rng.normal(0.0, 0.02)
        govt_rows.append({**bond, "instrument_id": f"GOV{i:03d}", "dirty_price": round(dirty, 6)})

    corp_rows, corp_truth = [], []
    for i in range(n_corp):
        rating = RATINGS[int(rng.integers(0, len(RATINGS)))]
        sector = SECTORS[int(rng.integers(0, len(SECTORS)))]
        tenor = float(np.round(rng.uniform(1.0, 30.0), 2))
        size = float(np.round(rng.uniform(250.0, 2000.0), 1))
        bond = _make_bond(rng, as_of, tenor, rating, sector, size, "30/360")
        clean = fair_clean(bond, curve_params, spread_levels, sector_delta, size_coef)
        clean += rng.normal(0.0, price_dispersion(tenor, size))
        half_spread = rng.uniform(0.012, 0.045)
        dirty = clean + accrued(bond) + rng.uniform(-half_spread, half_spread)
        corp_rows.append({**bond, "instrument_id": f"CORP{i:04d}", "dirty_price": round(dirty, 6)})

    def book_rows(count: int, prefix: str):
        rows, truth_rows = [], []
        for i in range(count):
            rating = RATINGS[int(rng.integers(0, len(RATINGS)))]
            sector = SECTORS[int(rng.integers(0, len(SECTORS)))]
            tenor = float(np.round(rng.uniform(1.5, 25.0), 2))
            size = float(np.round(rng.uniform(150.0, 1500.0), 1))
            bond = _make_bond(rng, as_of, tenor, rating, sector, size, "30/360")
            clean = fair_clean(bond, curve_params, spread_levels, sector_delta, size_coef)
            sigma = ILLIQUID_DISPERSION * price_dispersion(tenor, size)
            clean_true = clean + rng.normal(0.0, sigma)
            days = int(rng.integers(1, 120))
            last_trade = as_of - timedelta(days=days)
            stale_price = clean + rng.normal(0.0, sigma * 1.4)
            rows.append({
                **bond, "instrument_id": f"{prefix}{i:05d}",
                "last_trade_date": last_trade.isoformat(),
                "last_trade_price": round(float(stale_price), 6),
                "days_since_trade": days,
            })
            truth_rows.append({"instrument_id": f"{prefix}{i:05d}", "fair_clean_price": round(float(clean_true), 6)})
        return rows, truth_rows

    book, truth = book_rows(n_book, "BOOK")
    large, large_truth = book_rows(n_large, "BIG") if n_large else ([], [])
    return {
        "govt": pd.DataFrame(govt_rows),
        "corp": pd.DataFrame(corp_rows),
        "book": pd.DataFrame(book),
        "truth": pd.DataFrame(truth),
        "book_large": pd.DataFrame(large),
        "truth_large": pd.DataFrame(large_truth),
        "meta": {"seed": seed, "regime": regime, "curve_params": curve_params},
    }


def write_market(market: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    market["govt"].to_csv(out_dir / "govt_quotes.csv", index=False)
    market["corp"].to_csv(out_dir / "corp_quotes.csv", index=False)
    market["book"].to_csv(out_dir / "book.csv", index=False)
    market["truth"].to_csv(out_dir / "truth.csv", index=False)
    if len(market["book_large"]):
        market["book_large"].to_csv(out_dir / "book_large.csv", index=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="generate a seeded demo market")
    parser.add_argument("--out", default="data")
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--regime", default="normal")
    args = parser.parse_args()
    market = make_market(args.seed, args.regime)
    write_market(market, Path(args.out))
    print(f"wrote {len(market['govt'])} govt quotes, {len(market['corp'])} corp quotes, "
          f"{len(market['book'])} book bonds to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
