"""Input contract, column-alias resolution and strict validation.

The engine is data-agnostic: any file whose columns resolve to the canonical
schema below is accepted.  Alias resolution is purely structural (a name lookup
from a vendor spelling to a canonical field); no value table, no instrument
lookup, no defaults derived from a shipped sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Iterable

import pandas as pd

DAY_COUNTS = ("30/360", "ACT/365F", "ACT/ACT")
FREQUENCIES = (0, 1, 2, 4, 12)
SUPPORTED_FLAGS = ("bullet",)

#: Ordering of the rating scale.  This is a market convention (an ordinal index),
#: not a table of values: the engine only ever indexes fitted vectors with it.
RATING_SCALE = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC")
RATING_ORDINAL = {name: index + 1 for index, name in enumerate(RATING_SCALE)}

#: Canonical field -> accepted header spellings (case/space/underscore insensitive).
ALIASES: dict[str, tuple[str, ...]] = {
    "instrument_id": ("instrument_id", "cusip", "isin", "id", "bond_id", "security_id"),
    "as_of": ("as_of", "asof", "valuation_date", "date", "pricing_date"),
    "issue_date": ("issue_date", "issued", "issue"),
    "maturity": ("maturity", "maturity_date", "maturitydate", "mat"),
    "coupon": ("coupon", "coupon_rate", "cpn", "coupon_pct"),
    "frequency": ("frequency", "freq", "cpn_freq", "cpnfreq", "coupon_freq", "couponfreq",
                  "coupon_frequency", "payment_frequency", "pay_frequency",
                  "payments_per_year", "coupons_per_year"),
    "day_count": ("day_count", "daycount", "day_count_basis", "basis"),
    "currency": ("currency", "ccy"),
    "rating": ("rating", "rtg", "agency_rating", "credit_rating"),
    "sector": ("sector", "industry", "sector_group"),
    "size": ("size", "amount_outstanding", "outstanding", "notional"),
    "dirty_price": ("dirty_price", "price_dirty", "price", "mid_price", "dirty"),
    "last_trade_date": ("last_trade_date", "last_trade"),
    "last_trade_price": ("last_trade_price", "last_price", "last_clean_price"),
    "days_since_trade": ("days_since_trade", "staleness_days", "days_quoted"),
    "fair_clean_price": ("fair_clean_price", "truth", "target", "label"),
    "flags": ("flags", "term_flags", "structure"),
}

REQUIRED_QUOTE_FIELDS = (
    "instrument_id", "as_of", "issue_date", "maturity", "coupon", "frequency",
    "day_count", "currency", "rating", "sector", "size", "dirty_price",
)
REQUIRED_BOOK_FIELDS = (
    "instrument_id", "as_of", "issue_date", "maturity", "coupon", "frequency",
    "day_count", "currency", "rating", "sector", "size",
)


class SchemaError(ValueError):
    """Raised on any input that cannot be priced unambiguously."""


def _normalise(name: str) -> str:
    return "".join(ch for ch in str(name).strip().lower() if ch.isalnum())


_LOOKUP = {
    _normalise(alias): canonical
    for canonical, aliases in ALIASES.items()
    for alias in aliases
}


def resolve_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map arbitrary vendor headers onto the canonical schema."""
    mapping: dict[str, str] = {}
    seen: dict[str, str] = {}
    for column in df.columns:
        canonical = _LOOKUP.get(_normalise(column))
        if canonical is None:
            raise SchemaError(f"unrecognised column {column!r}: no canonical field matches")
        if canonical in seen:
            raise SchemaError(
                f"columns {seen[canonical]!r} and {column!r} both resolve to {canonical!r}"
            )
        seen[canonical] = column
        mapping[column] = canonical
    return df.rename(columns=mapping)


def _to_date(value, field_name: str) -> date:
    try:
        stamp = pd.Timestamp(value)
    except Exception as exc:  # pragma: no cover - defensive
        raise SchemaError(f"{field_name}: cannot parse date {value!r}") from exc
    if pd.isna(stamp):
        raise SchemaError(f"{field_name}: missing date")
    return stamp.date()


def _to_float(value, field_name: str, index: int) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise SchemaError(f"row {index}: {field_name} is not numeric ({value!r})") from exc
    if not math.isfinite(out):
        raise SchemaError(f"row {index}: {field_name} is not finite ({value!r})")
    return out


@dataclass(frozen=True)
class Bond:
    """Static terms of one instrument plus, for quotes, its observed price."""

    instrument_id: str
    as_of: date
    issue_date: date
    maturity: date
    coupon: float           # annual rate as a decimal fraction (0.0475 = 4.75%)
    frequency: int
    day_count: str
    currency: str
    rating: str
    sector: str
    size: float
    dirty_price: float | None = None
    last_trade_date: date | None = None
    last_trade_price: float | None = None
    flags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def rating_ordinal(self) -> int:
        return RATING_ORDINAL[self.rating]

    @property
    def days_since_trade(self) -> float:
        if self.last_trade_date is None:
            return 0.0
        return float((self.as_of - self.last_trade_date).days)


def _validate_common(row: pd.Series, index: int, flags: tuple[str, ...]) -> dict:
    as_of = _to_date(row["as_of"], "as_of")
    issue = _to_date(row["issue_date"], "issue_date")
    maturity = _to_date(row["maturity"], "maturity")
    if maturity <= as_of:
        raise SchemaError(f"row {index}: maturity {maturity} is not after as_of {as_of}")
    if issue >= maturity:
        raise SchemaError(f"row {index}: issue_date {issue} is not before maturity {maturity}")
    frequency = int(_to_float(row["frequency"], "frequency", index))
    if frequency not in FREQUENCIES:
        raise SchemaError(f"row {index}: unsupported frequency {frequency}")
    day_count = str(row["day_count"]).strip().upper()
    if day_count not in DAY_COUNTS:
        raise SchemaError(f"row {index}: unsupported day_count {row['day_count']!r}")
    coupon = _to_float(row["coupon"], "coupon", index)
    if coupon < 0.0:
        raise SchemaError(f"row {index}: negative coupon {coupon}")
    rating = str(row["rating"]).strip().upper()
    if rating not in RATING_ORDINAL:
        raise SchemaError(f"row {index}: rating {rating!r} outside the supported scale")
    size = _to_float(row["size"], "size", index)
    if size <= 0.0:
        raise SchemaError(f"row {index}: non-positive size {size}")
    instrument_id = str(row["instrument_id"]).strip()
    if not instrument_id:
        raise SchemaError(f"row {index}: empty instrument_id")
    unknown = set(flags) - set(SUPPORTED_FLAGS)
    if unknown:
        raise SchemaError(
            f"row {index}: unsupported term structure {sorted(unknown)}; "
            "refusing to price an instrument whose cash flows we cannot model"
        )
    return dict(
        instrument_id=instrument_id,
        as_of=as_of,
        issue_date=issue,
        maturity=maturity,
        coupon=coupon,
        frequency=frequency,
        day_count=day_count,
        currency=str(row["currency"]).strip().upper(),
        rating=rating,
        sector=str(row["sector"]).strip(),
        size=size,
        flags=flags,
    )


def _parse_flags(value) -> tuple[str, ...]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ("bullet",)
    text = str(value).strip()
    if not text:
        return ("bullet",)
    return tuple(sorted({part.strip().lower() for part in text.replace(";", ",").split(",") if part.strip()}))


def load_quotes(path: str | Path) -> list[Bond]:
    """Load liquid quotes used to fit the curve and the credit surface."""
    df = resolve_columns(pd.read_csv(path))
    missing = [f for f in REQUIRED_QUOTE_FIELDS if f not in df.columns]
    if missing:
        raise SchemaError(f"quotes file is missing required fields: {missing}")
    bonds: list[Bond] = []
    seen: set[str] = set()
    for index, row in df.iterrows():
        flags = _parse_flags(row.get("flags"))
        payload = _validate_common(row, index, flags)
        if payload["instrument_id"] in seen:
            raise SchemaError(f"row {index}: duplicate instrument_id {payload['instrument_id']!r}")
        seen.add(payload["instrument_id"])
        price = _to_float(row["dirty_price"], "dirty_price", index)
        if price <= 0.0:
            raise SchemaError(f"row {index}: non-positive dirty_price {price}")
        bonds.append(Bond(dirty_price=price, **payload))
    if not bonds:
        raise SchemaError("quotes file contains no rows")
    return bonds


def load_book(path: str | Path) -> list[Bond]:
    """Load the illiquid instruments to value."""
    df = resolve_columns(pd.read_csv(path))
    missing = [f for f in REQUIRED_BOOK_FIELDS if f not in df.columns]
    if missing:
        raise SchemaError(f"book file is missing required fields: {missing}")
    bonds: list[Bond] = []
    seen: set[str] = set()
    for index, row in df.iterrows():
        flags = _parse_flags(row.get("flags"))
        payload = _validate_common(row, index, flags)
        if payload["instrument_id"] in seen:
            raise SchemaError(f"row {index}: duplicate instrument_id {payload['instrument_id']!r}")
        seen.add(payload["instrument_id"])
        last_date = row.get("last_trade_date")
        trade_date = None
        if last_date is not None and not (isinstance(last_date, float) and math.isnan(last_date)) and str(last_date).strip():
            trade_date = _to_date(last_date, "last_trade_date")
        trade_price = row.get("last_trade_price")
        clean = None
        if trade_price is not None and not (isinstance(trade_price, float) and math.isnan(trade_price)) and str(trade_price).strip():
            clean = _to_float(trade_price, "last_trade_price", index)
        bonds.append(Bond(last_trade_date=trade_date, last_trade_price=clean, **payload))
    if not bonds:
        raise SchemaError("book file contains no rows")
    return bonds


def load_truth(path: str | Path) -> dict[str, float]:
    """Load reference clean prices.  Only ``evaluate`` is allowed to call this."""
    df = resolve_columns(pd.read_csv(path))
    missing = [f for f in ("instrument_id", "fair_clean_price") if f not in df.columns]
    if missing:
        raise SchemaError(f"truth file is missing required fields: {missing}")
    return {
        str(row["instrument_id"]).strip(): float(row["fair_clean_price"])
        for _, row in df.iterrows()
    }


def dedupe_ids(bonds: Iterable[Bond]) -> list[str]:
    return [b.instrument_id for b in bonds]
