from __future__ import annotations

import io

import pandas as pd
import pytest

from illiquid import schema

BASE = dict(
    instrument_id="X1", as_of="2026-01-15", issue_date="2020-01-15",
    maturity="2030-01-15", coupon=0.05, frequency=2, day_count="30/360",
    currency="USD", rating="A", sector="Industrials", size=500.0, dirty_price=101.5,
)


def _frame(**overrides) -> pd.DataFrame:
    row = {**BASE, **overrides}
    return pd.DataFrame([row])


def _load(tmp_path, df: pd.DataFrame, name="quotes.csv"):
    path = tmp_path / name
    df.to_csv(path, index=False)
    return path


def test_alias_resolution_accepts_vendor_headers(tmp_path):
    df = _frame().rename(columns={"instrument_id": "CUSIP", "dirty_price": "Price",
                                  "maturity": "Maturity Date", "rating": "RTG",
                                  "day_count": "Day Count Basis"})
    bonds = schema.load_quotes(_load(tmp_path, df))
    assert bonds[0].instrument_id == "X1"
    assert bonds[0].rating == "A"
    assert bonds[0].day_count == "30/360"


def test_unknown_column_is_rejected(tmp_path):
    df = _frame()
    df["mystery"] = 1
    with pytest.raises(schema.SchemaError, match="unrecognised column"):
        schema.load_quotes(_load(tmp_path, df))


def test_duplicate_identifier_is_rejected(tmp_path):
    df = pd.concat([_frame(), _frame()], ignore_index=True)
    with pytest.raises(schema.SchemaError, match="duplicate instrument_id"):
        schema.load_quotes(_load(tmp_path, df))


def test_non_finite_price_is_rejected(tmp_path):
    with pytest.raises(schema.SchemaError, match="not finite"):
        schema.load_quotes(_load(tmp_path, _frame(dirty_price="nan")))


def test_missing_rating_is_rejected(tmp_path):
    with pytest.raises(schema.SchemaError, match="outside the supported scale"):
        schema.load_quotes(_load(tmp_path, _frame(rating="")))


def test_unsupported_day_count_is_rejected(tmp_path):
    with pytest.raises(schema.SchemaError, match="unsupported day_count"):
        schema.load_quotes(_load(tmp_path, _frame(day_count="ACT/360")))


def test_maturity_before_as_of_is_rejected(tmp_path):
    with pytest.raises(schema.SchemaError, match="not after as_of"):
        schema.load_quotes(_load(tmp_path, _frame(maturity="2025-01-15")))


def test_unsupported_structure_is_rejected(tmp_path):
    with pytest.raises(schema.SchemaError, match="unsupported term structure"):
        schema.load_quotes(_load(tmp_path, _frame(flags="callable")))


def test_missing_required_field_is_reported(tmp_path):
    df = _frame().drop(columns=["sector"])
    with pytest.raises(schema.SchemaError, match="missing required fields"):
        schema.load_quotes(_load(tmp_path, df))
