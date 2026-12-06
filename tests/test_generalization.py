"""Anti-hardcoding proofs: the engine is exercised on markets generated at test time."""

from __future__ import annotations

import uuid

import numpy as np
import pandas as pd
import pytest

from illiquid import engine, pipeline, schema
from illiquid.curve import fit_curve
from illiquid.credit import fit_spread_surface
from scripts.make_sample import make_market, write_market


def _loads(directory):
    return (
        schema.load_quotes(directory / "govt_quotes.csv"),
        schema.load_quotes(directory / "corp_quotes.csv"),
        schema.load_book(directory / "book.csv"),
    )


def _accuracy(result, truth_frame) -> float:
    truth = dict(zip(truth_frame["instrument_id"], truth_frame["fair_clean_price"]))
    errors = [
        abs(float(result["priced"]["clean"][i]) - truth[bond.instrument_id])
        for i, bond in enumerate(result["bonds"])
    ]
    return float(np.mean(errors))


def _coverage(result, truth_frame, level=0.90) -> float:
    truth = dict(zip(truth_frame["instrument_id"], truth_frame["fair_clean_price"]))
    lo, hi = result["intervals"][level]
    hits = [
        (lo[i] <= truth[bond.instrument_id] <= hi[i])
        for i, bond in enumerate(result["bonds"])
    ]
    return float(np.mean(hits))


@pytest.mark.parametrize("seed,regime", [(101, "normal"), (202, "inverted"), (303, "crisis")])
def test_unseen_markets_hold_the_accuracy_and_coverage_bounds(tmp_path, seed, regime):
    data = make_market(seed=seed, regime=regime, n_govt=16, n_corp=300, n_book=240, n_large=0)
    write_market(data, tmp_path)
    govt, corp, book = _loads(tmp_path)

    result = pipeline.value_market(govt, corp, book, seed=0)

    assert _accuracy(result, data["truth"]) <= 0.30
    assert _coverage(result, data["truth"]) >= 0.80
    assert np.all(np.isfinite(result["priced"]["clean"]))


def test_no_lookup_table_renaming_every_identifier_changes_nothing(market):
    directory, _ = market
    govt, corp, book = _loads(directory)
    base = pipeline.value_market(govt, corp, book, seed=0)["priced"]["clean"]

    renamed = []
    for bond in book:
        renamed.append(
            schema.Bond(**{**bond.__dict__, "instrument_id": str(uuid.uuid4())})
        )
    shuffled = list(reversed(renamed))
    other = pipeline.value_market(govt, corp, shuffled, seed=0)["priced"]["clean"]

    assert np.array_equal(base, other[::-1])


def test_metamorphic_pricing_reacts_to_the_instruments_own_terms(market):
    directory, _ = market
    govt, corp, book = _loads(directory)
    curve = fit_curve(govt)
    surface = fit_spread_surface(corp, curve)
    bond = book[0]

    base = engine.price_one(bond, curve, surface)
    richer = schema.Bond(**{**bond.__dict__, "coupon": bond.coupon + 0.01})
    longer = schema.Bond(**{**bond.__dict__, "maturity": pd.Timestamp(bond.maturity) + pd.DateOffset(years=3)})
    longer = schema.Bond(**{**longer.__dict__, "maturity": longer.maturity.date()})

    assert engine.price_one(richer, curve, surface) > base
    assert engine.price_one(longer, curve, surface) != pytest.approx(base, abs=1e-6)


def test_leave_one_bucket_out_falls_back_to_the_rating_ladder(tmp_path):
    data = make_market(seed=77, n_govt=16, n_corp=360, n_book=120, n_large=0)
    write_market(data, tmp_path)
    govt, corp, book = _loads(tmp_path)

    trimmed = [b for b in corp if b.rating != "BBB"]
    assert len(trimmed) < len(corp)
    curve = fit_curve(govt)
    surface = fit_spread_surface(trimmed, curve)

    assert "BBB" not in surface.curves
    assert surface.is_fallback_bucket("BBB")
    grid = np.array([1.0, 3.0, 5.0, 10.0, 20.0])
    bbb = surface.base_spread("BBB", grid)
    if "A" in surface.curves and "BB" in surface.curves:
        tight = surface.base_spread("A", grid)
        wide = surface.base_spread("BB", grid)
        assert np.all(bbb >= np.minimum(tight, wide) - 1e-12)
        assert np.all(bbb <= np.maximum(tight, wide) + 1e-12)

    priced = engine.price_book(book, curve, surface)
    assert np.all(np.isfinite(priced["clean"]))
    assert np.all(priced["clean"] > 0.0)


def test_pricing_is_independent_of_row_order(market):
    directory, _ = market
    govt, corp, book = _loads(directory)
    forward = pipeline.value_market(govt, corp, book, seed=0)["priced"]["clean"]
    backward = pipeline.value_market(govt, list(reversed(corp)), book, seed=0)["priced"]["clean"]
    # the calibration split follows row order, so the surfaces must still agree closely
    assert np.max(np.abs(forward - backward)) < 0.5
