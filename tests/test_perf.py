from __future__ import annotations

import time

import numpy as np

from illiquid import engine, schema
from illiquid.curve import fit_curve
from illiquid.credit import fit_spread_surface


def test_five_thousand_bonds_price_in_under_two_seconds(large_book):
    directory, _ = large_book
    govt = schema.load_quotes(directory / "govt_quotes.csv")
    corp = schema.load_quotes(directory / "corp_quotes.csv")
    book = schema.load_book(directory / "book_large.csv")
    assert len(book) == 5000

    curve = fit_curve(govt)
    surface = fit_spread_surface(corp, curve)

    started = time.perf_counter()
    priced = engine.price_book(book, curve, surface)
    elapsed = time.perf_counter() - started

    assert elapsed < 2.0
    assert np.all(np.isfinite(priced["clean"]))
