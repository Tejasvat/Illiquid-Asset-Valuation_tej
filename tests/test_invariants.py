from __future__ import annotations

import numpy as np

from illiquid import engine, pipeline, schema
from illiquid import report as rp


def _loads(directory):
    return (
        schema.load_quotes(directory / "govt_quotes.csv"),
        schema.load_quotes(directory / "corp_quotes.csv"),
        schema.load_book(directory / "book.csv"),
    )


def test_identical_inputs_produce_bit_identical_output(market):
    directory, _ = market
    govt, corp, book = _loads(directory)
    first = pipeline.value_market(govt, corp, book, seed=0)
    second = pipeline.value_market(govt, corp, book, seed=0)
    assert np.array_equal(first["priced"]["clean"], second["priced"]["clean"])
    for level in first["intervals"]:
        assert np.array_equal(first["intervals"][level][0], second["intervals"][level][0])
        assert np.array_equal(first["intervals"][level][1], second["intervals"][level][1])


def test_fitted_curve_respects_no_arbitrage(market):
    directory, _ = market
    govt, _, _ = _loads(directory)
    from illiquid.curve import fit_curve

    curve = fit_curve(govt)
    assert curve.is_arbitrage_free()
    grid = np.linspace(0.0, 30.0, 240)
    discounts = curve.df(grid)
    assert abs(float(discounts[0]) - 1.0) < 1e-12
    assert np.all(np.diff(discounts) < 0.0)


def test_clean_prices_lie_inside_their_yield_bracket(market):
    directory, _ = market
    govt, corp, book = _loads(directory)
    result = pipeline.value_market(govt, corp, book, seed=0)
    curve, surface = result["curve"], result["surface"]
    for i, bond in enumerate(book[:40]):
        low, high = engine.price_bracket(bond, curve, surface)
        assert low - 1e-6 <= result["priced"]["clean"][i] <= high + 1e-6


def test_intervals_contain_the_point_estimate(market):
    directory, _ = market
    govt, corp, book = _loads(directory)
    result = pipeline.value_market(govt, corp, book, seed=0)
    point = result["centre"]
    for level, (lo, hi) in result["intervals"].items():
        assert np.all(lo <= point), level
        assert np.all(hi >= point), level


def test_interval_width_is_adaptive_not_constant(market):
    directory, _ = market
    govt, corp, book = _loads(directory)
    result = pipeline.value_market(govt, corp, book, seed=0)
    lo, hi = result["intervals"][0.90]
    widths = hi - lo
    assert np.std(widths) > 0.0
    assert rp.width_tenor_dependence(widths, result["priced"]["tenor"]) > 0.0


def test_wider_intervals_at_higher_confidence(market):
    directory, _ = market
    govt, corp, book = _loads(directory)
    result = pipeline.value_market(govt, corp, book, seed=0)
    widths = {level: float(np.mean(hi - lo)) for level, (lo, hi) in result["intervals"].items()}
    assert widths[0.80] < widths[0.90] < widths[0.95]
