"""End-to-end valuation pipeline: fit, calibrate, price, report."""

from __future__ import annotations

import zlib

import numpy as np

from illiquid import conventions as cv
from illiquid import engine, schema
from illiquid.calibration import fit_scale, predict_scale
from illiquid.constants import (
    CALIBRATION_FRACTION,
    CONFIDENCE_LEVELS,
    MIN_QUOTES_PER_BUCKET,
)
from illiquid.curve import fit_curve
from illiquid.credit import fit_spread_surface
from illiquid.schema import RATING_SCALE
from illiquid.uncertainty import ConformalCalibrator

#: Fraction of the held-out block used to fit the adaptive scale model; the rest
#: calibrates the conformal quantile.  The two must be disjoint or the quantile
#: is computed on residuals the scale model has already seen.
SCALE_SHARE_OF_HOLDOUT = 0.40

#: Sign prior for the scale model, in the order of ``_features``: the intercept is
#: free, uncertainty rises with tenor and with rating ordinal, falls with issue
#: size and with the number of liquid quotes in the bucket, and rises when the
#: bucket has no curve of its own.  Magnitudes are still fitted by the LP.
SCALE_LOWER = np.array([-np.inf, 0.0, 0.0, -np.inf, -np.inf, 0.0])
SCALE_UPPER = np.array([np.inf, np.inf, np.inf, 0.0, 0.0, np.inf])


def _features(bond, surface) -> np.ndarray:
    tenor = max(cv.tenor_years(bond.as_of, bond.maturity), 1e-6)
    count = surface.quote_count(bond.rating)
    return np.array(
        [
            1.0,
            np.log(tenor),
            bond.rating_ordinal / len(RATING_SCALE),
            np.log(max(bond.size, 1.0) / 1000.0),
            np.log1p(count),
            1.0 if surface.is_fallback_bucket(bond.rating) else 0.0,
        ],
        dtype=float,
    )


def _split(bonds, calibration_fraction: float, seed: int):
    """Split the liquid quotes on a stable key, so the result cannot depend on row order.

    Hashing ``seed|instrument_id`` means the same instrument lands in the same
    block whatever the file order, and the same input always reproduces the same
    split.
    """
    keys = np.array(
        [zlib.crc32(f"{seed}|{bond.instrument_id}".encode()) for bond in bonds],
        dtype=np.int64,
    )
    order = np.argsort(keys, kind="stable")
    n = order.size
    held = int(round(n * calibration_fraction))
    scale_n = int(round(held * SCALE_SHARE_OF_HOLDOUT))
    return order[: n - held], order[n - held: n - held + scale_n], order[n - held + scale_n:]


def value_market(govt_quotes, corp_quotes, book, seed: int = 0,
                 levels=CONFIDENCE_LEVELS, mondrian: bool = True) -> dict:
    """Value every bond in ``book`` and return prices, intervals and fit metadata."""
    curve = fit_curve(govt_quotes)
    fit_idx, scale_idx, conf_idx = _split(corp_quotes, CALIBRATION_FRACTION, seed)
    surface = fit_spread_surface([corp_quotes[i] for i in fit_idx], curve)

    scale_bonds = [corp_quotes[i] for i in scale_idx]
    conf_bonds = [corp_quotes[i] for i in conf_idx]
    if not scale_bonds or not conf_bonds:
        raise ValueError("not enough liquid corporate quotes to calibrate the intervals")

    # Fit the median residual, not the extreme quantile: the shape of the
    # dispersion surface is far better identified at the median, and the
    # conformal quantile supplies the level multiplier afterwards.
    level_for_scale = 0.5

    def observed_clean(bond) -> float:
        return bond.dirty_price - cv.accrued_interest(bond)

    scale_priced = engine.price_book(scale_bonds, curve, surface)
    scale_observed = np.array([observed_clean(b) for b in scale_bonds])
    signed = scale_priced["clean"] - scale_observed

    # A bucket whose fitted spread curve is slightly off prices every bond in
    # that bucket with the same sign of error; that systematic component is what
    # breaks per-bucket coverage of a marginal interval.  Estimate it on the
    # scale split (which never touches the conformal quantile) and subtract it.
    global_bias = float(np.mean(signed))
    bias: dict[str, float] = {}
    for rating in {b.rating for b in scale_bonds}:
        mask = np.array([b.rating == rating for b in scale_bonds])
        if mask.sum() >= 2:
            bias[rating] = float(np.mean(signed[mask]))

    def bias_of(rating: str) -> float:
        return bias.get(rating, global_bias)

    scale_features = np.vstack([_features(b, surface) for b in scale_bonds])
    theta = fit_scale(scale_features, np.abs(signed), level_for_scale,
                      lower=SCALE_LOWER, upper=SCALE_UPPER)

    conf_priced = engine.price_book(conf_bonds, curve, surface)
    conf_observed = np.array([observed_clean(b) for b in conf_bonds])
    conf_bias = np.array([bias_of(b.rating) for b in conf_bonds])
    conf_residuals = np.abs(conf_priced["clean"] - conf_bias - conf_observed)
    conf_features = np.vstack([_features(b, surface) for b in conf_bonds])
    conf_scale = predict_scale(conf_features, theta)
    conf_groups = [b.rating for b in conf_bonds]

    calibrator = ConformalCalibrator(levels=levels, mondrian=mondrian)
    calibrator.fit(conf_residuals, conf_scale, conf_groups)

    priced = engine.price_book(book, curve, surface)
    book_bias = np.array([bias_of(b.rating) for b in book])
    centre = priced["clean"] - book_bias
    book_features = np.vstack([_features(b, surface) for b in book])
    book_scale = predict_scale(book_features, theta)
    book_groups = [b.rating for b in book]

    intervals = {}
    for level in levels:
        q = np.array([calibrator.quantile(book_groups[i], level) for i in range(len(book))])
        half = q * book_scale
        intervals[level] = (centre - half, centre + half)

    return {
        "bonds": book,
        "priced": priced,
        "centre": centre,
        "bias": bias,
        "global_bias": global_bias,
        "theta": theta,
        "intervals": intervals,
        "scale": book_scale,
        "curve": curve,
        "surface": surface,
        "calibrator": calibrator,
        "seed": seed,
        "quote_counts": surface.quote_counts,
        "curve_source": curve.source,
    }


def _rows(result: dict) -> list[dict]:
    bonds = result["bonds"]
    clean = result["centre"]
    lo, hi = result["intervals"][0.90]
    return [
        {
            "instrument_id": bond.instrument_id,
            "rating": bond.rating,
            "sector": bond.sector,
            "tenor": round(cv.tenor_years(bond.as_of, bond.maturity), 3),
            "clean_price": round(float(clean[i]), 6),
            "lo90": round(float(lo[i]), 6),
            "hi90": round(float(hi[i]), 6),
            "width90": round(float(hi[i] - lo[i]), 6),
        }
        for i, bond in enumerate(bonds)
    ]


def price_portfolio(request: dict) -> dict:
    """Programmatic entry point used by a future UI.

    ``request`` keys: ``govt_quotes``, ``corp_quotes``, ``book`` (file paths),
    plus optional ``seed``, ``truth`` (path) and ``levels``.
    """
    govt = schema.load_quotes(request["govt_quotes"])
    corp = schema.load_quotes(request["corp_quotes"])
    book = schema.load_book(request["book"])
    seed = int(request.get("seed", 0))
    levels = tuple(request.get("levels", CONFIDENCE_LEVELS))
    result = value_market(govt, corp, book, seed=seed, levels=levels)

    payload = {
        "as_of": str(book[0].as_of),
        "valuation_date": str(book[0].as_of),
        "n_govt_quotes": len(govt),
        "n_corp_quotes": len(corp),
        "n_book": len(book),
        "curve_source": result["curve_source"],
        "curve_params": None if result["curve"].params is None else result["curve"].params.tolist(),
        "rating_buckets_fitted": sorted(result["surface"].curves),
        "calibration_size": result["calibrator"].n_calibration,
        "valuations": _rows(result),
    }

    truth_path = request.get("truth")
    if truth_path:
        from illiquid import evaluate

        truth = schema.load_truth(truth_path)
        predictions = {
            bond.instrument_id: float(result["centre"][i]) for i, bond in enumerate(book)
        }
        intervals = {
            level: (tuple(pair[0].tolist()), tuple(pair[1].tolist())) for level, pair in result["intervals"].items()
        }
        groups = {bond.instrument_id: bond.rating for bond in book}
        tenor = {
            bond.instrument_id: cv.tenor_years(bond.as_of, bond.maturity) for bond in book
        }
        payload["metrics"] = evaluate.score(predictions, intervals, truth, groups=groups, tenor=tenor)
        payload["metrics"]["buckets_fitted"] = len(result["surface"].curves)
        payload["metrics"]["min_quotes_per_fitted_bucket"] = MIN_QUOTES_PER_BUCKET
    return payload


def value_instrument(bond, fitted: dict, levels=CONFIDENCE_LEVELS) -> dict:
    """Price one instrument on an already-fitted market.

    This is what a UI calls per request: the curve, credit surface and conformal
    calibrator are fitted once, and a single bond is then priced in microseconds.
    """
    priced = engine.price_book([bond], fitted["curve"], fitted["surface"])
    bias = fitted["bias"].get(bond.rating, fitted["global_bias"])
    centre = float(priced["clean"][0]) - bias
    features = _features(bond, fitted["surface"])
    scale = float(predict_scale(features, fitted["theta"])[0])

    intervals = {}
    for level in levels:
        q = fitted["calibrator"].quantile(bond.rating, level)
        half = q * scale
        intervals[f"{level:.2f}"] = [centre - half, centre + half]

    return {
        "instrument_id": bond.instrument_id,
        "clean": centre,
        "dirty": float(priced["dirty"][0]) - bias,
        "accrued": float(priced["accrued"][0]),
        "ytm": engine.ytm_from_clean(centre, bond),
        "spread": float(priced["spread"][0]),
        "tenor": cv.tenor_years(bond.as_of, bond.maturity),
        "scale": scale,
        "bias": bias,
        "rating": bond.rating,
        "sector": bond.sector,
        "size": bond.size,
        "bucket_quotes": fitted["surface"].quote_count(bond.rating),
        "fallback_bucket": fitted["surface"].is_fallback_bucket(bond.rating),
        "intervals": intervals,
    }
