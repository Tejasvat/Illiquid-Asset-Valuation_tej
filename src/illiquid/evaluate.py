"""Scoring against reference prices.

This is the only module in the package permitted to read a truth file; the pricing
pipeline never sees a reference price, which is what keeps the reported accuracy
an out-of-sample measurement rather than a fit statistic.
"""

from __future__ import annotations

import numpy as np

from illiquid import report as rp


def score(predictions: dict[str, float], intervals: dict[float, tuple], truth: dict[str, float],
          groups: dict[str, str] | None = None, tenor: dict[str, float] | None = None) -> dict:
    ids = [k for k in predictions if k in truth]
    if not ids:
        raise ValueError("no overlapping instrument ids between predictions and truth")
    pred = np.array([predictions[k] for k in ids], dtype=float)
    ref = np.array([truth[k] for k in ids], dtype=float)
    order = {key: i for i, key in enumerate(predictions)}
    selection = np.array([order[k] for k in ids])
    aligned = {
        level: (np.asarray(lo, dtype=float)[selection], np.asarray(hi, dtype=float)[selection])
        for level, (lo, hi) in intervals.items()
    }

    payload = {"accuracy": rp.price_metrics(pred, ref), "intervals": rp.interval_metrics(aligned, ref)}

    if groups is not None:
        bucket = np.array([groups[k] for k in ids])
        payload["conditional"] = {
            f"{level:.2f}": rp.conditional_coverage(aligned, ref, bucket, level)
            for level in aligned
        }
    if tenor is not None and 0.90 in aligned:
        lo, hi = aligned[0.90]
        payload["width_tenor_correlation"] = rp.width_tenor_dependence(hi - lo, np.array([tenor[k] for k in ids]))
    return payload
