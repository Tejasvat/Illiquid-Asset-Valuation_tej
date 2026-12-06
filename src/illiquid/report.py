"""Accuracy, coverage and interval-width diagnostics."""

from __future__ import annotations

import numpy as np


def price_metrics(predicted, truth) -> dict:
    predicted = np.asarray(predicted, dtype=float)
    truth = np.asarray(truth, dtype=float)
    errors = predicted - truth
    return {
        "n": int(errors.size),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "bias": float(np.mean(errors)),
        "max_abs_error": float(np.max(np.abs(errors))),
        "p95_abs_error": float(np.percentile(np.abs(errors), 95)),
    }


def coverage(lo, hi, truth) -> float:
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    truth = np.asarray(truth, dtype=float)
    return float(np.mean((truth >= lo) & (truth <= hi)))


def interval_metrics(intervals, truth) -> dict:
    truth = np.asarray(truth, dtype=float)
    out = {}
    for level, (lo, hi) in intervals.items():
        out[f"{level:.2f}"] = {
            "coverage": coverage(lo, hi, truth),
            "mean_width": float(np.mean(np.asarray(hi) - np.asarray(lo))),
            "p95_width": float(np.percentile(np.asarray(hi) - np.asarray(lo), 95)),
        }
    return out


def conditional_coverage(intervals, truth, groups, level: float) -> dict:
    truth = np.asarray(truth, dtype=float)
    groups = np.asarray(groups)
    lo, hi = intervals[level]
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    out = {}
    for group in sorted(set(groups.tolist())):
        mask = groups == group
        out[str(group)] = {
            "n": int(mask.sum()),
            "coverage": coverage(lo[mask], hi[mask], truth[mask]),
            "mean_width": float(np.mean(hi[mask] - lo[mask])),
        }
    return out


def width_tenor_dependence(widths, tenor) -> float:
    widths = np.asarray(widths, dtype=float)
    tenor = np.asarray(tenor, dtype=float)
    if widths.size < 2 or np.std(widths) == 0.0 or np.std(tenor) == 0.0:
        return 0.0
    return float(np.corrcoef(widths, tenor)[0, 1])


def console_table(rows: list[dict], columns: list[str]) -> str:
    if not rows:
        return ""
    widths = {c: max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in columns}
    header = "  ".join(str(c).ljust(widths[c]) for c in columns)
    rule = "  ".join("-" * widths[c] for c in columns)
    body = [
        "  ".join(str(r.get(c, "")).ljust(widths[c]) for c in columns) for r in rows
    ]
    return "\n".join([header, rule, *body])
