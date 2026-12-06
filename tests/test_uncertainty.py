from __future__ import annotations

import math

import numpy as np
import pytest

from illiquid.uncertainty import ConformalCalibrator, conformal_quantile


def test_conformal_quantile_uses_the_finite_sample_index():
    values = np.arange(1, 101, dtype=float)
    assert conformal_quantile(values, 0.90) == 91.0
    assert conformal_quantile(values, 0.95) == 96.0
    assert conformal_quantile(np.array([5.0]), 0.90) == 5.0


def test_conformal_quantile_index_is_ceiling_of_n_plus_one():
    values = np.arange(1, 11, dtype=float)
    k = math.ceil(11 * 0.8)
    assert conformal_quantile(values, 0.80) == float(k)


def test_split_conformal_reaches_nominal_coverage_on_fresh_draws():
    rng = np.random.default_rng(3)
    calibration = np.abs(rng.normal(0.0, 1.0, 2000))
    calibrator = ConformalCalibrator(levels=(0.90,), mondrian=False).fit(
        calibration, np.ones_like(calibration)
    )
    fresh = np.abs(rng.normal(0.0, 1.0, 20000))
    lo, hi = calibrator.interval(np.zeros_like(fresh), np.ones_like(fresh), None, 0.90)
    coverage = float(np.mean((fresh >= lo) & (fresh <= hi)))
    assert coverage >= 0.885


def test_normalised_conformal_coverage_holds_under_heteroscedasticity():
    rng = np.random.default_rng(5)
    scales = rng.uniform(0.2, 2.0, 3000)
    residuals = np.abs(rng.normal(0.0, scales))
    calibrator = ConformalCalibrator(levels=(0.90,), mondrian=False).fit(residuals, scales)
    fresh_scales = rng.uniform(0.2, 2.0, 5000)
    fresh = np.abs(rng.normal(0.0, fresh_scales))
    lo, hi = calibrator.interval(np.zeros_like(fresh), fresh_scales, None, 0.90)
    assert float(np.mean((fresh >= lo) & (fresh <= hi))) >= 0.885


def test_intervals_always_contain_the_point_estimate():
    calibrator = ConformalCalibrator(levels=(0.80, 0.90, 0.95)).fit(
        np.array([0.1, 0.2, 0.3, 0.4, 0.5]), np.ones(5)
    )
    point = np.array([100.0, 99.0])
    for level in (0.80, 0.90, 0.95):
        lo, hi = calibrator.interval(point, np.ones(2), "AAA", level)
        assert np.all(lo <= point) and np.all(hi >= point)


def test_mondrian_quantiles_are_per_group():
    calibration = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9])
    groups = np.array(["AAA", "AAA", "AAA", "BBB", "BBB", "BBB"])
    calibrator = ConformalCalibrator(levels=(0.90,), mondrian=True, min_group_size=2, shrink=0.0).fit(
        calibration, np.ones(6), groups
    )
    tight = calibrator.quantile("AAA", 0.90)
    wide = calibrator.quantile("BBB", 0.90)
    assert tight < wide


def test_empty_calibration_set_is_rejected():
    with pytest.raises(ValueError):
        ConformalCalibrator().fit(np.array([]), np.array([]))
