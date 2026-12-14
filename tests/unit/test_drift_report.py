"""Unit tests for the drift metrics — pure numpy/polars, no gold needed."""

import numpy as np
import polars as pl

from monitoring.evidently.drift_report import (
    KS_ALPHA,
    PSI_THRESHOLD,
    compute_drift,
    psi_categorical,
    psi_numeric,
)


def test_psi_identical_distributions_is_zero():
    rng = np.random.default_rng(0)
    sample = rng.normal(10.0, 2.0, size=5_000)
    psi = psi_numeric(sample, sample.copy())
    assert psi is not None and psi < 0.01


def test_psi_shifted_distribution_flags_drift():
    rng = np.random.default_rng(1)
    ref = rng.normal(0.0, 1.0, size=5_000)
    cur = rng.normal(3.0, 1.0, size=5_000)  # +3 sigma shift
    psi = psi_numeric(ref, cur)
    assert psi is not None and psi > PSI_THRESHOLD


def test_psi_handles_nan_and_empty():
    ref = np.array([1.0, 2.0, np.nan, 4.0])
    cur = np.array([np.nan])
    assert psi_numeric(ref, cur) is None  # current side empty after drop


def test_psi_constant_columns():
    same = psi_numeric(np.full(100, 5.0), np.full(100, 5.0))
    diff = psi_numeric(np.full(100, 5.0), np.full(100, 9.0))
    assert same == 0.0
    assert diff is not None and diff > PSI_THRESHOLD


def test_psi_categorical_detects_frequency_shift():
    ref = pl.Series(["a"] * 90 + ["b"] * 10)
    cur = pl.Series(["a"] * 10 + ["b"] * 90)  # frequencies swapped
    psi = psi_categorical(ref, cur)
    assert psi is not None and psi > PSI_THRESHOLD

    same = psi_categorical(ref, ref)
    assert same is not None and same < 0.01


def test_compute_drift_aggregates_flags():
    rng = np.random.default_rng(2)
    n = 2_000
    ref = pl.DataFrame(
        {
            "stable_num": rng.normal(0, 1, n),
            "drifted_num": rng.normal(0, 1, n),
            "cat": ["x", "y"] * (n // 2),
        }
    )
    cur = pl.DataFrame(
        {
            "stable_num": rng.normal(0, 1, n),
            "drifted_num": rng.normal(4, 1, n),
            "cat": ["x", "y"] * (n // 2),
        }
    )
    results = compute_drift(ref, cur, ["stable_num", "drifted_num"], ["cat"])
    by_name = {r["name"]: r for r in results}
    assert by_name["drifted_num"]["drifted"] is True
    assert by_name["stable_num"]["drifted"] is False
    assert by_name["cat"]["drifted"] is False
    assert all(r["psi"] is not None for r in results)
