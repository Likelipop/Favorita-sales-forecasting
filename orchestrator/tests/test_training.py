import numpy as np
import pandas as pd
import pytest

from orchestrator.training_lib.dataset import NON_FEATURE_COLS, feature_columns
from orchestrator.training_lib.metrics import mae, mape, rmsle
from orchestrator.training_lib.models import MODEL_FAMILIES, fit_predict


def test_rmsle_known_value():
    # perfect prediction -> 0
    assert rmsle(np.array([1.0, 2.0]), np.array([1.0, 2.0])) == pytest.approx(0.0)
    # log-space error
    v = rmsle(np.array([0.0]), np.array([1.0]))
    assert v == pytest.approx(np.sqrt((np.log1p(0) - np.log1p(1)) ** 2))


def test_feature_columns_exclude_label_and_ids():
    df = pd.DataFrame(
        {
            "sales": [1.0],
            "id": [1],
            "created": ["2020-01-01"],
            "dt": ["2020-01-01"],
            "event_timestamp": ["2020-01-01"],
            "date": ["2020-01-01"],
            "store_nbr": [1],
            "family": ["GROCERY I"],
            "store_family_id": ["1_GROCERY I"],
            "sales_lag_7d": [0.5],
            "weekday": [3],
        }
    )
    cols = feature_columns(df)
    assert "sales" not in cols
    assert cols == ["sales_lag_7d", "weekday"]
    assert not (set(cols) & NON_FEATURE_COLS)


def _tiny_frame(n=200):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2017-01-01", periods=n, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "sales": rng.uniform(0, 50, n),
            "sales_lag_1d": rng.uniform(0, 50, n),
            "sales_lag_7d": rng.uniform(0, 50, n),
            "sales_roll_mean_7d": rng.uniform(0, 50, n),
            "onpromotion": rng.integers(0, 2, n),
            "transactions_lag_1d": rng.uniform(0, 100, n),
            "weekday": rng.integers(1, 8, n),
            "is_payday": rng.integers(0, 2, n),
            "store_type": pd.Series(["A", "B"] * (n // 2)).astype("category"),
            "holiday_type": pd.Series(["None"] * n).astype("category"),
        }
    )


def test_all_families_fit_predict_on_tiny_frame():
    df = _tiny_frame()
    train, val = df.iloc[:150], df.iloc[150:]
    for family in MODEL_FAMILIES:
        pred, artifact = fit_predict(family, train, val)
        assert len(pred) == len(val)
        assert np.isfinite(pred).all(), family
        assert (pred >= 0).all(), family


def test_metrics_finite():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.1, 1.9, 3.2])
    assert np.isfinite(rmsle(y, p))
    assert np.isfinite(mae(y, p))
    assert np.isfinite(mape(y, p))
