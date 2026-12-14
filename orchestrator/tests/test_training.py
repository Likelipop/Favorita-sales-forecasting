from contextlib import nullcontext
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import polars as pl
import pytest

import orchestrator.defs.training.arena as arena
from orchestrator.training_lib.dataset import (
    NON_FEATURE_COLS,
    TrainingData,
    feature_columns,
    load_training_frame,
)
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


def _write_partitioned_table(root: Path, table: str, rows: list[dict]) -> None:
    """Mirror the gold v2 layout: dt=YYYY-MM/part-YYYY-MM-DD.parquet."""
    for row in rows:
        day = row["date"].isoformat()
        month = day[:7]
        partition = root / table / f"dt={month}"
        partition.mkdir(parents=True, exist_ok=True)
        pl.DataFrame([row]).write_parquet(partition / f"part-{day}.parquet")


def _write_dim_store(root: Path) -> None:
    dst = root / "dim_store"
    dst.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        [
            {
                "store_nbr": 1,
                "store_type": "D",
                "city": "Quito",
                "state": "Pichincha",
                "cluster": 13,
            }
        ]
    ).write_parquet(dst / "part-0.parquet")


def test_training_frame_filters_date_range_and_reduces_feature_types(tmp_path):
    dates = [date(2017, 1, day) for day in (1, 2, 3)]
    common = [
        {
            "date": day,
            "created": "created",
            "event_timestamp": "event",
        }
        for day in dates
    ]
    _write_partitioned_table(
        tmp_path,
        "sales_features",
        [
            {
                **common[index],
                "id": index,
                "store_nbr": 1,
                "family": "GROCERY I",
                "sales": float(index + 1),
                "onpromotion": 0,
                "sales_lag_1d": float(index),
                "store_family_id": "1_GROCERY I",
            }
            for index in range(len(dates))
        ],
    )
    _write_partitioned_table(
        tmp_path,
        "calendar_features",
        [
            {
                **common[index],
                "weekday": index + 1,
                "holiday_type": "None",
            }
            for index in range(len(dates))
        ],
    )
    _write_partitioned_table(
        tmp_path,
        "store_profile",
        [
            {
                "date": day,
                "store_nbr": 1,
                "store_avg_sales_90d": 1.5,
                "store_active_days_90d": 90,
                "store_avg_onpromotion_90d": 0.1,
            }
            for day in dates
        ],
    )
    _write_dim_store(tmp_path)

    frame = load_training_frame(start=dates[1], end=dates[1], gold_root=tmp_path)

    assert frame["date"].dt.date.tolist() == [dates[1]]
    assert frame["sales"].dtype == np.dtype("float64")
    assert frame["sales_lag_1d"].dtype == np.dtype("float32")
    for column in ("store_type", "holiday_type", "city", "state"):
        assert isinstance(frame[column].dtype, pd.CategoricalDtype)
    assert not any(column.startswith("dt_") for column in frame.columns)


def _tiny_training_data(n=200):
    rng = np.random.default_rng(0)
    num_cols = [
        "sales_lag_1d", "sales_lag_7d", "sales_roll_mean_7d",
        "onpromotion", "transactions_lag_1d", "weekday", "is_payday",
    ]
    cat_cols = ["city", "holiday_type", "state", "store_type"]
    dates = np.arange("2017-01-01", n, dtype="datetime64[D]")
    return TrainingData(
        X_num=rng.uniform(0, 50, (n, len(num_cols))).astype(np.float32),
        X_cat=rng.integers(0, 2, (n, len(cat_cols))).astype(np.int16),
        y=rng.uniform(0, 50, n),
        dates=dates,
        num_cols=num_cols,
        cat_cols=cat_cols,
        cat_levels=[["a", "b"]] * len(cat_cols),
    )


def test_run_arena_uses_full_baseline_and_timestamp_date_bounds(monkeypatch):
    data = TrainingData(
        X_num=np.zeros((4, 0), np.float32),
        X_cat=np.zeros((4, 0), np.int16),
        y=np.array([10.0, 20.0, 12.0, 15.0]),
        dates=np.array(
            ["2013-01-01", "2016-12-31", "2017-01-01", "2017-03-31"],
            dtype="datetime64[D]",
        ),
        num_cols=[],
        cat_cols=[],
        cat_levels=[],
    )
    logged_params = []
    monkeypatch.setattr(arena, "load_training_data", lambda **kwargs: data)
    monkeypatch.setattr(arena.mlflow, "set_experiment", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        arena.mlflow,
        "start_run",
        lambda **kwargs: nullcontext(
            SimpleNamespace(info=SimpleNamespace(run_id=kwargs["run_name"]))
        ),
    )
    monkeypatch.setattr(
        arena.mlflow, "log_params", lambda params: logged_params.append(params)
    )
    monkeypatch.setattr(arena.mlflow, "log_metrics", lambda *args, **kwargs: None)
    monkeypatch.setattr(arena.mlflow, "set_tags", lambda *args, **kwargs: None)
    monkeypatch.setattr(arena.mlflow, "log_dict", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        arena,
        "fit_predict",
        lambda family, train, val: (np.ones(len(val)), {"kind": "test"}),
    )

    outcome = arena.run_arena(train_days=0)

    assert len(outcome["results"]) == len(MODEL_FAMILIES)
    assert len(logged_params) == len(MODEL_FAMILIES)
    assert all(params["train_days"] == 0 for params in logged_params)
    assert all(params["train_start"] == "2013-01-01" for params in logged_params)
    assert all(params["train_rows"] == 2 for params in logged_params)
    assert all(params["val_rows"] == 2 for params in logged_params)


def test_all_families_fit_predict_on_tiny_frame():
    data = _tiny_training_data()
    train = TrainingData(
        X_num=data.X_num[:150], X_cat=data.X_cat[:150], y=data.y[:150],
        dates=data.dates[:150], num_cols=data.num_cols,
        cat_cols=data.cat_cols, cat_levels=data.cat_levels,
    )
    val = TrainingData(
        X_num=data.X_num[150:], X_cat=data.X_cat[150:], y=data.y[150:],
        dates=data.dates[150:], num_cols=data.num_cols,
        cat_cols=data.cat_cols, cat_levels=data.cat_levels,
    )
    for family in MODEL_FAMILIES:
        pred, _ = fit_predict(family, train, val)
        assert len(pred) == len(val)
        assert np.isfinite(pred).all(), family
        assert (pred >= 0).all(), family


def test_metrics_finite():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.1, 1.9, 3.2])
    assert np.isfinite(rmsle(y, p))
    assert np.isfinite(mae(y, p))
    assert np.isfinite(mape(y, p))
