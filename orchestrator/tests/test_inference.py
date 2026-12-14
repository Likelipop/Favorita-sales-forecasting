"""Tests for the Phase-6 inference path: feature_builder, model_loader,
and the FastAPI surface. Fixtures build tiny gold/silver parquet trees in
``tmp_path`` — ``SILVER_ROOT`` accepts a plain directory because the
builder just globs ``<root>/<table>/**/*.parquet``.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from services.inference_api import feature_builder as fb
from services.inference_api.schemas import PredictEntity


# ------------------------------------------------------------------ fixtures


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def _make_gold_tree(root: Path) -> None:
    """One store (1), one family (A), January 2024 covered by gold."""
    gold = root / "gold"

    _write_parquet(
        pd.DataFrame(
            {
                "store_nbr": [1],
                "store_type": ["D"],
                "city": ["Q"],
                "state": ["P"],
                "cluster": [1],
            }
        ),
        gold / "dim_store" / "part-0.parquet",
    )

    sales_row = {
        "store_nbr": 1,
        "family": "A",
        "date": date(2024, 1, 10),
        "sales": 100.0,
        "onpromotion": 1,
        "onpromotion_lag_1d": 0,
        "sales_lag_1d": 90.0,
        "sales_lag_7d": 80.0,
        "sales_lag_14d": 70.0,
        "sales_lag_28d": 60.0,
        "sales_roll_mean_7d": 75.0,
        "sales_roll_mean_28d": 65.0,
        "sales_roll_std_28d": 5.0,
        "transactions_lag_1d": 4.0,
        "store_family_id": "1_A",
    }
    _write_parquet(
        pd.DataFrame([sales_row]),
        gold / "sales_features" / "dt=2024-01" / "part-2024-01-10.parquet",
    )

    _write_parquet(
        pd.DataFrame(
            [
                {
                    "date": date(2024, 1, 10),
                    "weekday": 3,
                    "day_of_month": 10,
                    "is_weekend": 0,
                    "is_month_start": 0,
                    "is_month_end": 0,
                    "is_payday": 0,
                    "holiday_count": 0,
                    "transfer_day_count": 0,
                    "is_holiday": 0,
                    "is_transfer_day": 0,
                    "holiday_type": "None",
                    "dcoilwtico_lag_1d": 50.0,
                    "oil_roll_mean_7d": 49.0,
                }
            ]
        ),
        gold / "calendar_features" / "dt=2024-01" / "part-2024-01-10.parquet",
    )

    _write_parquet(
        pd.DataFrame(
            [
                {
                    "store_nbr": 1,
                    "date": date(2024, 1, 10),
                    "store_avg_sales_90d": 70.0,
                    "store_active_days_90d": 80.0,
                    "store_avg_onpromotion_90d": 0.5,
                }
            ]
        ),
        gold / "store_profile" / "dt=2024-01" / "part-2024-01-10.parquet",
    )


def _make_silver_tree(root: Path, n_days: int = 40) -> None:
    """Daily sales/transactions for store 1 / family A ending 2024-01-31."""
    silver = root / "silver"
    start = date(2024, 1, 1)
    rows = []
    for i in range(n_days):
        d = start + timedelta(days=i)
        rows.append(
            {
                "store_nbr": 1,
                "family": "A",
                "date": d,
                "sales": 10.0 + i * 0.1,
                "onpromotion": 1 if i % 2 == 0 else 0,
            }
        )
        _write_parquet(
            pd.DataFrame([rows[-1]]),
            silver / "sales" / f"dt={d.isoformat()}" / "part-0.parquet",
        )

    for i in range(n_days):
        d = start + timedelta(days=i)
        _write_parquet(
            pd.DataFrame(
                {"store_nbr": [1], "date": [d], "transactions": [5.0]}
            ),
            silver / "transactions" / f"dt={d.isoformat()}" / "part-0.parquet",
        )


@pytest.fixture()
def trees(tmp_path, monkeypatch):
    _make_gold_tree(tmp_path)
    _make_silver_tree(tmp_path)
    monkeypatch.setattr(fb, "GOLD_ROOT", tmp_path / "gold")
    monkeypatch.setattr(fb, "SILVER_ROOT", str(tmp_path / "silver"))
    return tmp_path


# ------------------------------------------------------------------ builder


def test_build_features_gold_path(trees):
    req = [PredictEntity(store_nbr=1, family="A", forecast_date=date(2024, 1, 10))]
    df, sources = fb.build_features(req)

    assert sources == ["gold"]
    assert len(df) == 1
    row = df.iloc[0]
    assert row["sales_lag_7d"] == pytest.approx(80.0)
    assert row["store_type"] == "D"
    assert row["city"] == "Q"
    assert row["holiday_type"] == "None"
    assert row["store_avg_sales_90d"] == pytest.approx(70.0)
    # bookkeeping/label must not leak into features
    assert "sales" not in df.columns
    assert "store_family_id" not in df.columns


def test_build_features_live_path(trees):
    # 2024-02-01 is beyond the gold partition (Jan only) -> live path
    fc = date(2024, 2, 1)
    req = [PredictEntity(store_nbr=1, family="A", forecast_date=fc)]
    df, sources = fb.build_features(req)

    assert sources == ["live"]
    row = df.iloc[0]
    # sales on 2024-01-31 = 10.0 + 30*0.1 = 13.0 -> lag_1d
    assert row["sales_lag_1d"] == pytest.approx(13.0)
    # deterministic calendar fields computed exactly
    assert row["weekday"] == fc.isoweekday() == 4
    assert row["is_month_start"] == 1
    # holiday/oil fields fall back to latest gold calendar row <= fc
    assert row["holiday_type"] == "None"
    assert row["dcoilwtico_lag_1d"] == pytest.approx(50.0)
    # transactions of D-1 (2024-01-31) = 5.0
    assert row["transactions_lag_1d"] == pytest.approx(5.0)
    # store profile: last-90-rows baselines over January daily sales
    assert row["store_avg_sales_90d"] > 0


def test_build_features_mixed_batch_and_order(trees):
    req = [
        PredictEntity(store_nbr=1, family="A", forecast_date=date(2024, 2, 1)),  # live
        PredictEntity(store_nbr=1, family="A", forecast_date=date(2024, 1, 10)),  # gold
    ]
    df, sources = fb.build_features(req)
    assert sources == ["live", "gold"]
    assert len(df) == 2
    # output rows follow request order
    assert df.iloc[0]["weekday"] == 4
    assert df.iloc[1]["weekday"] == 3


def test_build_features_unknown_store_live_returns_row(trees):
    req = [PredictEntity(store_nbr=999, family="A", forecast_date=date(2024, 2, 1))]
    df, sources = fb.build_features(req)
    assert sources == ["live"]
    assert len(df) == 1
    # no history -> NaN features, but the row exists so the API can
    # still produce a (clipped) prediction instead of dropping the request
    assert np.isnan(df.iloc[0]["sales_lag_1d"])


# ------------------------------------------------------------------ wrapper


def test_forecast_pyfunc_encode_and_predict():
    """ForecastPyfunc maps named columns to the training matrix layout."""
    from orchestrator.training_lib.serving import ForecastPyfunc

    class _SumFirstTwo:
        """Dummy estimator: returns X[:,0] + X[:,1] so we can verify order."""

        def predict(self, X):
            return X[:, 0] + X[:, 1]

    wrapper = ForecastPyfunc(
        estimator=_SumFirstTwo(),
        num_cols=["n1", "n2"],
        cat_cols=["c1"],
        cat_levels=[["a", "b"]],
    )
    df = pd.DataFrame({"n1": [1.0, 2.0], "n2": [10.0, 20.0], "c1": ["a", "zzz"]})
    preds = wrapper.predict(None, df)
    # row0: 1 + 10 = 11 ; row1: 2 + 20 = 22 (unseen cat -> code 2, ignored by dummy)
    assert preds.tolist() == pytest.approx([11.0, 22.0])


# ------------------------------------------------------------------ loader


def test_champion_model_resolution_order():
    from services.inference_api import model_loader as ml

    class _FakeClient:
        def get_model_version_by_alias(self, name, alias):
            if alias == "champion":
                return type("MV", (), {"version": "7"})()
            raise Exception("no alias")

        def search_model_versions(self, *a, **k):
            return []

        def get_experiment_by_name(self, name):
            return None

        def search_logged_models(self, **k):
            return []

        def get_model_version(self, name, version):
            return type("V", (), {"tags": {"val_rmsle": "0.5", "source_run_id": "r1"}})()

        def get_run(self, run_id):
            return type("R", (), {"data": type("D", (), {"params": {"model_family": "xgboost"}})()})()

    champion = ml.ChampionModel.__new__(ml.ChampionModel)
    champion.tracking_uri = "http://x"
    champion._client = _FakeClient()
    champion._lock = __import__("threading").Lock()
    champion._version = None
    champion._model_uri = None
    champion._pyfunc = None

    uri, label = champion._resolve_model_uri()
    assert uri == f"models:/{ml.MODEL_NAME}/7"
    info = champion.info()
    assert info["champion_version"] == "7"
    assert info["model_family"] == "xgboost"
    assert info["val_rmsle"] == pytest.approx(0.5)


# ------------------------------------------------------------------ api


def test_predict_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    from services.inference_api import main as api_main

    class _FakeChampion:
        def info(self):
            return {
                "champion_version": "4",
                "model_family": "xgboost",
                "val_rmsle": 0.77,
                "model_name": "favorita-forecaster",
                "alias": "champion",
                "tracking_uri": "http://mlflow:5000",
                "loaded_uri": "models:/favorita-forecaster/4",
                "source_run_id": "abc",
            }

        def predict(self, df):
            return np.array([42.0] * len(df))

    monkeypatch.setattr(api_main, "_champion", _FakeChampion())
    monkeypatch.setattr(
        api_main,
        "build_features",
        lambda reqs: (
            pd.DataFrame({"x": [1.0] * len(reqs)}),
            ["gold"] * len(reqs),
        ),
    )

    client = TestClient(api_main.app)
    resp = client.post(
        "/predict",
        json={
            "predictions": [
                {"store_nbr": 1, "family": "A", "forecast_date": "2024-01-10"}
            ]
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "4"
    assert body["model_family"] == "xgboost"
    assert body["predictions"][0]["sales_predicted"] == pytest.approx(42.0)
    assert body["predictions"][0]["features_source"] == "gold"

    info = client.get("/model-info")
    assert info.status_code == 200
    assert info.json()["champion_version"] == "4"
    assert client.get("/health").json() == {"status": "ok"}
