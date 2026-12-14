"""5-model training arena: fit all families, log MLflow runs, return metrics.

One asset = one arena run (comparison semantics, single retry boundary).
Each family gets an MLflow run under experiment ``favorita-forecaster`` with
params/metrics/artifacts; the best val RMSLE run is registered as a model
version candidate for ``champion_gate``.
"""

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import dagster as dg
import mlflow
import numpy as np
import pandas as pd

from orchestrator.defs.resources import MLflowResource
from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY
from orchestrator.training_lib.dataset import load_training_frame
from orchestrator.training_lib.metrics import mae, mape, rmsle
from orchestrator.training_lib.models import MODEL_FAMILIES, fit_predict

TRAIN_START = date(2013, 1, 1)
TRAIN_END = date(2016, 12, 31)
VAL_START = date(2017, 1, 1)
VAL_END = date(2017, 3, 31)
EXPERIMENT_NAME = "favorita-forecaster"


def run_arena(
    as_of_date: date | None = None,
    tracking_uri: str | None = None,
    gold_root: str | Path | None = None,
) -> dict[str, Any]:
    """Train all 5 families on baseline, evaluate on val_holdout window.

    ``as_of_date`` bounds training data (walk-forward); defaults to end of
    train_baseline. Returns per-family metrics + best run_id.
    """
    effective_as_of = as_of_date or TRAIN_END
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    df = load_training_frame(
        start=TRAIN_START, end=VAL_END, gold_root=gold_root
    )
    train = df[(df["date"] >= TRAIN_START) & (df["date"] <= effective_as_of)]
    val = df[(df["date"] >= VAL_START) & (df["date"] <= VAL_END)]
    if len(train) == 0 or len(val) == 0:
        raise RuntimeError(
            f"empty train/val split: train={len(train)} val={len(val)} — "
            "is gold data materialized for the needed windows?"
        )

    results: dict[str, Any] = {}
    best_run_id, best_rmsle = None, float("inf")

    for family in MODEL_FAMILIES:
        with mlflow.start_run(run_name=f"arena_{family}_{effective_as_of}") as run:
            mlflow.log_params(
                {
                    "model_family": family,
                    "as_of_date": effective_as_of.isoformat(),
                    "train_rows": len(train),
                    "val_rows": len(val),
                }
            )
            pred, artifact = fit_predict(family, train, val)
            y_val = val["sales"].to_numpy()
            metrics = {
                "val_rmsle": rmsle(y_val, pred),
                "val_mae": mae(y_val, pred),
                "val_mape": mape(y_val, pred),
            }
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"as_of_date": effective_as_of.isoformat()})
            # log the fitted artifact for real model families; heuristic
            # seasonal_naive is metrics-only (kind=baseline_metric)
            if isinstance(artifact, dict):
                mlflow.log_dict(artifact, "model_spec.json")
            else:
                try:
                    if family == "ridge":
                        mlflow.sklearn.log_model(artifact, "model")
                    elif family == "lightgbm":
                        mlflow.lightgbm.log_model(artifact, "model")
                    elif family == "xgboost":
                        mlflow.xgboost.log_model(artifact, "model")
                    elif family == "catboost":
                        mlflow.catboost.log_model(artifact, "model")
                except Exception as exc:  # artifact logging is best-effort
                    mlflow.log_text(str(exc), "artifact_error.txt")
            results[family] = {**metrics, "run_id": run.info.run_id}
            if metrics["val_rmsle"] < best_rmsle:
                best_rmsle, best_run_id = metrics["val_rmsle"], run.info.run_id

    return {
        "as_of_date": effective_as_of.isoformat(),
        "experiment": EXPERIMENT_NAME,
        "results": results,
        "best_family": min(results, key=lambda f: results[f]["val_rmsle"]),
        "best_run_id": best_run_id,
        "best_rmsle": best_rmsle,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


@dg.asset(
    name="train_model_arena",
    group_name="training",
    retry_policy=INFRA_RETRY_POLICY,
    description="Train all 5 model families on train_baseline, evaluate on "
    "val_holdout, log MLflow runs. Returns per-family val metrics.",
)
def train_model_arena(
    context: dg.AssetExecutionContext,
    mlflow: MLflowResource,
) -> dg.MaterializeResult:
    as_of_raw = context.op_config.get("as_of_date")
    as_of = date.fromisoformat(as_of_raw) if as_of_raw else None
    outcome = run_arena(as_of_date=as_of, tracking_uri=mlflow.tracking_uri)
    context.log.info("arena done: %s", outcome["results"])
    return dg.MaterializeResult(
        metadata={
            "best_family": dg.MetadataValue.text(outcome["best_family"]),
            "best_rmsle": dg.MetadataValue.float(outcome["best_rmsle"]),
            "best_run_id": dg.MetadataValue.text(outcome["best_run_id"]),
            "as_of_date": dg.MetadataValue.text(outcome["as_of_date"]),
            **{
                f"{fam}_rmsle": dg.MetadataValue.float(m["val_rmsle"])
                for fam, m in outcome["results"].items()
            },
        }
    )
