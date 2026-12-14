"""5-model training arena: fit all families, log MLflow runs, return metrics.

One asset = one arena run (comparison semantics, one failure boundary).
Each family gets an MLflow run under experiment ``favorita-forecaster`` with
params/metrics/artifacts; the best val RMSLE run is registered as a model
version candidate for ``champion_gate``.
"""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import dagster as dg
import mlflow

from orchestrator.defs.resources import MLflowResource
from orchestrator.training_lib.dataset import load_training_data
from orchestrator.training_lib.metrics import mae, mape, rmsle
from orchestrator.training_lib.models import MODEL_FAMILIES, fit_predict

TRAIN_START = date(2013, 1, 1)
TRAIN_END = date(2016, 12, 31)
VAL_START = date(2017, 1, 1)
VAL_END = date(2017, 3, 31)
#: Default train window: last 730 days before as_of (~1.4M rows) — fits the
#: constrained Docker VM. Pass train_days=0 for the full-baseline benchmark.
DEFAULT_TRAIN_DAYS = 730
EXPERIMENT_NAME = "favorita-forecaster"


def run_arena(
    as_of_date: date | None = None,
    train_days: int | None = None,
    families: list[str] | None = None,
    tracking_uri: str | None = None,
    gold_root: str | Path | None = None,
) -> dict[str, Any]:
    """Train all 5 families on baseline, evaluate on val_holdout window.

    ``as_of_date`` bounds training data (walk-forward); defaults to end of
    train_baseline. ``train_days`` limits how much history before
    ``as_of_date`` is used (default ``DEFAULT_TRAIN_DAYS``; pass 0 for
    full history). ``families`` restricts which model families run — each
    still logs its own MLflow run so partial arenas can be compared by
    ``champion_gate``. Returns per-family metrics + best run_id.
    """
    effective_as_of = as_of_date or TRAIN_END
    days = DEFAULT_TRAIN_DAYS if train_days is None else train_days
    train_start = (
        TRAIN_START
        if days <= 0
        else max(TRAIN_START, effective_as_of - timedelta(days=days - 1))
    )
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # numpy path: float32 matrix + ordinal cat codes, sorted by date so the
    # train/val windows are zero-copy slices (see TrainingData.window)
    data = load_training_data(start=train_start, end=VAL_END, gold_root=gold_root)
    train = data.window(train_start, effective_as_of)
    val = data.window(VAL_START, VAL_END)
    del data
    if len(train) == 0 or len(val) == 0:
        raise RuntimeError(
            f"empty train/val split: train={len(train)} val={len(val)} — "
            "is gold data materialized for the needed windows?"
        )

    families = families or list(MODEL_FAMILIES)
    unknown = set(families) - set(MODEL_FAMILIES)
    if unknown:
        raise ValueError(f"unknown model families: {sorted(unknown)}")

    results: dict[str, Any] = {}
    best_run_id, best_rmsle = None, float("inf")
    y_val = val.y

    for family in families:
        with mlflow.start_run(run_name=f"arena_{family}_{effective_as_of}") as run:
            mlflow.log_params(
                {
                    "model_family": family,
                    "as_of_date": effective_as_of.isoformat(),
                    "train_start": train_start.isoformat(),
                    "train_days": days,
                    "train_rows": len(train),
                    "val_rows": len(val),
                }
            )
            pred, artifact = fit_predict(family, train, val)
            metrics = {
                "val_rmsle": rmsle(y_val, pred),
                "val_mae": mae(y_val, pred),
                "val_mape": mape(y_val, pred),
            }
            mlflow.log_metrics(metrics)
            mlflow.set_tags({"as_of_date": effective_as_of.isoformat()})
            # log the fitted artifact for real model families; heuristic
            # seasonal_naive is metrics-only (kind=baseline_metric).
            # All real families are logged as ForecastPyfunc — a wrapper
            # that carries the feature contract (num_cols/cat_cols/
            # cat_levels) so /predict can rebuild the exact training
            # matrix from a named-column DataFrame.
            if isinstance(artifact, dict):
                mlflow.log_dict(artifact, "model_spec.json")
            else:
                try:
                    from orchestrator.training_lib.serving import ForecastPyfunc

                    wrapper = ForecastPyfunc(
                        estimator=artifact,
                        num_cols=train.num_cols,
                        cat_cols=train.cat_cols,
                        cat_levels=train.cat_levels,
                    )
                    mlflow.pyfunc.log_model(python_model=wrapper, artifact_path="model")
                except Exception as exc:  # artifact logging is best-effort
                    mlflow.log_text(str(exc), "artifact_error.txt")
            results[family] = {**metrics, "run_id": run.info.run_id}
            if metrics["val_rmsle"] < best_rmsle:
                best_rmsle, best_run_id = metrics["val_rmsle"], run.info.run_id
            del pred, artifact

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
    description="Train all 5 model families on train_baseline, evaluate on "
    "val_holdout, log MLflow runs. Returns per-family val metrics.",
)
def train_model_arena(
    context: dg.AssetExecutionContext,
    mlflow: MLflowResource,
) -> dg.MaterializeResult:
    as_of_raw = (context.op_config or {}).get("as_of_date")
    as_of = date.fromisoformat(as_of_raw) if as_of_raw else None
    train_days_raw = (context.op_config or {}).get("train_days")
    train_days = int(train_days_raw) if train_days_raw is not None else None
    families_raw = (context.op_config or {}).get("families")
    families = (
        [str(f) for f in families_raw.split(",") if f.strip()]
        if isinstance(families_raw, str)
        else None
    )
    outcome = run_arena(
        as_of_date=as_of,
        train_days=train_days,
        families=families,
        tracking_uri=mlflow.tracking_uri,
    )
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
