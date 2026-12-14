"""Champion gate: promote the arena's best run to ``@champion`` if it beats
the incumbent.

Compares val RMSLE of the best arena run vs the current champion's recorded
``val_rmsle`` tag. Idempotent — re-running with the same arena result is a
no-op.
"""

from typing import Any

import dagster as dg
import mlflow
from mlflow.tracking import MlflowClient

from orchestrator.defs.resources import MLflowResource
from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY
from orchestrator.defs.training.arena import EXPERIMENT_NAME

MODEL_NAME = "favorita-forecaster"


def _current_champion_rmsle(client: MlflowClient) -> float | None:
    """RMSLE recorded on the current @champion alias, or None if none."""
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, "champion")
    except Exception:
        return None
    tags = client.get_model_version(MODEL_NAME, mv.version).tags or {}
    raw = tags.get("val_rmsle")
    return float(raw) if raw is not None else None


def run_champion_gate(
    best_run_id: str,
    best_rmsle: float,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient()
    incumbent_rmsle = _current_champion_rmsle(client)

    if incumbent_rmsle is not None and best_rmsle >= incumbent_rmsle:
        return {
            "promoted": False,
            "reason": f"challenger {best_rmsle:.5f} >= champion {incumbent_rmsle:.5f}",
            "champion_rmsle": incumbent_rmsle,
            "challenger_rmsle": best_rmsle,
        }

    run = client.get_run(best_run_id)
    model_uri = f"runs:/{best_run_id}/model"
    # seasonal_naive logs no 'model' artifact — register metrics-only run is
    # not allowed, so promote only runs that have a model artifact
    artifacts = [a.path for a in client.list_artifacts(best_run_id)]
    if not any("model" in a for a in artifacts):
        return {
            "promoted": False,
            "reason": "best run has no model artifact (heuristic baseline)",
            "champion_rmsle": incumbent_rmsle,
            "challenger_rmsle": best_rmsle,
        }

    result = mlflow.register_model(model_uri, MODEL_NAME)
    version = result.version
    client.set_model_version_tag(
        MODEL_NAME, version, "val_rmsle", f"{best_rmsle:.6f}"
    )
    client.set_model_version_tag(
        MODEL_NAME, version, "source_run_id", best_run_id
    )
    client.set_registered_model_alias(MODEL_NAME, "champion", version)
    return {
        "promoted": True,
        "version": version,
        "model_uri": model_uri,
        "champion_rmsle": incumbent_rmsle,
        "challenger_rmsle": best_rmsle,
        "experiment": EXPERIMENT_NAME,
    }


@dg.asset(
    name="champion_gate",
    group_name="training",
    deps=["train_model_arena"],
    retry_policy=INFRA_RETRY_POLICY,
    description="Compare arena best vs @champion; promote if val RMSLE improves.",
)
def champion_gate(
    context: dg.AssetExecutionContext,
    mlflow: MLflowResource,
) -> dg.MaterializeResult:
    # arena metadata is not directly consumable here (assets don't pass
    # outputs); read the latest arena run results from MLflow instead.
    client = MlflowClient(tracking_uri=mlflow.tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise RuntimeError(f"experiment {EXPERIMENT_NAME} not found")
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.as_of_date IS NOT NULL",
        order_by=["attributes.start_time DESC"],
        max_results=10,
    )
    # group by as_of_date, take newest group, pick min val_rmsle
    best_run, best_rmsle = None, float("inf")
    seen_dates: set[str] = set()
    for r in runs:
        as_of = (r.data.tags or {}).get("as_of_date")
        if as_of in seen_dates:
            continue
        seen_dates.add(as_of)
        rmsle_val = r.data.metrics.get("val_rmsle")
        if rmsle_val is not None and rmsle_val < best_rmsle:
            best_run, best_rmsle = r, rmsle_val
        if len(seen_dates) >= 5:
            break
    if best_run is None:
        raise RuntimeError("no arena runs with val_rmsle found")

    outcome = run_champion_gate(
        best_run_id=best_run.info.run_id,
        best_rmsle=best_rmsle,
        tracking_uri=mlflow.tracking_uri,
    )
    context.log.info("champion gate: %s", outcome)
    return dg.MaterializeResult(
        metadata={
            "promoted": dg.MetadataValue.bool(outcome["promoted"]),
            "reason": dg.MetadataValue.text(str(outcome.get("reason", ""))),
            "challenger_rmsle": dg.MetadataValue.float(outcome["challenger_rmsle"]),
            "champion_rmsle": dg.MetadataValue.float(outcome["champion_rmsle"] or -1),
            "version": dg.MetadataValue.text(str(outcome.get("version", ""))),
        }
    )
