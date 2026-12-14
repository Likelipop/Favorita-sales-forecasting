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


def _logged_model_for_run(client: MlflowClient, run_id: str):
    """Return the READY LoggedModel produced by ``run_id`` (MLflow 3.x).

    ``mlflow.*.log_model`` no longer writes into the run's artifact dir —
    it creates a LoggedModel (``models:/m-*``) whose ``source_run_id``
    links back. ``list_artifacts(run_id)`` is therefore always empty for
    model runs; heuristic runs only have ``model_spec.json``.
    """
    for lm in client.search_logged_models(
        experiment_ids=[_experiment_id(client)], max_results=100
    ):
        if lm.source_run_id == run_id and str(lm.status).endswith("READY"):
            return lm
    return None


def _experiment_id(client: MlflowClient) -> str:
    exp = client.get_experiment_by_name(EXPERIMENT_NAME)
    return exp.experiment_id


def run_champion_gate(
    best_run_id: str,
    best_rmsle: float,
    tracking_uri: str | None = None,
) -> dict[str, Any]:
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
        # the registry client resolves separately from tracking — without
        # this it falls back to a local ./mlruns file store and the alias
        # never reaches the MLflow server
        mlflow.set_registry_uri(tracking_uri)
    client = MlflowClient(
        tracking_uri=tracking_uri or None,
        registry_uri=tracking_uri or None,
    )
    incumbent_rmsle = _current_champion_rmsle(client)

    if incumbent_rmsle is not None and best_rmsle >= incumbent_rmsle:
        return {
            "promoted": False,
            "reason": f"challenger {best_rmsle:.5f} >= champion {incumbent_rmsle:.5f}",
            "champion_rmsle": incumbent_rmsle,
            "challenger_rmsle": best_rmsle,
        }

    lm = _logged_model_for_run(client, best_run_id)
    if lm is None:
        return {
            "promoted": False,
            "reason": "best run has no logged model (heuristic baseline)",
            "champion_rmsle": incumbent_rmsle,
            "challenger_rmsle": best_rmsle,
        }

    result = mlflow.register_model(lm.model_uri, MODEL_NAME)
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
        "model_uri": lm.model_uri,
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
    logged_by_run = {
        lm.source_run_id
        for lm in client.search_logged_models(
            experiment_ids=[experiment.experiment_id], max_results=200
        )
        if str(lm.status).endswith("READY")
    }
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["attributes.start_time DESC"],
        max_results=50,
    )

    def _has_model(run_id: str) -> bool:
        # MLflow 3.x: models are LoggedModels, not run artifacts — check the
        # source_run_id link instead of list_artifacts (always empty)
        return run_id in logged_by_run

    # group by as_of_date (insertion order = newest first); within each
    # date pick the lowest val_rmsle among runs that actually have a model
    by_date: dict[str, list] = {}
    for r in runs:
        as_of = (r.data.tags or {}).get("as_of_date")
        if as_of:
            by_date.setdefault(as_of, []).append(r)

    best_run, best_rmsle = None, float("inf")
    for group in by_date.values():
        candidates = [
            r for r in group
            if r.data.metrics.get("val_rmsle") is not None
            and _has_model(r.info.run_id)
        ]
        if not candidates:
            continue
        best_run = min(candidates, key=lambda r: r.data.metrics["val_rmsle"])
        best_rmsle = best_run.data.metrics["val_rmsle"]
        break  # newest as_of_date group only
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
            "champion_rmsle": dg.MetadataValue.float(
                float(outcome["champion_rmsle"]) if outcome["champion_rmsle"] is not None else -1.0
            ),
            "version": dg.MetadataValue.text(str(outcome.get("version", ""))),
        }
    )
