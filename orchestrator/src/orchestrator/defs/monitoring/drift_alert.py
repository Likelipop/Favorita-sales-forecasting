"""Drift alert — record a drift incident for human review.

Triggered by ``drift_retrain_sensor`` when a window's drift report breaches
the alarm thresholds. This asset does NOT retrain and does NOT mutate any
data — per decision D1 it writes an incident record to
``data/monitoring/incidents.jsonl`` so the alert is durable, auditable,
and visible in the Dagster UI. The retrain decision stays manual
(HITL): a human reviews the incident, then launches
``initial_benchmark_job`` (or a scoped retrain) themselves.
"""

import json
from datetime import datetime, timezone

import dagster as dg

from orchestrator.defs.monitoring.drift_evaluation import MONITORING_DIR

INCIDENTS_FILE = MONITORING_DIR / "incidents.jsonl"


@dg.asset(name="drift_alert", group_name="monitoring")
def drift_alert(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    report_path = MONITORING_DIR / "drift_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    window = report["current_window"]
    incident = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "type": "drift_alert",
        "window": f"{window['start']}_{window['end']}",
        "dataset_drift_score": report["dataset_drift_score"],
        "drifted_features_count": report["drifted_features_count"],
        "drifted_feature_names": report["drifted_feature_names"],
        "trailing_rmsle": report.get("trailing_rmsle"),
        "champion_version": report.get("champion_version"),
        "recommended_action": (
            "review drifted features + trailing RMSLE, then decide "
            "whether to launch a retrain job manually"
        ),
    }

    INCIDENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with INCIDENTS_FILE.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(incident) + "\n")

    context.log.warning(
        "DRIFT ALERT window=%s score=%.3f drifted=%s rmsle=%s — "
        "incident recorded, retrain requires manual launch",
        incident["window"],
        incident["dataset_drift_score"],
        incident["drifted_features_count"],
        incident["trailing_rmsle"],
    )

    return dg.MaterializeResult(
        metadata={
            "incident_window": dg.MetadataValue.text(incident["window"]),
            "dataset_drift_score": dg.MetadataValue.float(
                incident["dataset_drift_score"]
            ),
            "drifted_features_count": dg.MetadataValue.int(
                incident["drifted_features_count"]
            ),
            "incidents_file": dg.MetadataValue.text(INCIDENTS_FILE.name),
        }
    )
