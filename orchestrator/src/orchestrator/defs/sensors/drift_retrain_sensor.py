"""Drift retrain sensor — alert on breached drift thresholds (Option A).

Polls the canonical drift report (``data/monitoring/drift_report.json``,
written by the ``drift_evaluation`` asset). When the latest evaluated
window breaches the alarm thresholds, the sensor launches the
``drift_alert`` asset — which records an incident for human review —
and advances its cursor so each window alerts at most once.

It deliberately does NOT launch retraining: on the 2.6 GB Docker VM an
auto-retrain can OOM-loop, and human approval before promotion is better
MLOps practice anyway (decision D1, ``mi_doc/final/progress.md``).
"""

import json

import dagster as dg

from orchestrator.defs.monitoring.drift_evaluation import MONITORING_DIR
from orchestrator.defs.monitoring.checks import (
    DRIFTED_COUNT_ALARM,
    DRIFT_SCORE_ALARM,
)

REPORT_PATH = MONITORING_DIR / "drift_report.json"


def _window_key(report: dict) -> str:
    window = report["current_window"]
    return f"{window['start']}_{window['end']}"


def _breached(report: dict) -> bool:
    return (
        float(report["dataset_drift_score"]) >= DRIFT_SCORE_ALARM
        or int(report["drifted_features_count"]) >= DRIFTED_COUNT_ALARM
    )


@dg.sensor(
    target=dg.AssetSelection.assets("drift_alert"),
    minimum_interval_seconds=300,
    default_status=dg.DefaultSensorStatus.RUNNING,
    description=(
        "Launches drift_alert when the latest drift_evaluation window "
        "breaches thresholds. Retrain stays manual (decision D1)."
    ),
)
def drift_retrain_sensor(context: dg.SensorEvaluationContext) -> dg.SensorResult:
    if not REPORT_PATH.is_file():
        return dg.SensorResult(skip_reason="no drift report yet")

    try:
        report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return dg.SensorResult(skip_reason=f"unreadable report: {exc}")

    window = _window_key(report)
    if window == context.cursor:
        return dg.SensorResult(skip_reason=f"window {window} already handled")

    if not _breached(report):
        # Cursor tracks the last *alerted* window only — deliberately not
        # advanced here, so re-materializing the same window after an
        # upstream fix can still alert if it later breaches.
        return dg.SensorResult(
            skip_reason=(
                f"window {window} within thresholds "
                f"(score={report['dataset_drift_score']:.3f})"
            )
        )

    context.log.warning(
        "drift thresholds breached on %s — launching drift_alert",
        window,
    )
    return dg.SensorResult(
        run_requests=[dg.RunRequest(run_key=f"drift-alert-{window}")],
        cursor=window,
    )
