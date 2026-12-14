"""Asset check — turn the drift score into a pass/fail signal.

Advisory only: a failure does not block anything by itself; the
``drift_retrain_sensor`` (T7.6) reads this signal to raise the human
alert. Thresholds are starting values to be tuned during the T7.11 demo
(see ``mi_doc/final/progress.md`` issue I7).
"""

import json
from pathlib import Path

import dagster as dg

from orchestrator.defs.monitoring.drift_evaluation import (
    MONITORING_DIR,
    drift_evaluation,
)
from orchestrator.partitions import WINDOW_PARTITIONS

#: Alarm thresholds — a window "fails" the check when EITHER fires.
#: score >= 15% of features drifting, or >= 3 features at once (a single
#: noisy feature shouldn't page anyone).
DRIFT_SCORE_ALARM = 0.15
DRIFTED_COUNT_ALARM = 3


@dg.asset_check(
    asset=drift_evaluation,
    name="drift_thresholds",
    partitions_def=WINDOW_PARTITIONS,
)
def drift_thresholds(context: dg.AssetCheckExecutionContext) -> dg.AssetCheckResult:
    try:
        window_key = context.partition_key
    except Exception:
        # non-partitioned invocation — fall back to the latest report
        window_key = None
    if window_key:
        report_path = MONITORING_DIR / f"drift_report_{window_key}.json"
    else:
        report_path = MONITORING_DIR / "drift_report.json"

    if not report_path.is_file():
        return dg.AssetCheckResult(
            passed=False,
            severity=dg.AssetCheckSeverity.WARN,
            description=(
                f"no drift report found at {report_path} — "
                "run drift_evaluation for this partition first"
            ),
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    score = float(report["dataset_drift_score"])
    count = int(report["drifted_features_count"])
    rmsle = report.get("trailing_rmsle")

    failed = score >= DRIFT_SCORE_ALARM or count >= DRIFTED_COUNT_ALARM
    return dg.AssetCheckResult(
        passed=not failed,
        severity=(
            dg.AssetCheckSeverity.ERROR
            if failed
            else dg.AssetCheckSeverity.WARN
        ),
        description=(
            f"drift_score={score:.3f} drifted_features={count} "
            f"rmsle={rmsle} window={report['current_window']}"
        ),
        metadata={
            "dataset_drift_score": dg.MetadataValue.float(score),
            "drifted_features_count": dg.MetadataValue.int(count),
            "drifted_feature_names": dg.MetadataValue.json(
                report["drifted_feature_names"]
            ),
            "trailing_rmsle": dg.MetadataValue.float(rmsle or -1.0),
            "report_file": dg.MetadataValue.text(report_path.name),
        },
    )
