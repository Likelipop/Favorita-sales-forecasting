"""Drift evaluation — score each fed window against its recent past.

For every ``favorita_window`` partition that has gold features, this asset
compares the window's feature distributions against a **trailing reference
window** (the ``REFERENCE_DAYS`` days immediately before the window start)
and scores the current ``@champion`` model on the window's ground truth.

Why trailing instead of the training baseline: level features (oil price,
promotion intensity) legitimately differ across years — vs the 4-year
baseline every batch would false-alarm (observed: score 0.833 on
val_holdout). "Drift" here means *changed vs recent past*; concept drift
is caught by ``trailing_rmsle``, which compares model error, not marginals.
Decision D5 in ``mi_doc/final/progress.md``.

Outputs (consumed by the exporter + sensor):
- ``data/monitoring/drift_report_<window_key>.json`` — per-window record
- ``data/monitoring/drift_report.json`` — latest report (canonical)
"""

import json
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import dagster as dg

from orchestrator.defs.features.gold import (
    gold_calendar_features,
    gold_dim_store,
    gold_sales_features,
    gold_store_profile,
)
from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY
from orchestrator.landing_zone import PROJECT_ROOT
from orchestrator.partitions import WINDOW_PARTITIONS

# monitoring/ lives at the repo root, one level above the orchestrator
# package — same layout inside the container (/opt/dagster/app).
sys.path.insert(0, str(PROJECT_ROOT))
from monitoring.evidently import drift_report  # noqa: E402

_WINDOW_KEY_RE = re.compile(
    r"^(?P<start>\d{4}-\d{2}-\d{2})_(?P<end>\d{4}-\d{2}-\d{2})$"
)

#: Trailing reference length. 28 days ≈ 4 weeks — long enough to smooth
#: weekly seasonality, short enough to stay "recent".
REFERENCE_DAYS = 28

MONITORING_DIR = PROJECT_ROOT / "data" / "monitoring"


@dg.asset(
    name="drift_evaluation",
    group_name="monitoring",
    deps=[
        gold_sales_features,
        gold_calendar_features,
        gold_store_profile,
        gold_dim_store,
    ],
    partitions_def=WINDOW_PARTITIONS,
    retry_policy=INFRA_RETRY_POLICY,
)
def drift_evaluation(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    window_key = context.partition_key
    match = _WINDOW_KEY_RE.match(window_key)
    if not match:
        return dg.MaterializeResult(
            metadata={
                "skipped": dg.MetadataValue.text(
                    f"partition '{window_key}' is not a date window"
                )
            }
        )

    current_start = date.fromisoformat(match["start"])
    current_end = date.fromisoformat(match["end"])
    reference_end = current_start - timedelta(days=1)
    reference_start = reference_end - timedelta(days=REFERENCE_DAYS - 1)

    context.log.info(
        "drift_evaluation window=%s reference=%s..%s",
        window_key,
        reference_start,
        reference_end,
    )

    report = drift_report.build_report(
        current_start=current_start,
        current_end=current_end,
        reference_start=reference_start,
        reference_end=reference_end,
    )

    # An empty side produces all-None PSI -> score 0.0, which would look
    # "clean" while actually meaning "no data". Fail loudly instead.
    rows = report["sample_rows"]
    if rows["reference"] == 0 or rows["current"] == 0:
        raise dg.Failure(
            description=(
                f"drift_evaluation: empty window data "
                f"(reference_rows={rows['reference']}, "
                f"current_rows={rows['current']}). "
                "Materialize bronze->silver->gold for this partition first."
            )
        )

    MONITORING_DIR.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2)
    window_file = MONITORING_DIR / f"drift_report_{window_key}.json"
    canonical_file = MONITORING_DIR / "drift_report.json"
    window_file.write_text(payload, encoding="utf-8")
    canonical_file.write_text(payload, encoding="utf-8")

    return dg.MaterializeResult(
        metadata={
            "window_key": dg.MetadataValue.text(window_key),
            "reference_window": dg.MetadataValue.text(
                f"{reference_start}..{reference_end}"
            ),
            "dataset_drift_score": dg.MetadataValue.float(
                report["dataset_drift_score"]
            ),
            "drifted_features_count": dg.MetadataValue.int(
                report["drifted_features_count"]
            ),
            "drifted_feature_names": dg.MetadataValue.json(
                report["drifted_feature_names"]
            ),
            "trailing_rmsle": dg.MetadataValue.float(
                report["trailing_rmsle"] or -1.0
            ),
            "champion_version": dg.MetadataValue.text(
                str(report["champion_version"])
            ),
            "report_file": dg.MetadataValue.text(window_file.name),
        }
    )
