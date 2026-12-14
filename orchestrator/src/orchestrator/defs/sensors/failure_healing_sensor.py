"""Failure healing sensor — minimal viable incident recorder.

Scans recent Dagster runs in FAILURE/CANCELED state and appends one JSON
line per *new* failure to ``data/monitoring/incidents.jsonl`` — the same
audit file ``drift_alert`` writes to. This is deliberately record-only:
no auto-remediation (Tier-3 playbooks are a stretch task, T7.9/T7.10).
A human reads the incident log in the Dagster UI / file and decides.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import dagster as dg

from orchestrator.defs.monitoring.drift_evaluation import MONITORING_DIR

INCIDENTS_FILE = MONITORING_DIR / "incidents.jsonl"
SCAN_LIMIT = 20


def _record_incident(run: dg.DagsterRun) -> None:
    incident = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "type": "run_failure",
        "run_id": run.run_id,
        "job_name": run.job_name,
        "status": run.status.value if run.status else None,
        "created_at": datetime.fromtimestamp(
            run.create_timestamp, tz=timezone.utc
        ).isoformat(),
    }
    INCIDENTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with INCIDENTS_FILE.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(incident) + "\n")


@dg.sensor(
    target=None,
    minimum_interval_seconds=300,
    default_status=dg.DefaultSensorStatus.RUNNING,
    description=(
        "Records new FAILED/CANCELED runs to incidents.jsonl. "
        "Record-only — remediation is manual."
    ),
)
def failure_healing_sensor(
    context: dg.SensorEvaluationContext,
) -> dg.SensorResult:
    cursor_ts = float(context.cursor) if context.cursor else 0.0

    runs = context.instance.get_runs(
        filters=dg.RunsFilter(
            statuses=[
                dg.DagsterRunStatus.FAILURE,
                dg.DagsterRunStatus.CANCELED,
            ]
        ),
        limit=SCAN_LIMIT,
    )
    # get_runs returns newest first; only record runs newer than cursor
    new_runs = [
        r for r in runs if r.update_timestamp > cursor_ts
    ]
    for run in sorted(new_runs, key=lambda r: r.update_timestamp):
        _record_incident(run)
        context.log.warning(
            "recorded %s run %s (job=%s)",
            run.status.value if run.status else "?",
            run.run_id,
            run.job_name,
        )

    newest = max((r.update_timestamp for r in runs), default=cursor_ts)
    return dg.SensorResult(cursor=str(newest))
