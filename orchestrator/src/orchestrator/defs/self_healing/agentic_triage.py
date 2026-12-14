"""Agentic triage — classify new incidents and log proposed actions.

Reads the tail of ``data/monitoring/incidents.jsonl`` (records not yet
triaged, tracked via a cursor file), runs the deterministic triage
classifier, and appends proposed ``PlaybookAction``s to
``data/monitoring/actions.jsonl``. Advisory only — nothing is executed.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import dagster as dg

from orchestrator.defs.monitoring.drift_evaluation import MONITORING_DIR
from orchestrator.landing_zone import PROJECT_ROOT

# self_healer/ lives at the repo root, next to monitoring/ and simulation/
sys.path.insert(0, str(PROJECT_ROOT))
from self_healer.schemas import IncidentContext, IncidentType  # noqa: E402
from self_healer.triage_agent import triage  # noqa: E402

INCIDENTS_FILE = MONITORING_DIR / "incidents.jsonl"
ACTIONS_FILE = MONITORING_DIR / "actions.jsonl"
CURSOR_FILE = MONITORING_DIR / ".triage_cursor"


def _parse_incident(raw: dict) -> IncidentContext | None:
    try:
        incident_type = IncidentType(raw["type"])
    except (KeyError, ValueError):
        return None
    window = raw.get("window")
    if window is None and raw.get("current_window"):
        w = raw["current_window"]
        window = f"{w['start']}_{w['end']}"
    return IncidentContext(
        ts=datetime.fromisoformat(raw["ts"]),
        type=incident_type,
        window=window,
        run_id=raw.get("run_id"),
        job_name=raw.get("job_name"),
        status=raw.get("status"),
        dataset_drift_score=raw.get("dataset_drift_score"),
        drifted_features_count=raw.get("drifted_features_count"),
        drifted_feature_names=raw.get("drifted_feature_names") or [],
        trailing_rmsle=raw.get("trailing_rmsle"),
        raw=raw,
    )


@dg.asset(name="agentic_triage", group_name="self_healing")
def agentic_triage(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    if not INCIDENTS_FILE.is_file():
        return dg.MaterializeResult(
            metadata={"triaged": dg.MetadataValue.int(0)}
        )

    processed = 0
    if CURSOR_FILE.is_file():
        seen = int(CURSOR_FILE.read_text().strip() or "0")
    else:
        seen = 0

    lines = INCIDENTS_FILE.read_text(encoding="utf-8").splitlines()
    new_records = lines[seen:]

    ACTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with ACTIONS_FILE.open("a", encoding="utf-8") as out:
        for line in new_records:
            if not line.strip():
                continue
            raw = json.loads(line)
            incident = _parse_incident(raw)
            if incident is None:
                continue
            for action in triage(incident):
                out.write(
                    json.dumps(
                        {
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "incident_ts": raw.get("ts"),
                            "incident_type": incident.type.value,
                            "window": incident.window,
                            "action": action.action.value,
                            "target": action.target,
                            "reason": action.reason,
                            "requires_human_approval": (
                                action.requires_human_approval
                            ),
                        }
                    )
                    + "\n"
                )
            processed += 1

    CURSOR_FILE.write_text(str(len(lines)), encoding="utf-8")
    context.log.info("agentic_triage: %d new incident(s) triaged", processed)
    return dg.MaterializeResult(
        metadata={
            "triaged": dg.MetadataValue.int(processed),
            "actions_file": dg.MetadataValue.text(ACTIONS_FILE.name),
        }
    )
