"""Deterministic remediation playbooks — incident in, actions out.

Each playbook is a pure function: given an ``IncidentContext`` it returns
the list of ``PlaybookAction``s that *would* remediate it, safest first.
Nothing executes automatically — every action carries
``requires_human_approval=True`` and a reason for the audit log.
"""

from __future__ import annotations

from self_healer.schemas import (
    IncidentContext,
    IncidentType,
    PlaybookAction,
    PlaybookActionType,
)

#: Drift score above which a retrain review is recommended on top of
#: the standard alert-only action.
RETRAIN_REVIEW_SCORE = 0.30


def playbook_for(incident: IncidentContext) -> list[PlaybookAction]:
    """Dispatch to the playbook matching the incident type."""
    if incident.type == IncidentType.RUN_FAILURE:
        return _run_failure_playbook(incident)
    if incident.type == IncidentType.DRIFT_ALERT:
        return _drift_playbook(incident)
    return [
        PlaybookAction(
            action=PlaybookActionType.ALERT_ONLY,
            target=incident.type.value,
            reason="no playbook registered for this incident type",
        )
    ]


def _run_failure_playbook(incident: IncidentContext) -> list[PlaybookAction]:
    actions = [
        PlaybookAction(
            action=PlaybookActionType.RETRY_WITH_BACKOFF,
            target=incident.job_name or incident.run_id or "unknown",
            reason=(
                f"run {incident.run_id} ended {incident.status}; "
                "INFRA_RETRY_POLICY already retried transient errors — "
                "a manual retry is only warranted for non-transient causes"
            ),
        ),
        PlaybookAction(
            action=PlaybookActionType.ALERT_ONLY,
            target=incident.run_id or "unknown",
            reason="failure recorded for human review; no auto-remediation",
        ),
    ]
    # Contract-check failures mean bad data — quarantine is the documented
    # remediation (see docs/05 act5_bad_contract).
    if incident.status and "check" in (incident.job_name or ""):
        actions.insert(
            0,
            PlaybookAction(
                action=PlaybookActionType.QUARANTINE_BATCH,
                target=incident.window or "unknown",
                reason=(
                    "contract check failure implies malformed batch — "
                    "move files to data/incoming/quarantine/ before retry"
                ),
            ),
        )
    return actions


def _drift_playbook(incident: IncidentContext) -> list[PlaybookAction]:
    score = incident.dataset_drift_score or 0.0
    actions = [
        PlaybookAction(
            action=PlaybookActionType.ALERT_ONLY,
            target=incident.window or "unknown",
            reason=(
                f"drift score {score:.3f} with "
                f"{incident.drifted_features_count or 0} drifted features "
                f"({', '.join(incident.drifted_feature_names[:5])})"
            ),
        )
    ]
    if score >= RETRAIN_REVIEW_SCORE:
        actions.append(
            PlaybookAction(
                action=PlaybookActionType.REVIEW_RETRAIN,
                target=incident.window or "unknown",
                reason=(
                    f"drift score {score:.3f} >= {RETRAIN_REVIEW_SCORE} — "
                    "recommend reviewing trailing RMSLE and launching a "
                    "manual retrain (initial_benchmark_job)"
                ),
            )
        )
    return actions
