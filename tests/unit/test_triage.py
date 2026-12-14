"""Unit tests for the deterministic self-healing triage."""

from datetime import datetime, timezone

from self_healer.playbooks import RETRAIN_REVIEW_SCORE, playbook_for
from self_healer.schemas import (
    IncidentContext,
    IncidentType,
    PlaybookActionType,
)
from self_healer.triage_agent import triage


def _incident(**kwargs) -> IncidentContext:
    base = {
        "ts": datetime.now(timezone.utc),
        "type": IncidentType.DRIFT_ALERT,
        "window": "2017-04-01_2017-04-07",
    }
    base.update(kwargs)
    return IncidentContext(**base)


def test_drift_alert_low_score_is_alert_only():
    actions = triage(_incident(dataset_drift_score=0.10))
    assert [a.action for a in actions] == [PlaybookActionType.ALERT_ONLY]
    assert all(a.requires_human_approval for a in actions)


def test_drift_alert_high_score_adds_retrain_review():
    actions = triage(
        _incident(
            dataset_drift_score=RETRAIN_REVIEW_SCORE + 0.01,
            drifted_features_count=5,
            drifted_feature_names=["oil_roll_mean_7d"],
        )
    )
    kinds = [a.action for a in actions]
    assert PlaybookActionType.ALERT_ONLY in kinds
    assert PlaybookActionType.REVIEW_RETRAIN in kinds


def test_run_failure_proposes_retry_and_alert():
    actions = playbook_for(
        _incident(
            type=IncidentType.RUN_FAILURE,
            run_id="abc123",
            job_name="__ASSET_JOB",
            status="FAILURE",
        )
    )
    kinds = [a.action for a in actions]
    assert PlaybookActionType.RETRY_WITH_BACKOFF in kinds
    assert PlaybookActionType.ALERT_ONLY in kinds


def test_every_action_requires_human_approval():
    for incident in (
        _incident(dataset_drift_score=0.9),
        _incident(type=IncidentType.RUN_FAILURE, run_id="x", status="FAILURE"),
    ):
        for action in triage(incident):
            assert action.requires_human_approval is True
            assert action.reason  # auditability: every action explains itself
