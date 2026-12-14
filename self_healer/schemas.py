"""Pydantic models for self-healing incidents and playbook actions.

An ``IncidentContext`` is a normalized view of something that went wrong
(a failed Dagster run or a drift alert); a ``PlaybookAction`` is a single
*proposed* remediation. Actions are advisory — nothing here executes
destructive operations; the human approves before anything runs.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class IncidentType(str, Enum):
    RUN_FAILURE = "run_failure"
    DRIFT_ALERT = "drift_alert"


class PlaybookActionType(str, Enum):
    """Safe, pre-approved remediation verbs — never destructive."""

    QUARANTINE_BATCH = "quarantine_batch"
    RETRY_WITH_BACKOFF = "retry_with_backoff"
    EXPAND_WINDOW = "expand_window"
    REVIEW_RETRAIN = "review_retrain"
    ALERT_ONLY = "alert_only"


class IncidentContext(BaseModel):
    """Normalized incident, built from an incidents.jsonl record."""

    ts: datetime
    type: IncidentType
    window: str | None = None
    run_id: str | None = None
    job_name: str | None = None
    status: str | None = None
    dataset_drift_score: float | None = None
    drifted_features_count: int | None = None
    drifted_feature_names: list[str] = Field(default_factory=list)
    trailing_rmsle: float | None = None
    raw: dict[str, Any] = Field(default_factory=dict)


class PlaybookAction(BaseModel):
    """One proposed remediation with a human-readable reason."""

    action: PlaybookActionType
    target: str
    reason: str
    requires_human_approval: bool = True
