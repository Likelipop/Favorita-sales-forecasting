"""Triage classifier — deterministic rules first, LLM hook optional.

The deterministic path covers every incident type we emit today and has
no external dependencies, so it always works offline. An LLM classifier
can be layered on later behind an env flag; until then the fallback IS
the classifier (per docs/05 design intent).
"""

from __future__ import annotations

from self_healer.playbooks import playbook_for
from self_healer.schemas import IncidentContext, PlaybookAction


def triage(incident: IncidentContext) -> list[PlaybookAction]:
    """Classify an incident and return proposed playbook actions.

    Currently a deterministic pass-through to the playbooks — kept as a
    separate function so an LLM classifier can be swapped in without
    touching callers.
    """
    return playbook_for(incident)
