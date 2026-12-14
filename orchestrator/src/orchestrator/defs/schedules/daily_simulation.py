"""Daily simulation schedule — feed the next pending batch.

Returns a RunRequest for ``simulation_feed`` (``step=None`` → the asset
picks the first unfed step itself) when the configured scenario still has
pending steps; SkipReason otherwise. The scenario comes from the
``DAILY_SIMULATION_SCENARIO`` env var (default ``act2_replay``).

Default status is STOPPED: auto-feeding is opt-in because each fed batch
should be observed through bronze→silver→gold→drift_evaluation before
the next one arrives — that sequencing is the demo story, not a race.
"""

import os

import dagster as dg

from orchestrator.defs.simulation.feed import find_pending_step


@dg.schedule(
    cron_schedule="@daily",
    target=dg.AssetSelection.assets("simulation_feed"),
    default_status=dg.DefaultScheduleStatus.STOPPED,
    description=(
        "Feeds the next pending simulation batch for "
        "DAILY_SIMULATION_SCENARIO (default act2_replay)."
    ),
)
def daily_simulation(
    context: dg.ScheduleEvaluationContext,
) -> dg.RunRequest | dg.SkipReason:
    scenario = os.getenv("DAILY_SIMULATION_SCENARIO", "act2_replay")
    pending = find_pending_step(scenario)
    if pending is None:
        return dg.SkipReason(
            f"scenario '{scenario}' has no pending steps"
        )
    return dg.RunRequest(
        run_key=f"daily-feed-{scenario}-{pending.index}",
        run_config={
            "ops": {
                "simulation_feed": {
                    "config": {"scenario": scenario, "step": None}
                }
            }
        },
    )
