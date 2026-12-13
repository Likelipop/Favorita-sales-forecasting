import dagster as dg


@dg.schedule(cron_schedule="@daily", target="*")
def daily_simulation(context: dg.ScheduleEvaluationContext) -> dg.RunRequest | dg.SkipReason:
    return dg.SkipReason("Skipping. Change this to return a RunRequest to launch a run.")
