import dagster as dg


@dg.asset(group_name="self_healing")
def agentic_triage(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
