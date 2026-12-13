import dagster as dg


@dg.asset
def agentic_triage(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
