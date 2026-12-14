import dagster as dg


@dg.asset(group_name="monitoring")
def drift_evaluation(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
