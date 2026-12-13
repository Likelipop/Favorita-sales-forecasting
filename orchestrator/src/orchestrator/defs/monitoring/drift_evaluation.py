import dagster as dg


@dg.asset
def drift_evaluation(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
