import dagster as dg


@dg.asset
def baseline_models(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
