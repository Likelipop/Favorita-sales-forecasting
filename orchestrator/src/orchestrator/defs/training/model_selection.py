import dagster as dg


@dg.asset
def model_selection(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
