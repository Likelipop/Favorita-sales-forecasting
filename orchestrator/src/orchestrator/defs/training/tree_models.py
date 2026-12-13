import dagster as dg


@dg.asset
def tree_models(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
