import dagster as dg


@dg.asset
def gold_features(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
