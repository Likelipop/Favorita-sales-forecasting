import dagster as dg


@dg.asset
def drift_batches(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
