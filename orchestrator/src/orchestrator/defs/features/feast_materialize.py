import dagster as dg


@dg.asset
def feast_materialize(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
