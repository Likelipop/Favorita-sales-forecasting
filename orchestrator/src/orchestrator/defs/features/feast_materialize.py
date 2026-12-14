import dagster as dg


@dg.asset(group_name="feature_store")
def feast_materialize(context: dg.AssetExecutionContext) -> dg.MaterializeResult: ...
