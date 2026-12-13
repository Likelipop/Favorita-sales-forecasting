import dagster as dg


@dg.asset_check(asset=dg.AssetKey(['drift_evaluation']))
def checks(context: dg.AssetCheckExecutionContext) -> dg.AssetCheckResult: ...
