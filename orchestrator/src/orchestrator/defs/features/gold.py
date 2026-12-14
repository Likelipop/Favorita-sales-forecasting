"""Gold assets — ML-feature-ready tables at new grains, computed by Polars.

Each asset calls ``orchestrator.compute.gold_features.run_gold`` in-process
for one feature set and one window partition. Partition bounds the *output*
only — compute always reads full silver history so lag/rolling windows never
see the future (see ``05_leakage_guardrails.md``).
"""

import dagster as dg

from orchestrator.compute.gold_features import run_gold
from orchestrator.defs.compute.silver import (
    silver_holidays_events,
    silver_oil,
    silver_sales,
    silver_stores,
    silver_transactions,
)
from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY
from orchestrator.partitions import WINDOW_PARTITIONS


def _gold_asset(
    asset_name: str,
    feature_set: str,
    deps: list[dg.AssetsDefinition],
) -> dg.AssetsDefinition:
    @dg.asset(
        name=asset_name,
        group_name="gold",
        deps=deps,
        partitions_def=WINDOW_PARTITIONS,
        retry_policy=INFRA_RETRY_POLICY,
    )
    def _asset(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
        window_key = context.partition_key
        context.log.info(
            "%s: gold features feature_set=%s window=%s",
            asset_name,
            feature_set,
            window_key,
        )
        metadata = run_gold(feature_set=feature_set, window_key=window_key)
        return dg.MaterializeResult(
            metadata={
                key: dg.MetadataValue.text(str(metadata[key]))
                for key in (
                    "feature_set",
                    "window_key",
                    "window_start",
                    "window_end",
                    "rows_out",
                    "skipped",
                    "reason",
                )
                if key in metadata
            }
        )

    _asset.__name__ = asset_name
    return _asset


gold_sales_features = _gold_asset(
    "gold_sales_features",
    "sales_features",
    deps=[silver_sales, silver_transactions],
)
gold_calendar_features = _gold_asset(
    "gold_calendar_features",
    "calendar_features",
    deps=[silver_oil, silver_holidays_events],
)
gold_store_profile = _gold_asset(
    "gold_store_profile",
    "store_profile",
    deps=[silver_sales, silver_stores],
)


@dg.asset(
    name="gold_dim_store",
    group_name="gold",
    deps=[silver_stores],
    retry_policy=INFRA_RETRY_POLICY,
)
def gold_dim_store(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
    """Static store dimension (store_nbr -> type/city/state/cluster).

    Unpartitioned: store attributes are static, so one flat parquet is
    rewritten on each materialization. Downstream training joins this by
    ``store_nbr`` instead of carrying strings on the fact grain.
    """
    metadata = run_gold(feature_set="dim_store", window_key=None)
    return dg.MaterializeResult(
        metadata={
            "feature_set": dg.MetadataValue.text(metadata["feature_set"]),
            "rows_out": dg.MetadataValue.text(str(metadata["rows_out"])),
        }
    )
