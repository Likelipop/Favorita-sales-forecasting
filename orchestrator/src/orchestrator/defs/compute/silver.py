"""Silver assets — one per table, mirroring ``bronze_*`` 1:1 in grain.

Each asset calls ``orchestrator.compute.silver_favorita.run_silver`` in-process
(Polars — no external cluster). ``deps=[bronze_*]`` declares lineage (and
auto-materializes stale upstream bronze) without passing data through the IO
manager — the compute reads bronze S3 prefixes directly.
"""

import dagster as dg

from orchestrator.compute.silver_favorita import run_silver
from orchestrator.defs.ingestion.bronze import (
    bronze_holidays_events,
    bronze_oil,
    bronze_sales,
    bronze_stores,
    bronze_transactions,
)
from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY
from orchestrator.partitions import WINDOW_PARTITIONS


def _silver_asset(
    asset_name: str,
    table: str,
    bronze_asset: dg.AssetsDefinition,
    partitioned: bool,
) -> dg.AssetsDefinition:
    @dg.asset(
        name=asset_name,
        deps=[bronze_asset],
        partitions_def=WINDOW_PARTITIONS if partitioned else None,
        retry_policy=INFRA_RETRY_POLICY,
    )
    def _asset(context: dg.AssetExecutionContext) -> dg.MaterializeResult:
        window_key = (
            context.partition_key if context.has_partition_key else None
        )
        context.log.info(
            "%s: silver ETL table=%s window=%s",
            asset_name,
            table,
            window_key or "all",
        )
        metadata = run_silver(table=table, window_key=window_key)
        return dg.MaterializeResult(
            metadata={
                key: dg.MetadataValue.text(str(metadata[key]))
                for key in (
                    "table",
                    "window_key",
                    "rows_in",
                    "rows_out",
                    "date_min",
                    "date_max",
                    "duplicates_dropped",
                    "source",
                    "destination",
                )
            }
        )

    _asset.__name__ = asset_name
    return _asset


silver_sales = _silver_asset(
    "silver_sales", "sales", bronze_sales, partitioned=True
)
silver_oil = _silver_asset("silver_oil", "oil", bronze_oil, partitioned=True)
silver_transactions = _silver_asset(
    "silver_transactions", "transactions", bronze_transactions, partitioned=False
)
silver_holidays_events = _silver_asset(
    "silver_holidays_events",
    "holidays_events",
    bronze_holidays_events,
    partitioned=False,
)
silver_stores = _silver_asset(
    "silver_stores", "stores", bronze_stores, partitioned=False
)
