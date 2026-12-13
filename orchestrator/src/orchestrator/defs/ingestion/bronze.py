"""Per-table Bronze assets: incremental ingest from ``data/incoming/`` to RustFS.

One asset per source table — never one asset for many files. Bronze is an
immutable landing zone: files are copied verbatim under a window-scoped prefix
and the manifest is marked ``uploaded``. No cleaning, joining, or aggregation
happens here (that is Silver's job).

Layout::

    s3://bronze/sales/window=<window_key>/<file>.csv          (partitioned)
    s3://bronze/exogenous/oil/window=<window_key>/<file>.csv  (partitioned)
    s3://bronze/reference/<table>/<file>.csv                  (dims, unpartitioned)
"""

from pathlib import Path
from typing import Any

import dagster as dg

from orchestrator.defs.resources import RustFSResource
from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY
from orchestrator.landing_zone import (
    INCOMING_ROOT,
    mark_uploaded,
    pending_entries,
)

from orchestrator.partitions import WINDOW_PARTITIONS

BRONZE_BUCKET = "bronze"


def _s3_key(prefix: str, window_key: str | None, filename: str, partitioned: bool) -> str:
    if partitioned:
        return f"{prefix}/window={window_key}/{filename}"
    return f"{prefix}/{filename}"


def ingest_pending_entries(
    *,
    table: str,
    prefix: str,
    partitioned: bool,
    client: Any,
    bucket: str = BRONZE_BUCKET,
    incoming_dir: Path | None = None,
    window_key: str | None = None,
) -> list[dict[str, Any]]:
    """Upload pending manifest entries for ``table`` to RustFS.

    Returns one record per uploaded file: ``{id, s3_key, dest, window_key}``.
    Entries whose local file is missing are skipped (the manifest keeps them
    pending so a later run can retry once the file arrives).
    """
    root = incoming_dir or INCOMING_ROOT
    uploaded: list[dict[str, Any]] = []
    for entry in pending_entries(table, window_key=window_key, incoming_dir=root):
        local = root / entry["dest"]
        if not local.is_file():
            continue
        filename = Path(entry["dest"]).name
        key = _s3_key(prefix, entry.get("window_key"), filename, partitioned)
        client.upload_file(str(local), bucket, key)
        uploaded.append(
            {
                "id": entry["id"],
                "s3_key": key,
                "dest": entry["dest"],
                "window_key": entry.get("window_key"),
            }
        )
    mark_uploaded(uploaded, incoming_dir=root)
    return uploaded


def _bronze_asset(
    asset_name: str,
    table: str,
    prefix: str,
    partitioned: bool,
) -> dg.AssetsDefinition:
    @dg.asset(
        name=asset_name,
        partitions_def=WINDOW_PARTITIONS if partitioned else None,
        retry_policy=INFRA_RETRY_POLICY,
    )
    def _asset(
        context: dg.AssetExecutionContext,
        rustfs: RustFSResource,
    ) -> dict[str, Any]:
        window_key = (
            context.partition_key if context.has_partition_key else None
        )
        uploaded = ingest_pending_entries(
            table=table,
            prefix=prefix,
            partitioned=partitioned,
            client=rustfs.get_client(),
            bucket=rustfs.bucket or BRONZE_BUCKET,
            window_key=window_key,
        )
        context.add_output_metadata(
            {
                "table": table,
                "window_key": window_key or "all",
                "uploaded_files": len(uploaded),
                "s3_prefix": f"s3://{rustfs.bucket or BRONZE_BUCKET}/{prefix}",
            }
        )
        context.log.info(
            "%s: uploaded %s file(s) for table=%s window=%s",
            asset_name,
            len(uploaded),
            table,
            window_key or "all",
        )
        return {
            "table": table,
            "window_key": window_key,
            "uploaded": uploaded,
        }

    _asset.__name__ = asset_name
    return _asset


bronze_sales = _bronze_asset(
    "bronze_sales", "sales", "sales", partitioned=True
)
bronze_oil = _bronze_asset(
    "bronze_oil", "oil", "exogenous/oil", partitioned=True
)
bronze_stores = _bronze_asset(
    "bronze_stores", "stores", "reference/stores", partitioned=False
)
bronze_transactions = _bronze_asset(
    "bronze_transactions", "transactions", "reference/transactions", partitioned=False
)
bronze_holidays_events = _bronze_asset(
    "bronze_holidays_events",
    "holidays_events",
    "reference/holidays_events",
    partitioned=False,
)
