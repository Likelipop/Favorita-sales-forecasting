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


@dg.asset(
    name="bronze_sales",
    group_name="bronze",
    partitions_def=WINDOW_PARTITIONS,
    io_manager_key="bronze_silver_io_manager",
    retry_policy=INFRA_RETRY_POLICY,
)
def bronze_sales(
    context: dg.AssetExecutionContext,
    rustfs: RustFSResource,
) -> dict[str, Any]:
    window_key = context.partition_key
    prefix = "sales"
    uploaded = ingest_pending_entries(
        table="sales",
        prefix=prefix,
        partitioned=True,
        client=rustfs.get_client(),
        bucket=rustfs.bucket or BRONZE_BUCKET,
        window_key=window_key,
    )
    context.add_output_metadata(
        {
            "table": "sales",
            "window_key": window_key,
            "uploaded_files": len(uploaded),
            "s3_prefix": f"s3://{rustfs.bucket or BRONZE_BUCKET}/{prefix}",
        }
    )
    context.log.info(
        "bronze_sales: uploaded %s file(s) for table=sales window=%s",
        len(uploaded),
        window_key,
    )
    return {
        "table": "sales",
        "window_key": window_key,
        "uploaded": uploaded,
    }


@dg.asset(
    name="bronze_oil",
    group_name="bronze",
    partitions_def=WINDOW_PARTITIONS,
    io_manager_key="bronze_silver_io_manager",
    retry_policy=INFRA_RETRY_POLICY,
)
def bronze_oil(
    context: dg.AssetExecutionContext,
    rustfs: RustFSResource,
) -> dict[str, Any]:
    window_key = context.partition_key
    prefix = "exogenous/oil"
    uploaded = ingest_pending_entries(
        table="oil",
        prefix=prefix,
        partitioned=True,
        client=rustfs.get_client(),
        bucket=rustfs.bucket or BRONZE_BUCKET,
        window_key=window_key,
    )
    context.add_output_metadata(
        {
            "table": "oil",
            "window_key": window_key,
            "uploaded_files": len(uploaded),
            "s3_prefix": f"s3://{rustfs.bucket or BRONZE_BUCKET}/{prefix}",
        }
    )
    context.log.info(
        "bronze_oil: uploaded %s file(s) for table=oil window=%s",
        len(uploaded),
        window_key,
    )
    return {
        "table": "oil",
        "window_key": window_key,
        "uploaded": uploaded,
    }


@dg.asset(
    name="bronze_stores",
    group_name="bronze",
    io_manager_key="bronze_silver_io_manager",
    retry_policy=INFRA_RETRY_POLICY,
)
def bronze_stores(
    context: dg.AssetExecutionContext,
    rustfs: RustFSResource,
) -> dict[str, Any]:
    prefix = "reference/stores"
    uploaded = ingest_pending_entries(
        table="stores",
        prefix=prefix,
        partitioned=False,
        client=rustfs.get_client(),
        bucket=rustfs.bucket or BRONZE_BUCKET,
    )
    context.add_output_metadata(
        {
            "table": "stores",
            "window_key": "all",
            "uploaded_files": len(uploaded),
            "s3_prefix": f"s3://{rustfs.bucket or BRONZE_BUCKET}/{prefix}",
        }
    )
    context.log.info(
        "bronze_stores: uploaded %s file(s) for table=stores window=all",
        len(uploaded),
    )
    return {"table": "stores", "window_key": None, "uploaded": uploaded}


@dg.asset(
    name="bronze_transactions",
    group_name="bronze",
    io_manager_key="bronze_silver_io_manager",
    retry_policy=INFRA_RETRY_POLICY,
)
def bronze_transactions(
    context: dg.AssetExecutionContext,
    rustfs: RustFSResource,
) -> dict[str, Any]:
    prefix = "reference/transactions"
    uploaded = ingest_pending_entries(
        table="transactions",
        prefix=prefix,
        partitioned=False,
        client=rustfs.get_client(),
        bucket=rustfs.bucket or BRONZE_BUCKET,
    )
    context.add_output_metadata(
        {
            "table": "transactions",
            "window_key": "all",
            "uploaded_files": len(uploaded),
            "s3_prefix": f"s3://{rustfs.bucket or BRONZE_BUCKET}/{prefix}",
        }
    )
    context.log.info(
        "bronze_transactions: uploaded %s file(s) for table=transactions window=all",
        len(uploaded),
    )
    return {"table": "transactions", "window_key": None, "uploaded": uploaded}


@dg.asset(
    name="bronze_holidays_events",
    group_name="bronze",
    io_manager_key="bronze_silver_io_manager",
    retry_policy=INFRA_RETRY_POLICY,
)
def bronze_holidays_events(
    context: dg.AssetExecutionContext,
    rustfs: RustFSResource,
) -> dict[str, Any]:
    prefix = "reference/holidays_events"
    uploaded = ingest_pending_entries(
        table="holidays_events",
        prefix=prefix,
        partitioned=False,
        client=rustfs.get_client(),
        bucket=rustfs.bucket or BRONZE_BUCKET,
    )
    context.add_output_metadata(
        {
            "table": "holidays_events",
            "window_key": "all",
            "uploaded_files": len(uploaded),
            "s3_prefix": f"s3://{rustfs.bucket or BRONZE_BUCKET}/{prefix}",
        }
    )
    context.log.info(
        "bronze_holidays_events: uploaded %s file(s) for table=holidays_events window=all",
        len(uploaded),
    )
    return {
        "table": "holidays_events",
        "window_key": None,
        "uploaded": uploaded,
    }
