"""Bronze -> Silver ETL for Favorita tables (in-process Polars).

Port of ``spark_jobs/etl_silver_favorita.py`` — same cleaning rules, same
output layout::

    s3://silver/sales/dt=YYYY-MM-DD/part-0.parquet          (dated tables)
    s3://silver/oil/dt=YYYY-MM-DD/part-0.parquet
    s3://silver/transactions/dt=YYYY-MM-DD/part-0.parquet
    s3://silver/holidays_events/dt=YYYY-MM-DD/part-0.parquet
    s3://silver/stores/part-0.parquet                        (dimension)

Silver = conformed data at the SAME grain as bronze: typing, dedup, null
handling only. No cross-row aggregates (that is Gold's job — see
mi_doc/notes/05_leakage_guardrails.md).

Overwrite semantics: only the ``dt=`` partitions present in this batch are
deleted and rewritten — earlier windows are never touched.
"""

from datetime import datetime, timezone
from typing import Any

import polars as pl

from orchestrator.compute.storage import delete_s3_prefix, s3_client

TABLE_SPECS: dict[str, dict[str, Any]] = {
    "sales": {"bronze_prefix": "sales", "silver_prefix": "sales", "dated": True},
    "oil": {"bronze_prefix": "exogenous/oil", "silver_prefix": "oil", "dated": True},
    "transactions": {
        "bronze_prefix": "reference/transactions",
        "silver_prefix": "transactions",
        "dated": True,
    },
    "holidays_events": {
        "bronze_prefix": "reference/holidays_events",
        "silver_prefix": "holidays_events",
        "dated": True,
    },
    "stores": {
        "bronze_prefix": "reference/stores",
        "silver_prefix": "stores",
        "dated": False,
    },
}


def _input_path(bronze_root: str, spec: dict[str, Any], window_key: str | None) -> str:
    prefix = spec["bronze_prefix"]
    if window_key:
        return f"{bronze_root}/{prefix}/window={window_key}/**/*.csv"
    return f"{bronze_root}/{prefix}/**/*.csv"


def _to_date(col: str) -> pl.Expr:
    return pl.col(col).str.to_date(strict=False)


def clean_sales(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        _to_date("date"),
        pl.col("store_nbr").cast(pl.Int64, strict=False),
        pl.col("sales").cast(pl.Float64, strict=False),
        pl.col("onpromotion").cast(pl.Int64, strict=False),
        pl.col("id").cast(pl.Int64, strict=False),
    )
    # keep the row with max id per (date, store_nbr, family)
    return (
        df.sort("id", descending=True)
        .unique(
            subset=["date", "store_nbr", "family"],
            keep="first",
            maintain_order=True,
        )
    )


def clean_oil(df: pl.DataFrame) -> pl.DataFrame:
    df = (
        df.with_columns(_to_date("date"), pl.col("dcoilwtico").cast(pl.Float64))
        .filter(pl.col("date").is_not_null())
        .sort("date")
        # forward-fill oil gaps (weekends/holidays have no quote — known pattern)
        .with_columns(pl.col("dcoilwtico").forward_fill())
        .unique(subset=["date"], keep="first", maintain_order=True)
    )
    return df


def clean_transactions(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        _to_date("date"),
        pl.col("store_nbr").cast(pl.Int64, strict=False),
        pl.col("transactions").cast(pl.Float64, strict=False),
    )
    return (
        df.sort("transactions", descending=True, nulls_last=True)
        .unique(subset=["date", "store_nbr"], keep="first", maintain_order=True)
    )


def clean_holidays(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        _to_date("date"),
        pl.col("transferred")
        .cast(pl.String)
        .str.to_lowercase()
        .str.strip_chars()
        .is_in(["true", "1", "yes"])
        .alias("transferred"),
    ).with_columns(
        is_holiday=~pl.col("transferred"),
        is_transfer_day=pl.col("transferred"),
    )
    return df.unique(maintain_order=True)


def clean_stores(df: pl.DataFrame) -> pl.DataFrame:
    df = df.with_columns(
        pl.col("store_nbr").cast(pl.Int64, strict=False),
        pl.col("cluster").cast(pl.Int64, strict=False),
    )
    return (
        df.sort("store_nbr", descending=True)
        .unique(subset=["store_nbr"], keep="first", maintain_order=True)
    )


CLEANERS = {
    "sales": clean_sales,
    "oil": clean_oil,
    "transactions": clean_transactions,
    "holidays_events": clean_holidays,
    "stores": clean_stores,
}


def _add_dt(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.col("date").dt.strftime("%Y-%m-%d").alias("dt")
    )


def _write_partitioned(df: pl.DataFrame, dst: str, client: Any) -> list[str]:
    """Write ``df`` (with a ``dt`` column) as ``dst/dt=<v>/part-0.parquet``.

    Only the ``dt=`` dirs present in ``df`` are deleted first — other windows
    keep their data.
    """
    written: list[str] = []
    for part in df.partition_by("dt"):
        dt = part["dt"][0]
        delete_s3_prefix(f"{dst}/dt={dt}", client)
        part.drop("dt").write_parquet(f"{dst}/dt={dt}/part-0.parquet")
        written.append(f"{dst}/dt={dt}")
    return written


def _write_flat(df: pl.DataFrame, dst: str, client: Any) -> list[str]:
    delete_s3_prefix(dst, client)
    df.write_parquet(f"{dst}/part-0.parquet")
    return [dst]


def run_silver(
    table: str,
    window_key: str | None,
    bronze_root: str = "s3://bronze",
    silver_root: str = "s3://silver",
) -> dict[str, Any]:
    spec = TABLE_SPECS[table]
    src = _input_path(bronze_root, spec, window_key)
    dst = f"{silver_root}/{spec['silver_prefix']}"

    lf = pl.scan_csv(src)
    rows_in = lf.select(pl.len()).collect().item()
    df = CLEANERS[table](lf.collect())

    client = s3_client()
    if spec["dated"]:
        df = _add_dt(df)
        paths = _write_partitioned(df, dst, client)
    else:
        paths = _write_flat(df, dst, client)

    has_date = "date" in df.columns
    stats = df.select(
        pl.len().alias("rows_out"),
        pl.col("date").min().alias("date_min") if has_date else pl.lit(None).alias("date_min"),
        pl.col("date").max().alias("date_max") if has_date else pl.lit(None).alias("date_max"),
    ).row(0)

    rows_out, date_min, date_max = stats
    return {
        "table": table,
        "window_key": window_key,
        "source": src,
        "destination": dst,
        "paths": paths,
        "rows_in": int(rows_in),
        "rows_out": int(rows_out),
        "date_min": str(date_min or ""),
        "date_max": str(date_max or ""),
        "duplicates_dropped": int(rows_in) - int(rows_out),
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
