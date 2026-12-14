"""Silver assets — clean each Bronze table into a conformed Polars DataFrame."""

import dagster as dg
import polars as pl

from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY
from orchestrator.partitions import WINDOW_PARTITIONS


@dg.asset(
    name="silver_sales",
    group_name="silver",
    partitions_def=WINDOW_PARTITIONS,
    io_manager_key="bronze_silver_io_manager",
    retry_policy=INFRA_RETRY_POLICY,
)
def silver_sales(
    context: dg.AssetExecutionContext,
    bronze_sales: pl.DataFrame,
) -> pl.DataFrame:
    window_key = context.partition_key
    source = f"s3://bronze/sales/window={window_key}/**/*.csv"
    destination = "s3://silver/sales"
    rows_in = bronze_sales.height

    context.log.info(
        "silver_sales: silver ETL table=sales window=%s", window_key
    )
    df = (
        bronze_sales.with_columns(
            pl.col("date").str.to_date(strict=False),
            pl.col("store_nbr").cast(pl.Int64, strict=False),
            pl.col("sales").cast(pl.Float64, strict=False),
            pl.col("onpromotion").cast(pl.Int64, strict=False),
            pl.col("id").cast(pl.Int64, strict=False),
        )
        .sort("id", descending=True)
        .unique(
            subset=["date", "store_nbr", "family"],
            keep="first",
            maintain_order=True,
        )
        .with_columns(pl.col("date").dt.strftime("%Y-%m-%d").alias("dt"))
    )

    rows_out = df.height
    context.add_output_metadata(
        {
            "table": dg.MetadataValue.text("sales"),
            "window_key": dg.MetadataValue.text(window_key),
            "rows_in": dg.MetadataValue.text(str(rows_in)),
            "rows_out": dg.MetadataValue.text(str(rows_out)),
            "date_min": dg.MetadataValue.text(str(df["date"].min() or "")),
            "date_max": dg.MetadataValue.text(str(df["date"].max() or "")),
            "duplicates_dropped": dg.MetadataValue.text(str(rows_in - rows_out)),
            "source": dg.MetadataValue.text(source),
            "destination": dg.MetadataValue.text(destination),
        }
    )
    return df


@dg.asset(
    name="silver_oil",
    group_name="silver",
    partitions_def=WINDOW_PARTITIONS,
    io_manager_key="bronze_silver_io_manager",
    retry_policy=INFRA_RETRY_POLICY,
)
def silver_oil(
    context: dg.AssetExecutionContext,
    bronze_oil: pl.DataFrame,
) -> pl.DataFrame:
    window_key = context.partition_key
    source = f"s3://bronze/exogenous/oil/window={window_key}/**/*.csv"
    destination = "s3://silver/oil"
    rows_in = bronze_oil.height

    context.log.info("silver_oil: silver ETL table=oil window=%s", window_key)
    df = (
        bronze_oil.with_columns(
            pl.col("date").str.to_date(strict=False),
            pl.col("dcoilwtico").cast(pl.Float64),
        )
        .filter(pl.col("date").is_not_null())
        .sort("date")
        .with_columns(pl.col("dcoilwtico").forward_fill())
        .unique(subset=["date"], keep="first", maintain_order=True)
        .with_columns(pl.col("date").dt.strftime("%Y-%m-%d").alias("dt"))
    )

    rows_out = df.height
    context.add_output_metadata(
        {
            "table": dg.MetadataValue.text("oil"),
            "window_key": dg.MetadataValue.text(window_key),
            "rows_in": dg.MetadataValue.text(str(rows_in)),
            "rows_out": dg.MetadataValue.text(str(rows_out)),
            "date_min": dg.MetadataValue.text(str(df["date"].min() or "")),
            "date_max": dg.MetadataValue.text(str(df["date"].max() or "")),
            "duplicates_dropped": dg.MetadataValue.text(str(rows_in - rows_out)),
            "source": dg.MetadataValue.text(source),
            "destination": dg.MetadataValue.text(destination),
        }
    )
    return df


@dg.asset(
    name="silver_transactions",
    group_name="silver",
    io_manager_key="bronze_silver_io_manager",
    retry_policy=INFRA_RETRY_POLICY,
)
def silver_transactions(
    context: dg.AssetExecutionContext,
    bronze_transactions: pl.DataFrame,
) -> pl.DataFrame:
    source = "s3://bronze/reference/transactions/**/*.csv"
    destination = "s3://silver/transactions"
    rows_in = bronze_transactions.height

    context.log.info("silver_transactions: silver ETL table=transactions window=all")
    df = (
        bronze_transactions.with_columns(
            pl.col("date").str.to_date(strict=False),
            pl.col("store_nbr").cast(pl.Int64, strict=False),
            pl.col("transactions").cast(pl.Float64, strict=False),
        )
        .sort("transactions", descending=True, nulls_last=True)
        .unique(
            subset=["date", "store_nbr"],
            keep="first",
            maintain_order=True,
        )
        .with_columns(pl.col("date").dt.strftime("%Y-%m-%d").alias("dt"))
    )

    rows_out = df.height
    context.add_output_metadata(
        {
            "table": dg.MetadataValue.text("transactions"),
            "window_key": dg.MetadataValue.text("None"),
            "rows_in": dg.MetadataValue.text(str(rows_in)),
            "rows_out": dg.MetadataValue.text(str(rows_out)),
            "date_min": dg.MetadataValue.text(str(df["date"].min() or "")),
            "date_max": dg.MetadataValue.text(str(df["date"].max() or "")),
            "duplicates_dropped": dg.MetadataValue.text(str(rows_in - rows_out)),
            "source": dg.MetadataValue.text(source),
            "destination": dg.MetadataValue.text(destination),
        }
    )
    return df


@dg.asset(
    name="silver_holidays_events",
    group_name="silver",
    io_manager_key="bronze_silver_io_manager",
    retry_policy=INFRA_RETRY_POLICY,
)
def silver_holidays_events(
    context: dg.AssetExecutionContext,
    bronze_holidays_events: pl.DataFrame,
) -> pl.DataFrame:
    source = "s3://bronze/reference/holidays_events/**/*.csv"
    destination = "s3://silver/holidays_events"
    rows_in = bronze_holidays_events.height

    context.log.info(
        "silver_holidays_events: silver ETL table=holidays_events window=all"
    )
    df = (
        bronze_holidays_events.with_columns(
            pl.col("date").str.to_date(strict=False),
            pl.col("transferred")
            .cast(pl.String)
            .str.to_lowercase()
            .str.strip_chars()
            .is_in(["true", "1", "yes"])
            .alias("transferred"),
        )
        .with_columns(
            is_holiday=~pl.col("transferred"),
            is_transfer_day=pl.col("transferred"),
        )
        .unique(maintain_order=True)
        .with_columns(pl.col("date").dt.strftime("%Y-%m-%d").alias("dt"))
    )

    rows_out = df.height
    context.add_output_metadata(
        {
            "table": dg.MetadataValue.text("holidays_events"),
            "window_key": dg.MetadataValue.text("None"),
            "rows_in": dg.MetadataValue.text(str(rows_in)),
            "rows_out": dg.MetadataValue.text(str(rows_out)),
            "date_min": dg.MetadataValue.text(str(df["date"].min() or "")),
            "date_max": dg.MetadataValue.text(str(df["date"].max() or "")),
            "duplicates_dropped": dg.MetadataValue.text(str(rows_in - rows_out)),
            "source": dg.MetadataValue.text(source),
            "destination": dg.MetadataValue.text(destination),
        }
    )
    return df


@dg.asset(
    name="silver_stores",
    group_name="silver",
    io_manager_key="bronze_silver_io_manager",
    retry_policy=INFRA_RETRY_POLICY,
)
def silver_stores(
    context: dg.AssetExecutionContext,
    bronze_stores: pl.DataFrame,
) -> pl.DataFrame:
    source = "s3://bronze/reference/stores/**/*.csv"
    destination = "s3://silver/stores"
    rows_in = bronze_stores.height

    context.log.info("silver_stores: silver ETL table=stores window=all")
    df = (
        bronze_stores.with_columns(
            pl.col("store_nbr").cast(pl.Int64, strict=False),
            pl.col("cluster").cast(pl.Int64, strict=False),
        )
        .sort("store_nbr", descending=True)
        .unique(
            subset=["store_nbr"],
            keep="first",
            maintain_order=True,
        )
    )

    rows_out = df.height
    context.add_output_metadata(
        {
            "table": dg.MetadataValue.text("stores"),
            "window_key": dg.MetadataValue.text("None"),
            "rows_in": dg.MetadataValue.text(str(rows_in)),
            "rows_out": dg.MetadataValue.text(str(rows_out)),
            "date_min": dg.MetadataValue.text(""),
            "date_max": dg.MetadataValue.text(""),
            "duplicates_dropped": dg.MetadataValue.text(str(rows_in - rows_out)),
            "source": dg.MetadataValue.text(source),
            "destination": dg.MetadataValue.text(destination),
        }
    )
    return df
