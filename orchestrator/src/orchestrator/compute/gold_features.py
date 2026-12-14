"""Silver -> Gold feature engineering (in-process Polars).

Port of ``spark_jobs/features_gold_favorita.py``. Three feature sets:

- ``sales_features``    grain (store_nbr, family, date) — lag/rolling sales features
- ``calendar_features`` grain (date) — calendar, holiday, lagged oil features
- ``store_profile``     grain (store_nbr) — store dims + trailing-90d baselines

Leakage rules enforced here (see mi_doc/notes/05_leakage_guardrails.md):

- Every sales-derived feature for target date D uses data <= D-1:
  ``shift(k)`` is inherently safe; rolling windows are computed on the
  shifted series (``shift(1).rolling_*(N)`` == Spark ``rowsBetween(-N, -1)``).
- ``transactions`` features are lagged one day (no same-day availability).
- Oil features use ``dcoilwtico`` of D-1 or earlier.
- ``store_profile`` baselines use the 90 days *before the window start* —
  never data inside the window being scored.
- ``event_timestamp`` = the forecast target date; the row's contents are
  already knowable-time safe.

Output (month dirs, day files — replays overwrite per-day safely)::

    s3://gold/<feature_set>/dt=YYYY-MM/part-YYYY-MM-DD.parquet
    data/gold/<feature_set>/dt=YYYY-MM/part-YYYY-MM-DD.parquet   (local mirror)

``dim_store`` is the exception: a static ~54-row dimension table written
flat as ``dim_store/part-0.parquet`` (no ``dt`` partition).
"""

import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl

from orchestrator.compute.storage import (
    delete_s3_object,
    delete_s3_prefix,
    s3_client,
)

FEATURE_SETS = ("sales_features", "calendar_features", "store_profile")
_WINDOW_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})$")

GOLD_KEYS = ["store_nbr", "family"]


def parse_window(window_key: str | None) -> tuple[date, date] | None:
    """Return (start, end) dates, or None for non-window keys like ``reference``."""
    if not window_key:
        return None
    match = _WINDOW_RE.match(window_key)
    if not match:
        return None
    return date.fromisoformat(match.group(1)), date.fromisoformat(match.group(2))


def _scan_silver(silver_root: str, table: str) -> pl.LazyFrame:
    """Scan a silver table. Dated tables live under ``dt=`` dirs (hive-style);
    ``stores`` is a flat parquet."""
    if table == "stores":
        return pl.scan_parquet(f"{silver_root}/{table}/*.parquet")
    return pl.scan_parquet(f"{silver_root}/{table}/**/*.parquet")


def _with_event_ts(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns(
        pl.col("date").cast(pl.Datetime("us")).alias("event_timestamp"),
        pl.lit(datetime.now(timezone.utc)).alias("created"),
    )


def _default_gold_local() -> str | None:
    repo_root = Path(__file__).resolve().parents[4]
    for candidate in (
        Path("data/gold"),
        repo_root / "data/gold",
        Path("/opt/dagster/app/data/gold"),
    ):
        if candidate.parent.exists():
            return str(candidate)
    return None


def _write_gold_partitioned(
    df: pl.DataFrame, feature_set: str, gold_root: str, gold_local: str | None
) -> list[str]:
    """Write ``dt=<month>/part-<day>.parquet`` partitions to S3 + local mirror.

    ``dt`` holds ``YYYY-MM`` (month-level pruning); each file is named by its
    day so re-running any day window overwrites exactly that file — the same
    replay-safety property the old ``dt=YYYY-MM-DD`` layout had.
    """
    client = s3_client()
    written: list[str] = []

    s3_dst = f"{gold_root}/{feature_set}"
    for month_part in df.partition_by("dt"):
        month = month_part["dt"][0]
        for day_part in month_part.partition_by("date"):
            day = day_part["date"][0].isoformat()
            key = f"{s3_dst}/dt={month}/part-{day}.parquet"
            delete_s3_object(key, client)
            day_part.drop("dt").write_parquet(key)
            written.append(key)

    if gold_local:
        try:
            local_dst = Path(gold_local) / feature_set
            for month_part in df.partition_by("dt"):
                month = month_part["dt"][0]
                for day_part in month_part.partition_by("date"):
                    day = day_part["date"][0].isoformat()
                    pdir = local_dst / f"dt={month}"
                    pdir.mkdir(parents=True, exist_ok=True)
                    target = pdir / f"part-{day}.parquet"
                    for old in pdir.glob(f"part-{day}*.parquet"):
                        if old != target:
                            old.unlink()
                    day_part.drop("dt").write_parquet(str(target))
        except Exception as error:  # local mirror is best-effort
            print(f"WARNING: local gold mirror failed: {error}")
    return written


def _write_dim_store(
    df: pl.DataFrame, gold_root: str, gold_local: str | None
) -> list[str]:
    """Write the static store dimension as a single flat parquet."""
    client = s3_client()
    written: list[str] = []
    dst = f"{gold_root}/dim_store"
    delete_s3_prefix(dst, client)
    df.write_parquet(f"{dst}/part-0.parquet")
    written.append(f"{dst}/part-0.parquet")
    if gold_local:
        try:
            local_dst = Path(gold_local) / "dim_store"
            local_dst.mkdir(parents=True, exist_ok=True)
            for old in local_dst.glob("*.parquet"):
                old.unlink()
            df.write_parquet(str(local_dst / "part-0.parquet"))
        except Exception as error:  # local mirror is best-effort
            print(f"WARNING: local gold mirror failed: {error}")
    return written


# ---------------------------------------------------------------- sales features


def build_sales_features(silver_root: str) -> pl.DataFrame:
    sales = _scan_silver(silver_root, "sales")
    transactions = _scan_silver(silver_root, "transactions")

    # transactions of D-1 become a feature for date D (never same-day)
    txn_lag = transactions.select(
        pl.col("store_nbr"),
        (pl.col("date") + pl.duration(days=1)).alias("date"),
        pl.col("transactions").alias("transactions_lag_1d"),
    )

    # sort first so shift/rolling inside over() follow date order per group
    df = (
        sales.join(txn_lag, on=["store_nbr", "date"], how="left")
        .sort([*GOLD_KEYS, "date"])
        .collect()
        .with_columns(
            pl.col("sales").shift(1).over(GOLD_KEYS).alias("sales_lag_1d"),
            pl.col("sales").shift(7).over(GOLD_KEYS).alias("sales_lag_7d"),
            pl.col("sales").shift(14).over(GOLD_KEYS).alias("sales_lag_14d"),
            pl.col("sales").shift(28).over(GOLD_KEYS).alias("sales_lag_28d"),
            # shift(1).rolling_*(N) == Spark rowsBetween(-N, -1): N rows before
            # the current row, current row excluded
            pl.col("sales").shift(1).rolling_mean(7).over(GOLD_KEYS).alias("sales_roll_mean_7d"),
            pl.col("sales").shift(1).rolling_mean(28).over(GOLD_KEYS).alias("sales_roll_mean_28d"),
            pl.col("sales").shift(1).rolling_std(28).over(GOLD_KEYS).alias("sales_roll_std_28d"),
            pl.col("onpromotion").shift(1).over(GOLD_KEYS).alias("onpromotion_lag_1d"),
            # composite entity key for Feast/training: "<store_nbr>_<family>"
            pl.concat_str(
                pl.col("store_nbr").cast(pl.String),
                pl.col("family"),
                separator="_",
            ).alias("store_family_id"),
        )
    )
    return _with_event_ts(df)


# -------------------------------------------------------------- calendar features


def build_calendar_features(
    silver_root: str, start: date, end: date
) -> pl.DataFrame:
    dates = pl.DataFrame(
        {"date": pl.date_range(start, end, interval="1d", eager=True)}
    )

    oil = _scan_silver(silver_root, "oil")
    # oil feature for date D uses oil row of D-1 (published with a lag)
    oil_feat = (
        oil.sort("date")
        .with_columns(
            pl.col("dcoilwtico").alias("dcoilwtico_lag_1d"),
            pl.col("dcoilwtico").shift(1).rolling_mean(7).alias("oil_roll_mean_7d"),
            (pl.col("date") + pl.duration(days=1)).alias("feature_date"),
        )
        .select("feature_date", "dcoilwtico_lag_1d", "oil_roll_mean_7d")
        .collect()
    )

    holidays = _scan_silver(silver_root, "holidays_events")
    holiday_agg = (
        holidays.group_by("date")
        .agg(
            pl.col("is_holiday").sum().alias("holiday_count"),
            pl.col("is_transfer_day").sum().alias("transfer_day_count"),
            pl.when(pl.col("is_holiday"))
            .then(pl.col("type"))
            .otherwise(None)
            .max()
            .alias("holiday_type"),
        )
        .with_columns(
            is_holiday=pl.col("holiday_count") > 0,
            is_transfer_day=pl.col("transfer_day_count") > 0,
        )
        .collect()
    )

    df = (
        dates.join(oil_feat, left_on="date", right_on="feature_date", how="left")
        .join(holiday_agg, on="date", how="left")
        .with_columns(
            weekday=pl.col("date").dt.weekday(),  # ISO: Mon=1 .. Sun=7
            day_of_month=pl.col("date").dt.day(),
        )
        .with_columns(
            is_weekend=pl.col("weekday").is_in([6, 7]),
            is_month_start=pl.col("day_of_month") == 1,
            is_month_end=pl.col("date") == pl.col("date").dt.month_end(),
        )
        .with_columns(
            is_payday=(pl.col("day_of_month") == 15)
            | (pl.col("date") == pl.col("date").dt.month_end()),
            holiday_count=pl.col("holiday_count").fill_null(0),
            transfer_day_count=pl.col("transfer_day_count").fill_null(0),
            is_holiday=pl.col("is_holiday").fill_null(False),
            is_transfer_day=pl.col("is_transfer_day").fill_null(False),
            holiday_type=pl.col("holiday_type").fill_null("None"),
        )
    )
    return _with_event_ts(df)


# --------------------------------------------------------------- store profile


def build_store_profile(
    silver_root: str, start: date, end: date
) -> pl.DataFrame:
    """Daily-grain store profile: (store_nbr, date) rows for dates in the
    window, with trailing-90d baselines ending at D-1 (never inside D)."""
    stores = _scan_silver(silver_root, "stores")
    sales = _scan_silver(silver_root, "sales")

    daily = (
        sales.group_by("store_nbr", "date")
        .agg(
            pl.col("sales").sum().alias("day_sales"),
            pl.col("onpromotion").mean().alias("day_onpromotion"),
        )
        .sort(["store_nbr", "date"])
        .collect()
        .with_columns(
            # trailing 90d ending D-1: shift(1) then rolling over prior rows
            pl.col("day_sales")
            .shift(1)
            .rolling_mean(90)
            .over("store_nbr")
            .alias("store_avg_sales_90d"),
            pl.col("day_sales")
            .is_not_null()
            .cast(pl.Int32)
            .shift(1)
            .rolling_sum(90)
            .over("store_nbr")
            .alias("store_active_days_90d"),
            pl.col("day_onpromotion")
            .shift(1)
            .rolling_mean(90)
            .over("store_nbr")
            .alias("store_avg_onpromotion_90d"),
        )
        .filter((pl.col("date") >= start) & (pl.col("date") <= end))
    )

    # store dims moved to ``dim_store`` — store_profile keeps only
    # time-varying columns so strings never ride the fact grain
    return _with_event_ts(daily)


def build_dim_store(silver_root: str) -> pl.DataFrame:
    """Static store attributes — one row per store, no date grain.

    ``event_timestamp`` is pinned to the dataset start (2013-01-01): the
    dimension is timeless, and Feast's FileSource requires a timestamp
    column for registry inference/materialization. Any fixed past date
    works — online serving always wants the single latest (only) row.
    """
    stores = _scan_silver(silver_root, "stores")
    return (
        stores.select(
            "store_nbr",
            pl.col("type").alias("store_type"),
            "city",
            "state",
            pl.col("cluster").cast(pl.Int32),
        )
        .sort("store_nbr")
        .collect()
        .with_columns(
            pl.lit(datetime(2013, 1, 1)).alias("event_timestamp"),
            pl.lit(datetime.now(timezone.utc)).alias("created"),
        )
    )


BUILDERS = {
    "sales_features": build_sales_features,
    "calendar_features": build_calendar_features,
    "store_profile": build_store_profile,
}


def _add_dt(df: pl.DataFrame) -> pl.DataFrame:
    # month-level hive partition; day granularity lives in the file name
    return df.with_columns(pl.col("date").dt.strftime("%Y-%m").alias("dt"))


def _downcast(df: pl.DataFrame) -> pl.DataFrame:
    """Float64 -> Float32 for every feature column except the ``sales``
    label. Halves parquet size and removes downstream casts; float32 is
    lossless enough for lag/rolling features and RMSLE."""
    cols = [
        name
        for name, dtype in df.schema.items()
        if dtype == pl.Float64 and name != "sales"
    ]
    return df.with_columns(pl.col(cols).cast(pl.Float32)) if cols else df


def run_gold(
    feature_set: str,
    window_key: str | None,
    silver_root: str = "s3://silver",
    gold_root: str = "s3://gold",
    gold_local: str | None = None,
) -> dict[str, Any]:
    if feature_set == "dim_store":
        # static dimension — window-independent, written once per run
        df = _downcast(build_dim_store(silver_root))
        paths = _write_dim_store(df, gold_root, gold_local or _default_gold_local())
        return {
            "feature_set": feature_set,
            "window_key": window_key,
            "rows_out": df.height,
            "paths": paths,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        }

    bounds = parse_window(window_key)
    if bounds is None:
        return {
            "feature_set": feature_set,
            "window_key": window_key,
            "skipped": True,
            "reason": "window key is not a date range (e.g. 'reference')",
        }
    start, end = bounds

    if feature_set == "calendar_features":
        df = build_calendar_features(silver_root, start, end)
    elif feature_set == "store_profile":
        df = build_store_profile(silver_root, start, end)
    else:
        df = build_sales_features(silver_root)
        df = df.filter(
            (pl.col("date") >= start) & (pl.col("date") <= end)
        )

    df = _downcast(_add_dt(df))
    rows = df.height
    paths = _write_gold_partitioned(
        df, feature_set, gold_root, gold_local or _default_gold_local()
    )
    return {
        "feature_set": feature_set,
        "window_key": window_key,
        "window_start": str(start),
        "window_end": str(end),
        "rows_out": rows,
        "paths": paths,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
