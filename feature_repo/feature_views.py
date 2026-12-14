"""Feast FileSources & FeatureViews backed by Polars Gold Parquet tables.

Sources point at the local mirror ``data/gold/<feature_set>/dt=*/`` written by
``compute/gold_features.py`` (dual-written to ``s3://gold`` for the lake copy).

Leakage contract (see mi_doc/notes/05_leakage_guardrails.md): every feature in
these views is knowable at forecast time for its ``event_timestamp`` (the
target date) — sales-derived values are lagged/rolling-trailing only.
"""

from datetime import timedelta

from feast import FeatureView, Field, FileSource, FeatureService
from feast.types import Float32, Int64, String, UnixTimestamp

from entities import forecast_date, store, store_family

# ---------------------------------------------------------------------------
# Offline sources — hive-partitioned parquet under data/gold/
# ---------------------------------------------------------------------------

gold_sales_source = FileSource(
    path="../data/gold/sales_features",
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
)

gold_store_profile_source = FileSource(
    path="../data/gold/store_profile",
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
)

gold_calendar_source = FileSource(
    path="../data/gold/calendar_features",
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
)

# dim_store is a static dimension — event_timestamp is pinned to the
# dataset start (see build_dim_store); Feast still requires the fields
# for registry inference
gold_dim_store_source = FileSource(
    path="../data/gold/dim_store",
    timestamp_field="event_timestamp",
    created_timestamp_column="created",
)

# ---------------------------------------------------------------------------
# Feature views
# ---------------------------------------------------------------------------

# Target column for training is `sales` — it lives in the same parquet for
# convenience but is NOT listed as a feature field (it is the label).
sales_features_fv = FeatureView(
    name="sales_features",
    entities=[store_family],
    ttl=timedelta(days=3650),
    schema=[
        Field(name="sales_lag_1d", dtype=Float32),
        Field(name="sales_lag_7d", dtype=Float32),
        Field(name="sales_lag_14d", dtype=Float32),
        Field(name="sales_lag_28d", dtype=Float32),
        Field(name="sales_roll_mean_7d", dtype=Float32),
        Field(name="sales_roll_mean_28d", dtype=Float32),
        Field(name="sales_roll_std_28d", dtype=Float32),
        Field(name="onpromotion", dtype=Int64),
        Field(name="onpromotion_lag_1d", dtype=Int64),
        Field(name="transactions_lag_1d", dtype=Float32),
    ],
    source=gold_sales_source,
    description="Per (store_nbr, family, date) lag/rolling sales features — all trailing-only",
)

store_profile_fv = FeatureView(
    name="store_profile",
    entities=[store],
    ttl=timedelta(days=3650),
    schema=[
        Field(name="store_avg_sales_90d", dtype=Float32),
        Field(name="store_active_days_90d", dtype=Int64),
        Field(name="store_avg_onpromotion_90d", dtype=Float32),
    ],
    source=gold_store_profile_source,
    description="Per (store_nbr, date) trailing-90d baselines — static dims live in store_dim",
)

store_dim_fv = FeatureView(
    name="store_dim",
    entities=[store],
    ttl=timedelta(days=3650),
    schema=[
        Field(name="store_type", dtype=String),
        Field(name="city", dtype=String),
        Field(name="state", dtype=String),
        Field(name="cluster", dtype=Int64),
    ],
    source=gold_dim_store_source,
    description="Static store attributes — one row per store_nbr",
)

calendar_features_fv = FeatureView(
    name="calendar_features",
    entities=[forecast_date],
    ttl=timedelta(days=3650),
    schema=[
        Field(name="weekday", dtype=Int64),
        Field(name="day_of_month", dtype=Int64),
        Field(name="is_weekend", dtype=Int64),
        Field(name="is_month_start", dtype=Int64),
        Field(name="is_month_end", dtype=Int64),
        Field(name="is_payday", dtype=Int64),
        Field(name="holiday_count", dtype=Int64),
        Field(name="transfer_day_count", dtype=Int64),
        Field(name="is_holiday", dtype=Int64),
        Field(name="is_transfer_day", dtype=Int64),
        Field(name="holiday_type", dtype=String),
        Field(name="dcoilwtico_lag_1d", dtype=Float32),
        Field(name="oil_roll_mean_7d", dtype=Float32),
    ],
    source=gold_calendar_source,
    description="Per-date calendar/holiday/lagged-oil features — known in advance",
)

forecast_features = FeatureService(
    name="forecast_features",
    features=[
        sales_features_fv,
        store_profile_fv,
        store_dim_fv,
        calendar_features_fv,
    ],
)
