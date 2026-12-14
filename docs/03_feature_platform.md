# 3. Feature Platform

## Gold Feature Sets

`orchestrator/src/orchestrator/compute/gold_features.py` produces three
partitioned feature sets plus a static dimension table. All are written
twice: `s3://gold/<set>/dt=<month>/part-<day>.parquet` (lake) and
`data/gold/<set>/dt=<month>/part-<day>.parquet` (local mirror consumed by
Feast). `dim_store` is written flat as `dim_store/part-0.parquet`.

### `sales_features` — grain `(store_nbr, family, date)`

Per-series lag/rolling features. All computed with Polars window
functions over groups `("store_nbr", "family")`:

| Feature | Definition | Leakage safety |
|---------|-----------|----------------|
| `sales_lag_1d/7d/14d/28d` | `sales.shift(k).over(keys)` | shift is inherently past-only |
| `sales_roll_mean_7d/28d`, `sales_roll_std_28d` | `sales.shift(1).rolling_*(N).over(keys)` | shift-then-roll == Spark `rowsBetween(-N,-1)` — current day excluded |
| `onpromotion`, `onpromotion_lag_1d` | raw / `shift(1)` | promotion is known in advance; lag for consistency |
| `transactions_lag_1d` | transactions of **D-1** joined to date D | transactions are not same-day available |
| `store_family_id` | `"<store_nbr>_<family>"` string concat | composite entity key for Feast/training |

### `calendar_features` — grain `(date)`

Known-in-advance features: `weekday` (ISO Mon=1..Sun=7), `day_of_month`,
`is_weekend`, `is_month_start/end`, `is_payday` (15th or month-end),
`holiday_count`, `is_holiday`, `is_transfer_day`, `holiday_type`, and
oil features `dcoilwtico_lag_1d` + `oil_roll_mean_7d` (oil of D-1 or
earlier — oil quotes publish with a lag).

### `store_profile` — grain `(store_nbr, date)`

Trailing-90-day baselines only: `store_avg_sales_90d`,
`store_active_days_90d`, `store_avg_onpromotion_90d`.

I changed this from a single row per store to **daily grain** during
Phase 5 — a static per-store baseline computed over the whole window
would leak future information into early dates of that window. The
daily grain lets each date carry baselines ending at D-1.

### `dim_store` — grain `(store_nbr)`, static

Store dimensions (`store_type`, `city`, `state`, `cluster`) — one row
per store, no date grain. I moved these out of `store_profile` in the
Gold v2 redesign: they are store-static, so broadcasting them as strings
onto 2.7M fact rows cost ~1GB of pandas objects at train time. Downstream
consumers join `dim_store` by `store_nbr` and encode the strings to
small-int codes themselves.

## Feast Feature Store

`feature_repo/` — applied with `feast apply`, materialized to Redis.

### Entities (`feature_repo/entities.py`)

| Entity | Join key | Type | Used by |
|--------|----------|------|---------|
| `store_family` | `store_family_id` (`"<store>_<family>"`) | STRING | `sales_features` |
| `store` | `store_nbr` | INT64 | `store_profile`, `store_dim` |
| `forecast_date` | `date` | UNIX_TIMESTAMP | `calendar_features` |

### Feature Views (`feature_repo/feature_views.py`)

Four `FileSource`s point at `data/gold/*/dt=*/` parquet (hive-partitioned
by month, `event_timestamp` = target date, `created` = write timestamp);
`dim_store` is a flat unpartitioned source. Four FeatureViews expose the
schemas above — `store_profile` (baselines), `store_dim` (static attrs) —
and a single `forecast_features` FeatureService bundles them.

The **target `sales` is deliberately absent from every schema** — it is
the label, and including it as a feature would be the most direct form of
leakage possible.

### Online/Offline stores (`feature_repo/feature_store.yaml`)

- **Offline**: `file` — Feast reads the parquet mirror directly for
  `get_historical_features` (training).
- **Online**: `redis` — `feast materialize` pushes latest values for
  low-latency `get_online_features` at inference time.

`feast_materialize` (`defs/features/feast_materialize.py`) is currently a
stub — the materialization step is planned as a scheduled asset.

## Leakage Guardrails — the Contract

`mi_doc/notes/05_leakage_guardrails.md` is the normative document; the
enforcement points are:

1. **Compute layer** (`gold_features.py`): every sales-derived feature
   uses `shift(k)` or `shift(1).rolling_*` — data ≤ D-1 only. Cross-row
   aggregates never happen in Silver.
2. **Schema layer** (`feature_views.py`): `sales`/`id`/`created`/entity
   keys are not feature fields.
3. **Dataset layer** (`training_lib/dataset.py`): `NON_FEATURE_COLS`
   exclusion list is the single contract enforced in `split_xy` —
   `sales` survives only as `y`.

I verified the guardrail empirically: `sales_lag_1d` for date D equals
`sales` of D-1 exactly, and `store_profile` baselines for dates inside a
window are identical whether computed before or after later batches
arrive.
