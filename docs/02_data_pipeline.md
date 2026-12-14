# 2. Data Pipeline

## Overview

The pipeline is a classic medallion architecture with a strict rule:
**each layer does exactly one job**. Bronze lands raw files verbatim,
Silver cleans and types them at the same grain, Gold reshapes them into
ML-ready feature tables at new grains.

```
data/incoming/  ──►  s3://bronze/  ──►  s3://silver/  ──►  s3://gold/
 (landing zone)      (raw CSVs)        (parquet, dt=)     (parquet, dt=)
      ▲                                                  │
      │ simulation_feed                                  ▼
      └── simulation/scenarios/*.yaml              data/gold/ (Feast mirror)
```

Dagster groups the assets by layer (`bronze`, `silver`, `gold`) and by
function for the supporting assets (`training`, `feature_store`, `monitoring`,
`simulation`, `self_healing`).

## Layer 1 — Landing Zone

`orchestrator/src/orchestrator/landing_zone.py`

Producers drop CSVs into `data/incoming/<table>/` and append one JSON
line per file to `data/incoming/_manifest.jsonl`. The manifest is the
single source of truth for "what has arrived and what state it's in"
(`pending` → `uploaded`).

Design choices I made:

- **Append-only JSONL manifest** instead of a database table — inspectable
  with `tail`, `jq`, or a text editor; survives crashes because each line
  is flushed independently.
- **Content-hash entry IDs** (`sha1` of scenario/step/table/source/dest)
  make `append_manifest` idempotent — re-feeding the same step cannot
  duplicate entries.
- **Manifest stores provenance only.** No regime labels, no model hints.
  See the control/data plane split in
  [01_mlops_architecture.md](01_mlops_architecture.md).

## Layer 2 — Bronze (immutable landing)

`orchestrator/src/orchestrator/defs/ingestion/bronze.py`

One Dagster asset per source table — never one asset for many files.
Bronze copies files **verbatim** to RustFS:

```
s3://bronze/sales/window=<window_key>/<file>.csv          (partitioned)
s3://bronze/exogenous/oil/window=<window_key>/<file>.csv  (partitioned)
s3://bronze/reference/<table>/<file>.csv                  (dims, unpartitioned)
```

I deliberately keep Bronze at **file grain** rather than exploding rows
into `dt=` partitions: the baseline window is ~2.6M rows / 101MB, and
per-day explode at Bronze would be slow while destroying raw fidelity.
`dt=` partitioning is a *Silver* concern.

Idempotency: bronze only consumes manifest entries with
`status == "pending"` and marks them `uploaded` after the S3 copy —
a crashed run resumes where it left off.

### Contract checks

`orchestrator/src/orchestrator/defs/ingestion/checks.py` defines **five
blocking asset checks** (one per bronze asset). They validate the local
landing CSVs against per-table contracts — required columns, ISO dates,
non-negative numerics, known `family` values, duplicate `store_nbr`, etc.
A failure **blocks** all downstream assets before bad data reaches the
lake. This is the hook the self-healing layer (doc 5) uses to quarantine
poisoned batches.

## Layer 3 — Silver (conformed, same grain)

`orchestrator/src/orchestrator/defs/compute/silver.py` +
`orchestrator/src/orchestrator/defs/resources.py` (`BronzeSilverIOManager`)

Each Silver asset contains that table's cleaning rules. Bronze remains
responsible for uploading raw CSVs; the IO manager loads those persisted files
as Polars DataFrames and writes each Silver output as Parquet. Silver applies
typing, dedup, and null handling — **no cross-row
aggregates** (that is Gold's job, and the reason Silver is leakage-safe
by construction).

| Table | Cleaning rules |
|-------|---------------|
| `sales` | cast types; dedup on `(date, store_nbr, family)` keeping max `id` |
| `oil` | parse dates; **forward-fill** `dcoilwtico` gaps (weekend/holiday pattern); dedup per date |
| `transactions` | cast types; dedup `(date, store_nbr)` keeping max `transactions` |
| `holidays_events` | normalize `transferred` → `is_holiday` / `is_transfer_day` flags |
| `stores` | dedup `store_nbr` keeping last row |

Output is hive-partitioned parquet:

```
s3://silver/<table>/dt=YYYY-MM-DD/part-0.parquet
```

**Overwrite semantics**: only the `dt=` directories present in the output
are deleted and rewritten by the IO manager. Earlier windows are never touched —
this is what makes weekly replay safe.

## Layer 4 — Gold (ML-ready features)

`orchestrator/src/orchestrator/compute/gold_features.py` +
`orchestrator/src/orchestrator/defs/features/gold.py`

Gold produces three partitioned feature sets at *new* grains plus one
static dimension table. The Dagster partition bounds only the **output**
window; compute always reads full silver history so lag/rolling windows
never see the future.

| Asset | Grain | Contents |
|-------|-------|----------|
| `gold_sales_features` | `(store_nbr, family, date)` | lag 1/7/14/28d, rolling mean/std, `onpromotion` lag, `transactions_lag_1d`, `store_family_id` |
| `gold_calendar_features` | `(date)` | weekday, payday, month boundaries, holiday flags, lagged oil |
| `gold_store_profile` | `(store_nbr, date)` | trailing-90d baselines only — static dims moved to `dim_store` |
| `gold_dim_store` | `(store_nbr)` | static store dims: `store_type`, `city`, `state`, `cluster` |

Static attributes live in `dim_store` (~54 rows) instead of being
broadcast as strings onto 2.7M fact rows — strings never reach the
training frame, which is what made the pandas path OOM. See
`mi_doc/notes/09_gold_redesign_and_training_pipeline.md`.

Output layout is **month dirs, day files**:
`s3://gold/<set>/dt=YYYY-MM/part-YYYY-MM-DD.parquet` — month-level
partition pruning with day-level overwrite safety for replays. Numeric
features are written Float32 (the `sales` label stays Float64).
`dim_store` is written flat as `dim_store/part-0.parquet` (no `dt`).

Gold **dual-writes**: `s3://gold/` is the system of record, and a local
mirror `data/gold/` feeds Feast's `FileSource` (Feast reads local parquet
more reliably than `s3://`). See [03_feature_platform.md](03_feature_platform.md).

## Partitions

`orchestrator/src/orchestrator/partitions.py` defines a single shared
`DynamicPartitionsDefinition` named `favorita_window`. All windowed
assets (bronze_sales/oil, all silver_*/gold_* for sales+oil) share it —
Dagster requires identical partition defs for assets materialized
together, and gold assets fan-in from multiple upstream tables of the
same window.

Partition keys are window labels `YYYY-MM-DD_YYYY-MM-DD`, added by
`simulation_feed` when a batch is dropped. A partition with no pending
entries for a given table materializes empty — expected, not an error.

## End-to-End Run Order (per window)

```
1. simulation_feed          → copies batch CSVs to data/incoming/, adds partition
2. bronze_sales/oil (part)  → upload CSVs, mark manifest uploaded
   bronze_*_contract checks → block on violation
3. silver_sales/oil (part)  → clean → s3://silver/*/dt=*/
   silver dims (once)       → s3://silver/<dim>/part-0.parquet
4. gold_*_features (part)   → s3://gold/ + data/gold/ mirror
5. feast_materialize        → push gold to Redis online store
6. train_model_arena        → MLflow runs (walk-forward)
7. champion_gate            → promote @champion if val RMSLE improves
```

Steps 1–4 are implemented and verified; 5 is implemented (bounded
lookback window — see `feast_materialize` asset docs); 6–7 implemented
(see docs 4, 6).
