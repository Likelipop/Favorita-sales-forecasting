# 4. Model Training & Champion Promotion

## Design

I structured training as a **model arena**: every retrain fits all five
model families on the same data, scores them on the same holdout, and
logs everything to MLflow. Promotion to production is a separate,
explicit gate — never automatic per-run.

```
train_model_arena                champion_gate
  │ 5 MLflow runs                   │ reads latest arena runs
  │ (one per family)                │ from MLflow
  ▼                                 ▼
mlflow experiment            registered model "favorita-forecaster"
"favorita-forecaster"        alias @champion (only if val RMSLE improves)
```

## The Five Families

`orchestrator/src/orchestrator/training_lib/models.py` — each fitter has
the signature `(train_df, val_df) -> (val_predictions, artifact)`:

| Family | Implementation | Role |
|--------|---------------|------|
| `seasonal_naive` | mean of `sales_lag_7d`/`sales_lag_28d` | heuristic baseline — metrics-only run, **no model artifact** (cannot be promoted) |
| `ridge` | sklearn `Ridge` on dense float32, ordinal cat codes | linear baseline |
| `lightgbm` | `LGBMRegressor`, 300 trees, `categorical_feature` indices | GBDT candidate — the only true-categorical model |
| `xgboost` | `XGBRegressor`, `tree_method="hist"` | GBDT candidate — cat codes as numeric (no pandas categorical on numpy input) |
| `catboost` | `CatBoostRegressor` | GBDT candidate — cat codes as numeric (CatBoost rejects float cat cols on numpy) |

All fitters consume `TrainingData` — numpy float32 features + int16
ordinal cat codes — never pandas. Single-threaded
(`MODEL_THREADS=1`) to stay inside the constrained Docker VM.

Predictions are clipped at 0 (sales can't be negative) and evaluated with
**RMSLE** — the Kaggle Favorita metric — plus MAE and MAPE
(`training_lib/metrics.py`).

## Training Data

`orchestrator/src/orchestrator/training_lib/dataset.py` assembles the
frame by scanning the gold parquet mirror (`data/gold/`), joining
`sales_features ⋈ calendar_features ⋈ store_profile` plus the static
`dim_store` on `store_nbr`, and returning a `TrainingData` — numpy
float32 matrix + int16 cat codes + sorted dates, **no pandas**. Month
partitions (`dt=YYYY-MM`) are pruned before `collect()`, and
`TrainingData.window()` returns zero-copy slices for train/val.
`NON_FEATURE_COLS` remains the leakage contract.

Default train window is the **last 730 days** before `as_of_date`
(`DEFAULT_TRAIN_DAYS`) — the full-baseline 2013→2016 run is opt-in via
`train_days=0`. The `families` op_config restricts which families run
(one MLflow run each) for memory-constrained hosts.

Splits (defined in `defs/training/arena.py`, mirroring
`simulation/splitter.py`):

| Split | Range | Use |
|-------|-------|-----|
| train | last `train_days` (default 730) before `as_of_date` (default 2016-12-31) | fit |
| val | 2017-01-01 → 2017-03-31 | model selection + gate metric |
| replay | 2017-04-01 → 2017-08-15 | streaming evaluation (later phases) |

`run_arena(as_of_date=...)` implements **walk-forward**: passing a later
`as_of_date` bounds training data to `date <= as_of`, which is the hook
the retrain sensor (Phase 8) will use.

## MLflow Logging

Each family gets one run under experiment `favorita-forecaster`
(`defs/training/arena.py`):

- **params**: `model_family`, `as_of_date`, `train_rows`, `val_rows`
- **metrics**: `val_rmsle`, `val_mae`, `val_mape`
- **tags**: `as_of_date` (used by `champion_gate` to group runs)
- **artifacts**: fitted model via `mlflow.sklearn/lightgbm/xgboost/
  catboost.log_model` → `models:/favorita-forecaster` registry

`seasonal_naive` logs metrics + a `model_spec.json` dict only — I made it
un-promotable on purpose so the gate can never select a heuristic as the
production model.

## Champion Gate

`orchestrator/src/orchestrator/defs/training/champion.py`

`champion_gate` is a separate asset (deps on `train_model_arena`,
scheduled together in `initial_benchmark_job` in `defs/jobs.py`). It:

1. Queries MLflow for the newest `as_of_date` group of arena runs,
2. Picks the run with minimum `val_rmsle`,
3. Compares against the incumbent `@champion` alias's recorded
   `val_rmsle` tag,
4. Promotes (register model version + set alias) **only if strictly
   better** — otherwise returns `promoted=False` with the reason.

Two deliberate choices:

- **Idempotent**: re-running with the same arena result is a no-op.
- **MLflow as the hand-off**: assets don't pass Python objects through
  the IO manager, so the gate reads run results back from MLflow rather
  than consuming the arena's return value. Slightly indirect, but it
  keeps the "assets return metadata only" contract consistent.

## Current State

- `initial_benchmark_job` = `train_model_arena` → `champion_gate`.
- Gold v2 materialized for act1 windows (baseline + val) including
  `dim_store`; see `mi_doc/notes/09_gold_redesign_and_training_pipeline.md`.
- First arena run completed on the 730-day window: all five families
  logged MLflow runs; peak RSS ~1.3GB (was ~3.9GB on the pandas path).
  All-families-in-one-process can still exceed the ~1.5GB the Dagster
  step worker effectively gets on the 2.6GB Docker VM — use the
  `families` op_config to run subsets when needed.
