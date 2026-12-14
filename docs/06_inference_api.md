# 06 — Inference API & Online Serving

The `inference-api` container (`services/inference_api/`) exposes a
FastAPI service for on-demand sales forecasts. It loads the MLflow
`@champion` model and rebuilds the exact training feature row for each
requested `(store_nbr, family, forecast_date)`.

## Endpoints

| Endpoint | Purpose |
|---|---|
| `GET /health` | liveness/readiness |
| `GET /metrics` | Prometheus (`predictions_total`, `predict_latency_seconds`) |
| `GET /model-info` | champion version, model family, val RMSLE, source run |
| `POST /predict` | batch forecast, max 500 entities per request |

### POST /predict

```json
{
  "predictions": [
    {"store_nbr": 1, "family": "AUTOMOTIVE", "forecast_date": "2017-04-01"}
  ]
}
```

Each result carries `features_source`: `"gold"` (the exact materialized
training row was read) or `"live"` (features recomputed from silver).
Rows whose features cannot be assembled return `sales_predicted: null`
with an `error` note instead of failing the batch.

## Feature assembly — two paths

`feature_builder.build_features()` merges both into one frame:

1. **Gold path** — `forecast_date` falls inside a materialized
   `dt=YYYY-MM` partition: scan `sales_features ⋈ calendar_features ⋈
   store_profile ⋈ dim_store` (local `data/gold` mirror) filtered to the
   request keys. Produces the exact training row.
2. **Live path** — date beyond gold: recompute from `s3://silver` —
   - sales lag/rolling features use the *same* `shift(k)` /
     `shift(1).rolling_*(N)` semantics as `compute/gold_features.py`
     (row-based shifts over the daily series, full-window requirement);
   - `store_profile` 90d baselines are recomputed from daily store sales;
   - `transactions_lag_1d` uses silver transactions of D-1;
   - deterministic calendar fields (weekday, payday, month edges) are
     exact; holiday/oil fields reuse the latest gold calendar row `<= D`.

### Documented approximations (live path)

- `onpromotion` for a future date is unknowable → the previous day's flag
  (`onpromotion_lag_1d`) is reused.
- Holiday/oil features for future dates come from the most recent gold
  calendar row — future holidays cannot be known; proper fix is gold
  emitting forecast-horizon rows (future phase).

## Model loading & hot reload

`model_loader.ChampionModel` resolves `models:/favorita-forecaster@champion`
with fallbacks (latest registered version → latest READY logged model).
The pyfunc artifact is a `ForecastPyfunc` wrapper
(`orchestrator/training_lib/serving.py`) that carries the feature contract
(`num_cols`, `cat_cols`, `cat_levels`) — `predict(df)` accepts a plain
DataFrame with named columns and rebuilds the exact training matrix
(float32 nums + ordinal cat codes).

Every `/predict` re-checks the alias version (one REST call) and reloads
only on change — `champion_gate` promotions propagate without restart.

## Why not Feast online store?

Feast online retrieval returns the *latest* row per entity — our features
are date-indexed (lags relative to the target date), so it cannot serve
arbitrary `forecast_date` correctly (see
`mi_doc/notes/08_phase6_inference_plan.md` §A2). Feast still serves the
*training* path via `get_historical_features`; `feast_materialize` runs
for completeness.

## Configuration (env)

| Var | Default | Purpose |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `http://mlflow:5000` | tracking/registry server |
| `GOLD_ROOT` | `/app/data/gold` | local gold parquet mirror |
| `SILVER_ROOT` | `s3://silver` | silver lake for live features |
| `AWS_ENDPOINT_URL` / `AWS_ALLOW_HTTP` | compose-set | polars S3 access to RustFS |
| `MODEL_NAME` / `CHAMPION_ALIAS` | `favorita-forecaster` / `champion` | registry lookup |
