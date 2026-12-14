# Favorita Sales Forecasting — Closed-Loop MLOps

End-to-end MLOps portfolio project: a Dagster-orchestrated medallion data
pipeline, Feast feature platform, MLflow model registry with a champion
alias, a FastAPI inference service, and a simulation-driven
drift-monitoring + alerting loop — all runnable via Docker Compose on a
single host.

## Architecture at a glance

```
CSV drops ──▶ Bronze (contract-checked, quarantined on violation)
        ──▶ Silver (cleaned, Polars)
        ──▶ Gold v2 (store×family×date features; codes not strings;
                   month partitions with per-day files; dim_store table)
        ──▶ Feast FeatureViews ──▶ Redis online store (materialized)
        ──▶ Training arena (5 families, numpy path, ~1.3 GB peak)
        ──▶ MLflow registry ──▶ @champion alias (xgboost, val RMSLE 0.7725)
        ──▶ FastAPI /predict + /model-info (gold & live feature paths)
        ──▶ Drift evaluation (PSI/KS + trailing RMSLE per fed window)
        ──▶ Prometheus → Grafana dashboard; incidents.jsonl audit log
```

## Quickstart

```bash
cd docker
cp ../.env.example ../.env   # fill in required vars (see docs)
docker compose up -d         # core stack: postgres, rustfs, redis,
                             # mlflow, dagster webserver+daemon, api
docker compose --profile observability up -d   # + prometheus, grafana,
                                             # evidently-exporter
```

| Service | URL |
|---|---|
| Dagster UI | http://localhost:3000 |
| MLflow UI | http://localhost:5000 |
| Inference API | http://localhost:8000 (`/predict`, `/model-info`, `/health`, `/metrics`) |
| Grafana | http://localhost:3001 (admin/admin) |
| Prometheus | http://localhost:9090 |

Smoke test the API:

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
  -d '{"predictions":[{"store_nbr":2,"family":"BEAUTY","forecast_date":"2017-04-10"}]}'
```

## The demo story (5 minutes)

1. **Data in**: Dagster UI → Assets → `simulation_feed` → materialize
   (scenario `act3_concept_drift`). Repeat a few times — each run drops the
   next weekly batch into the landing zone.
2. **Pipeline**: materialize `bronze_*` → `silver_*` → `gold_*` for the
   new window partition (gold assets one at a time — see Known limits).
3. **Drift signal**: `drift_evaluation` writes a report; the
   `drift_thresholds` asset check and `drift_retrain_sensor` fire;
   `drift_alert` records an incident to `data/monitoring/incidents.jsonl`.
4. **Look at it**: Grafana → "Favorita MLOps Overview" — drift score,
   drifted feature count, trailing RMSLE, report freshness.
5. **Decision stays human**: review `incidents.jsonl` +
   `actions.jsonl`, then launch `initial_benchmark_job` manually if a
   retrain is warranted.

## Documentation

See [`docs/README.md`](docs/README.md) for the full document map —
architecture, data pipeline, feature platform, training & champion
promotion, simulation/drift/self-healing, and the inference API.

## Testing

```bash
cd orchestrator && .venv/bin/python -m pytest tests/ -q   # 30 tests
python -m pytest tests/unit -q                            # repo-level tests
cd orchestrator && .venv/bin/dg check defs                # Dagster defs valid
```

## Known limitations (honest list)

- **Feast online store is not on the `/predict` path.** Feast serves the
  *training* path correctly (point-in-time joins); online retrieval
  returns latest-per-entity which cannot answer arbitrary
  `forecast_date`s. Documented in `docs/06_inference_api.md`.
- **Live-path features are heuristics** for future dates (e.g.
  `onpromotion` falls back to lag-1). Acceptable for demo; a production
  system would get promotion calendars upstream.
- **`seasonal_naive` cannot be champion** — it logs metrics but no model
  artifact, so the gate correctly skips it.
- **Gold assets must materialize sequentially** on this VM — parallel
  steps each scan all of silver on S3 and stall RustFS.
- **Drift thresholds are provisional** — tuned on synthetic regimes;
  `MIN_SUPPORT`/`PSI_THRESHOLD`/alarm constants live in
  `monitoring/evidently/drift_report.py` and
  `defs/monitoring/checks.py`.
- **Auto-retrain is deliberately absent** — the sensor alerts; a human
  launches retraining (VM memory + promotion governance).
