# 1. MLOps Architecture

## Design Goals

I designed this system around one constraint: **everything must run on a
single machine**. `docker compose up` should bring up a working
orchestration → features → training → serving loop with no external
accounts. That constraint drove every component choice.

## Component Map

| Layer | Component | Role |
|-------|-----------|------|
| Orchestration | **Dagster** (`dagster-webserver` + `dagster-daemon`) | Asset graph, partitions, checks, runs, event log |
| Compute | **Polars** (in-process) | Bronze→Silver→Gold ETL, feature engineering |
| Data lake | **RustFS** (S3-compatible) | `s3://bronze`, `s3://silver`, `s3://gold`, `s3://mlflow` |
| Feature store | **Feast** | Offline (file) + online (Redis) feature serving |
| Experiment tracking | **MLflow** | Runs, metrics, model registry (`@champion` alias) |
| Metadata DB | **PostgreSQL** | Dagster run storage + MLflow backend store |
| Serving | **FastAPI** (`services/inference_api`) | `/predict`, `/model-info`, `/metrics` |
| Observability | **Prometheus + Grafana + Evidently** (profile `observability`) | Metrics, drift dashboards |

All services are defined in `docker/compose.yaml`.

## The Control Plane / Data Plane Split

The most important architectural decision I made: **separating "what
arrived" from "what it means."**

- **Control plane** — Dagster defs, scenario YAMLs
  (`simulation/scenarios/*.yaml`), partition keys, run metadata. This
  answers *when* and *why* something runs.
- **Data plane** — CSVs in `data/incoming/`, parquet in RustFS, Feast
  tables, MLflow artifacts. This answers *what* the data is.

Concretely: the manifest (`data/incoming/_manifest.jsonl`, see
`orchestrator/src/orchestrator/landing_zone.py`) records only file
provenance — never simulation regime labels. Regime labels
(`normal`, `concept_drift`, …) live exclusively in scenario YAMLs as
metadata for evaluation. This keeps the data path honest: downstream
assets cannot accidentally "see" that a batch was generated under drift.

## Why Polars Instead of Spark

I originally scaffolded a Spark cluster (master + 2 workers) for the ETL
layer. On this dataset (~2.6M rows) it was pure overhead: the
`spark-submit` client-mode driver shared RAM with the master daemon and
was OOM-killed on every parquet write. I replaced it with **in-process
Polars** — see `orchestrator/src/orchestrator/compute/`.

What I kept from the Spark design:

- The same medallion layout (`bronze/` → `silver/` → `gold/` on S3)
- The same `dagster_pipes`-style metadata reporting pattern, simplified:
  compute functions return plain dicts that assets turn into
  `MaterializeResult` metadata — no subprocess, no pipes protocol
- Window-function semantics were ported 1:1
  (`shift(1).rolling_mean(N).over(keys)` ≡ Spark `rowsBetween(-N,-1)`)

What I gave up: horizontal scalability for its own sake. I judged that
an honest, working single-node pipeline is the better engineering choice
here — the dataset is ~2.6M rows, and the Spark cluster's fixed overhead
(OOM-killed drivers on a constrained host) cost more than it bought. The
migration is documented in `mi_doc/notes/06_polars_migration_plan.md`.

## Asset Graph (current state)

```
simulation_feed                      (control plane: drops next batch)
  └─ bronze_sales / bronze_oil      (partitioned by window)
  └─ bronze_stores / bronze_transactions / bronze_holidays_events
       └─ silver_*                  (1:1 grain, cleaning only)
            └─ gold_sales_features / gold_calendar_features / gold_store_profile
                 (partitioned by window, dual-write s3://gold + data/gold/)
                      └─ train_model_arena → champion_gate → MLflow @champion
```

Stubs scheduled for later phases: `feast_materialize`, `drift_evaluation`,
`sensors`, `self_healer` playbooks, FastAPI `/predict` wiring.

## Key Files

- `orchestrator/src/orchestrator/defs/` — all Dagster defs (auto-discovered via `load_from_defs_folder` in `definitions.py`)
- `orchestrator/src/orchestrator/defs/resources.py` — `RustFSResource`, `MLflowResource`, `FeastResource`, `SelfHealerResource`
- `docker/compose.yaml` — service topology
- `docker/dagster/dagster.yaml`, `workspace.yaml` — Dagster instance config
