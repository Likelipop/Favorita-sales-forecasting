# Favorita Sales Forecasting — MLOps System

An end-to-end MLOps system for retail sales forecasting on the Kaggle
Corporación Favorita dataset: Dagster-orchestrated medallion data pipeline,
Feast feature store, MLflow experiment tracking, and a self-healing loop —
all runnable via Docker Compose on a single host.

## Table of Contents

| # | Document | Covers |
|---|----------|--------|
| 1 | [MLOps Architecture](01_mlops_architecture.md) | System design, component choices, control plane vs data plane |
| 2 | [Data Pipeline](02_data_pipeline.md) | Landing zone → Bronze → Silver → Gold, partitions, contract checks |
| 3 | [Feature Platform](03_feature_platform.md) | Gold feature sets, Feast entities/views, leakage guardrails |
| 4 | [Model Training & Champion Promotion](04_model_training_and_champion.md) | 5-model arena, MLflow runs, walk-forward, @champion gate |
| 5 | [Simulation, Drift & Self-Healing](05_simulation_drift_self_healing.md) | Scenario engine, synthetic drift regimes, monitoring, healing tiers |
| 6 | [Inference API](06_inference_api.md) | /predict + /model-info, gold/live feature paths, hot-reload champion |

## Repository Layout

```
orchestrator/          Dagster project (defs/, compute/, training_lib/)
feature_repo/          Feast feature definitions
services/inference_api/ FastAPI serving layer
simulation/            Data splitter + synthetic drift generator + scenarios
monitoring/            Evidently drift reports, Prometheus exporter, Grafana
docker/                compose.yaml + Dockerfiles
data/                  raw/, splits/, incoming/, gold/ (local mirror)
self_healer/           Triage agent + remediation playbooks (planned)
mi_doc/notes/          Internal design notes and phase plans
```
