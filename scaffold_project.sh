#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Favorita Sales Forecasting MLOps — Project Scaffolding Script
# ==============================================================================
# Creates the full MLOps repository directory structure and scaffolds the
# Dagster orchestrator project using the official `create-dagster` and `dg` CLIs.
#
# Usage:
#   ./scaffold_project.sh            # Full scaffold + uv sync
#   ./scaffold_project.sh --no-sync  # Skip uv venv sync (faster dry scaffold)
# ==============================================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UV_SYNC_FLAG="--uv-sync"
SKIP_DG_COMMANDS=false

for arg in "$@"; do
  case "$arg" in
    --no-sync)
      UV_SYNC_FLAG="--no-uv-sync"
      SKIP_DG_COMMANDS=true
      ;;
    -h|--help)
      echo "Usage: $0 [--no-sync]"
      echo "  --no-sync   Pass --no-uv-sync to create-dagster and skip dg CLI runs"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "Error: '$1' is required but not installed." >&2
    exit 1
  fi
}

create_placeholder() {
  local filepath="$1"
  local content="$2"
  if [[ ! -f "$filepath" ]]; then
    mkdir -p "$(dirname "$filepath")"
    printf '%s\n' "$content" > "$filepath"
  fi
}

require_cmd uv
require_cmd python3

echo "==> Scaffolding MLOps directory tree in: ${ROOT_DIR}"
cd "$ROOT_DIR"

# ------------------------------------------------------------------------------
# 1. External Compute, Simulation, Serving, Monitoring & Infra Directories
#    (Kept outside orchestrator/src/ per Dagster's project organization guide)
# ------------------------------------------------------------------------------
mkdir -p \
  data/raw \
  data/splits/train_baseline \
  data/splits/val_holdout \
  data/splits/replay_batches \
  data/splits/synthetic_batches \
  data/reports/incidents \
  feature_repo \
  spark_jobs/common \
  simulation \
  self_healer \
  services/inference_api \
  monitoring/evidently \
  monitoring/prometheus \
  monitoring/grafana/provisioning/datasources \
  monitoring/grafana/provisioning/dashboards \
  docker \
  tests/unit \
  tests/integration \
  .github/workflows

# Data staging placeholders
touch \
  data/raw/.gitkeep \
  data/splits/.gitkeep \
  data/reports/.gitkeep

# External PySpark applications (submitted via dagster_pipes to 1 Master + 2 Workers)
create_placeholder "spark_jobs/common/__init__.py" '"""Shared PySpark helpers."""'
create_placeholder "spark_jobs/common/spark_session.py" '"""SparkSession builder targeting the 1-Master + 2-Workers Spark cluster."""'
create_placeholder "spark_jobs/etl_silver_favorita.py" '"""Spark job: Bronze -> Silver Favorita cleansing & joins with dagster_pipes."""'
create_placeholder "spark_jobs/features_gold_favorita.py" '"""Spark job: Lag, rolling, payday, and holiday feature engineering -> Gold Parquet."""'
create_placeholder "spark_jobs/batch_score_favorita.py" '"""Spark job: Distributed batch scoring using MLflow @champion."""'

# Feast Feature Store (Parquet Offline Store + Redis Online Store)
create_placeholder "feature_repo/__init__.py" '"""Feast Feature Store repository (Parquet Offline + Redis Online)."""'
create_placeholder "feature_repo/feature_store.yaml" 'project: favorita_sales_features
registry: ../data/feast_registry.db
provider: local
offline_store:
  type: file
online_store:
  type: redis
  connection_string: "localhost:6379"
entity_key_serialization_version: 3'
create_placeholder "feature_repo/entities.py" '"""Feast entities for Corporación Favorita store-family forecasting."""'
create_placeholder "feature_repo/feature_views.py" '"""Feast FileSource & FeatureViews backed by Spark Gold Parquet tables."""'

# Time-splitting & synthetic drift simulator
create_placeholder "simulation/__init__.py" '"""Chronological splitting and synthetic drift generation."""'
create_placeholder "simulation/splitter.py" '"""Split Kaggle Favorita train.csv into baseline, holdout, and replay windows."""'
create_placeholder "simulation/drift_generator.py" '"""Generate normal, covariate_shift, concept_drift, and bad_contract batches."""'

# Stateless FastAPI inference service (loads @champion pyfunc from MLflow Registry)
create_placeholder "services/inference_api/__init__.py" '"""Stateless FastAPI inference service."""'
create_placeholder "services/inference_api/schemas.py" '"""Pydantic request/response contracts for /predict and /model-info."""'
create_placeholder "services/inference_api/model_loader.py" '"""MLflow @champion model loader and hot-reload helper."""'
create_placeholder "services/inference_api/main.py" '"""FastAPI app exposing /health, /model-info, and /predict."""'

# Simple Agentic Self-Healer (Tier 3: bounded triage + deterministic playbooks)
create_placeholder "self_healer/__init__.py" '"""Bounded agentic self-healing module."""'
create_placeholder "self_healer/schemas.py" '"""Pydantic models for IncidentContext and PlaybookAction."""'
create_placeholder "self_healer/playbooks.py" '"""Safe remediation playbooks: quarantine, Spark failover, window expand/rollback."""'
create_placeholder "self_healer/triage_agent.py" '"""Triage classifier (LLM optional + deterministic offline fallback)."""'

# Monitoring & Observability (Evidently -> HTML reports + Prometheus -> Grafana)
create_placeholder "monitoring/evidently/__init__.py" '"""Evidently AI drift and performance monitoring."""'
create_placeholder "monitoring/evidently/drift_report.py" '"""Compute PSI/Wasserstein feature drift and trailing RMSLE reports."""'
create_placeholder "monitoring/evidently/prometheus_exporter.py" '"""Expose drift and RMSLE gauges for Prometheus scraping."""'
create_placeholder "monitoring/prometheus/prometheus.yml" '# Prometheus scrape config for inference_api and evidently exporter'
create_placeholder "monitoring/grafana/provisioning/datasources/datasource.yml" '# Grafana Prometheus datasource provisioning'
create_placeholder "monitoring/grafana/provisioning/dashboards/dashboard.yml" '# Grafana dashboard provider config'

# Docker multi-container stack (Dagster, MLflow, MinIO, Postgres, Redis, 1 Spark Master+2W, API; Prom/Grafana via observability profile)
create_placeholder "docker/compose.yaml" '# Docker Compose for Dagster, MLflow, MinIO, Postgres, Redis, Spark (1M+2W), FastAPI + optional observability profile'
create_placeholder "docker/dagster.Dockerfile" '# Dagster webserver & daemon image'
create_placeholder "docker/spark.Dockerfile" '# PySpark cluster image with dagster-pipes & s3a support'
create_placeholder "docker/api.Dockerfile" '# FastAPI stateless inference service image'

# Tests & CI & Top-level helpers
create_placeholder "tests/unit/__init__.py" '"""Unit tests for simulation, features, and API schemas."""'
create_placeholder "tests/integration/__init__.py" '"""End-to-end smoke tests for pipeline dry-runs."""'
create_placeholder ".github/workflows/ci.yml" '# CI: ruff, pytest, dg check defs, dg check yaml'
create_placeholder ".env.example" 'MLFLOW_TRACKING_URI=http://localhost:5000
MINIO_ENDPOINT=http://localhost:9000
MINIO_ROOT_USER=minioadmin
MINIO_ROOT_PASSWORD=minioadmin
POSTGRES_USER=mlops
POSTGRES_PASSWORD=mlops
POSTGRES_DB=mlops
SPARK_MASTER=spark://spark-master:7077
REDIS_URL=redis://localhost:6379
FEAST_REPO_PATH=feature_repo
AGENT_MODE=mock'

create_placeholder "Makefile" '.PHONY: help up up-obs down ps logs dagster-dev feast-apply feast-materialize split-data demo-baseline demo-drift demo-self-heal test clean

COMPOSE_FILE := docker/compose.yaml

help:
	@echo "Favorita MLOps Commands:"
	@echo "  make up                Start core stack (Dagster, Spark 1M+2W, MLflow, Feast/Redis, MinIO, Postgres, FastAPI)"
	@echo "  make up-obs            Start core stack + optional observability profile (Prometheus + Grafana)"
	@echo "  make down              Stop all containers (including optional profiles)"
	@echo "  make ps                Show running Docker services"
	@echo "  make logs              Tail Docker Compose logs"
	@echo "  make dagster-dev       Run local Dagster UI & daemon (dg dev)"
	@echo "  make feast-apply       Apply Feast feature definitions (feature_repo/)"
	@echo "  make feast-materialize Materialize offline Gold Parquet -> Redis online store"
	@echo "  make split-data        Generate chronological data splits"
	@echo "  make demo-baseline     Act 1: run 5-model arena + Feast materialize + baseline serving"
	@echo "  make demo-drift        Act 2 & 3: inject synthetic drift + trigger closed-loop retrain"
	@echo "  make demo-self-heal    Act 4: demonstrate Tier 1 RetryPolicy + Tier 3 agentic quarantine/postmortem"
	@echo "  make test              Validate Dagster TOML/YAML/defs and run pytest"

up:
	docker compose -f $(COMPOSE_FILE) up -d --build

up-obs:
	docker compose -f $(COMPOSE_FILE) --profile observability up -d --build

down:
	docker compose -f $(COMPOSE_FILE) --profile observability down

ps:
	docker compose -f $(COMPOSE_FILE) --profile observability ps

logs:
	docker compose -f $(COMPOSE_FILE) --profile observability logs -f --tail=100

dagster-dev:
	cd orchestrator && uv run dg dev

feast-apply:
	cd feature_repo && feast apply

feast-materialize:
	cd feature_repo && feast materialize-incremental $$(date -u +"%Y-%m-%dT%H:%M:%S")

split-data:
	python3 simulation/splitter.py

demo-baseline:
	@echo "Run Act 1: 5-model arena + Feast materialize + baseline pipeline via Dagster"

demo-drift:
	@echo "Run Act 2 & 3: inject synthetic drift + trigger closed-loop retrain"

demo-self-heal:
	@echo "Run Act 4: demonstrate Tier 1 RetryPolicy + Tier 3 agentic quarantine/postmortem"

test:
	cd orchestrator && uv run dg check toml && uv run dg check yaml && uv run dg check defs && uv run pytest

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +'

# ------------------------------------------------------------------------------
# 2. Scaffold Dagster Project using Official CLI (`create-dagster` & `dg`)
# ------------------------------------------------------------------------------
if [[ ! -f "orchestrator/pyproject.toml" ]]; then
  echo "==> Creating Dagster project at ./orchestrator via create-dagster..."
  uvx create-dagster project orchestrator "${UV_SYNC_FLAG}"
else
  echo "==> ./orchestrator/pyproject.toml already exists; skipping create-dagster."
fi

if [[ "$SKIP_DG_COMMANDS" == true ]]; then
  echo "==> --no-sync passed: skipping 'uv add' and 'dg scaffold' steps."
  echo "    To finish Dagster definition scaffolding later, run:"
  echo "      cd orchestrator && uv sync"
  echo "      uv add dagster-pipes dagster-mlflow"
  echo "      uv run dg scaffold defs ..."
  exit 0
fi

cd "${ROOT_DIR}/orchestrator"

echo "==> Installing core Dagster integration packages..."
uv add dagster-pipes dagster-mlflow

echo "==> Scaffolding Dagster definitions organized by concept (src/orchestrator/defs/)..."
# Resources
if [[ ! -f "src/orchestrator/defs/resources.py" ]]; then
  uv run dg scaffold defs dagster.resources resources.py
fi

# Concept folders + assets / checks / jobs / schedules / sensors
declare -a ASSET_FILES=(
  "ingestion/raw_favorita.py"
  "spark_etl/silver_favorita.py"
  "features/gold_features.py"
  "features/feast_materialize.py"
  "training/baseline_models.py"
  "training/tree_models.py"
  "training/model_selection.py"
  "simulation/drift_batches.py"
  "monitoring/drift_evaluation.py"
  "self_healing/agentic_triage.py"
)

for asset_file in "${ASSET_FILES[@]}"; do
  if [[ ! -f "src/orchestrator/defs/${asset_file}" ]]; then
    uv run dg scaffold defs dagster.asset "${asset_file}"
  fi
done

if [[ ! -f "src/orchestrator/defs/ingestion/checks.py" ]]; then
  uv run dg scaffold defs dagster.asset_check ingestion/checks.py --asset-key raw_favorita
fi

if [[ ! -f "src/orchestrator/defs/monitoring/checks.py" ]]; then
  uv run dg scaffold defs dagster.asset_check monitoring/checks.py --asset-key drift_evaluation
fi

create_placeholder "src/orchestrator/defs/self_healing/retry_policies.py" '"""Tier 1 Dagster RetryPolicy presets for Spark Pipes, MinIO, and MLflow steps."""'

if [[ ! -f "src/orchestrator/defs/jobs.py" ]]; then
  uv run dg scaffold defs dagster.job jobs.py
fi

if [[ ! -f "src/orchestrator/defs/schedules/daily_simulation.py" ]]; then
  uv run dg scaffold defs dagster.schedule schedules/daily_simulation.py
fi

if [[ ! -f "src/orchestrator/defs/sensors/drift_retrain_sensor.py" ]]; then
  uv run dg scaffold defs dagster.sensor sensors/drift_retrain_sensor.py
fi

if [[ ! -f "src/orchestrator/defs/sensors/failure_healing_sensor.py" ]]; then
  uv run dg scaffold defs dagster.sensor sensors/failure_healing_sensor.py
fi

if [[ ! -f "src/orchestrator/components/spark_pipes_job_component.py" ]]; then
  uv run dg scaffold component SparkPipesJobComponent
fi

echo "==> Validating Dagster configuration and definitions..."
uv run dg check toml
uv run dg check yaml
uv run dg check defs
uv run dg list defs

echo "==> Scaffolding complete!"
