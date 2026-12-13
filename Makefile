.PHONY: help up up-obs down ps logs dagster-dev feast-apply feast-materialize split-data demo-baseline demo-drift demo-self-heal test clean

COMPOSE_FILE := docker/compose.yaml
ENV_FILE := .env
COMPOSE := docker compose --env-file $(ENV_FILE) -f $(COMPOSE_FILE)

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
	$(COMPOSE) up -d --build

up-obs:
	$(COMPOSE) --profile observability up -d --build

down:
	$(COMPOSE) --profile observability down

ps:
	$(COMPOSE) --profile observability ps

logs:
	$(COMPOSE) --profile observability logs -f --tail=100

dagster-dev:
	cd orchestrator && uv run --env-file ../.env dg dev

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
	find . -type d -name "__pycache__" -exec rm -rf {} +
