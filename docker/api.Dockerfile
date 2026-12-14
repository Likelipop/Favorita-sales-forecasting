FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates libgomp1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN uv venv --python 3.11 /opt/api-venv && \
    uv pip install --python /opt/api-venv/bin/python --no-cache \
      "fastapi>=0.115" \
      "uvicorn[standard]>=0.32" \
      "mlflow==3.6.0" \
      "feast[redis]" \
      "redis>=5.0" \
      "boto3>=1.36" \
      "psycopg[binary]>=3.1" \
      "prometheus-client>=0.21" \
      "polars>=1.20" \
      "pandas>=2.2" \
      "pyarrow>=15" \
      "numpy>=1.26" \
      "scikit-learn>=1.5" \
      "xgboost>=2.1" \
      "lightgbm>=4.5" \
      "catboost>=1.2"

COPY services ./services
# ForecastPyfunc (the logged champion artifact) lives in the orchestrator
# package — cloudpickle resolves it by reference, so the module must be
# importable here. Only __init__ + training_lib are needed; defs/ pulls in
# dagster and is intentionally not copied.
COPY orchestrator/src/orchestrator/__init__.py ./orchestrator/__init__.py
COPY orchestrator/src/orchestrator/training_lib ./orchestrator/training_lib

EXPOSE 8000

CMD ["/opt/api-venv/bin/uvicorn", "services.inference_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
