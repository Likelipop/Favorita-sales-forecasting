FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates && \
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
      "prometheus-client>=0.21"

COPY services ./services

EXPOSE 8000

CMD ["/opt/api-venv/bin/uvicorn", "services.inference_api.main:app", "--host", "0.0.0.0", "--port", "8000"]
