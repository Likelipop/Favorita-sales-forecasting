FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

# Install Docker CLI only so dagster-daemon can invoke spark-submit on spark-master
RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates curl gnupg && \
    install -m 0755 -d /etc/apt/keyrings && \
    curl -fsSL https://download.docker.com/linux/debian/gpg | gpg --dearmor -o /etc/apt/keyrings/docker.gpg && \
    chmod a+r /etc/apt/keyrings/docker.gpg && \
    . /etc/os-release && \
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/debian ${VERSION_CODENAME} stable" > /etc/apt/sources.list.d/docker.list && \
    apt-get update && \
    apt-get install -y --no-install-recommends docker-ce-cli && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/dagster/app

COPY orchestrator/pyproject.toml orchestrator/uv.lock orchestrator/.python-version orchestrator/README.md ./orchestrator/
COPY orchestrator/src ./orchestrator/src

RUN cd /opt/dagster/app/orchestrator && \
    uv sync --frozen && \
    uv pip install --python /opt/dagster/app/orchestrator/.venv/bin/python --no-cache \
      "dagster-postgres" \
      "psycopg[binary]>=3.1" \
      "mlflow==3.6.0" \
      "evidently" \
      "prometheus-client"

RUN mkdir -p /opt/dagster/dagster_home/storage

EXPOSE 3000
