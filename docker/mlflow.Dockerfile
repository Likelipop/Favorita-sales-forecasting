FROM ghcr.io/mlflow/mlflow:v3.6.0

# psycopg2, not psycopg3: mlflow binds model_versions.version as a Python str,
# and psycopg3 sends it typed VARCHAR which Postgres rejects against the
# INTEGER column (operator does not exist: integer = character varying).
# psycopg2 sends str params as "unknown", which Postgres coerces correctly.
RUN pip install --no-cache-dir "psycopg2-binary>=2.9" "boto3>=1.36"
