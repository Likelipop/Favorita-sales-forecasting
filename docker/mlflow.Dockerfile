FROM ghcr.io/mlflow/mlflow:v3.6.0

RUN pip install --no-cache-dir "psycopg[binary]>=3.1" "boto3>=1.36"
