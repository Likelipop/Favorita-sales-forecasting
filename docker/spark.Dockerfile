FROM apache/spark:3.5.8-python3

USER root

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

RUN apt-get update && \
    apt-get install -y --no-install-recommends curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# Create unified Python 3.11 environment readable by the non-root spark user
RUN UV_PYTHON_INSTALL_DIR=/opt/uv-python uv venv --python 3.11 /opt/spark-venv && \
    uv pip install --python /opt/spark-venv/bin/python --no-cache \
      "dagster-pipes==1.13.33" \
      "boto3>=1.36" \
      "pyarrow>=16.0" \
      "pandas>=2.2" \
      "numpy>=1.26" \
      "scikit-learn>=1.5" \
      "mlflow==3.6.0" && \
    chmod -R a+rX /opt/uv-python /opt/spark-venv

# Hadoop 3.3.4 S3A + AWS SDK bundle matching Spark 3.5.8
RUN curl -fsSL -o /opt/spark/jars/hadoop-aws-3.3.4.jar \
      https://repo1.maven.org/maven2/org/apache/hadoop/hadoop-aws/3.3.4/hadoop-aws-3.3.4.jar && \
    curl -fsSL -o /opt/spark/jars/aws-java-sdk-bundle-1.12.262.jar \
      https://repo1.maven.org/maven2/com/amazonaws/aws-java-sdk-bundle/1.12.262/aws-java-sdk-bundle-1.12.262.jar && \
    chmod 644 /opt/spark/jars/hadoop-aws-3.3.4.jar /opt/spark/jars/aws-java-sdk-bundle-1.12.262.jar

USER spark
