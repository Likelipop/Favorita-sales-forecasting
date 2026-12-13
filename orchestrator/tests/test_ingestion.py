import csv
import io

import dagster as dg

from orchestrator.defs.ingestion.checks import (
    REQUIRED_SALES_COLUMNS,
    raw_favorita_contract,
    validate_sales_csv,
)
from orchestrator.defs.resources import MinIOResource, SparkPipesResource
from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY


def _csv_text(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=sorted(REQUIRED_SALES_COLUMNS))
    writer.writeheader()
    writer.writerows(rows)
    stream.seek(0)
    return stream


def test_sales_contract_accepts_valid_rows_and_rejects_bad_contract_values():
    valid_row = {
        "id": "1",
        "date": "2017-01-01",
        "store_nbr": "1",
        "family": "BEVERAGES",
        "sales": "12.5",
        "onpromotion": "0",
    }
    valid = validate_sales_csv(_csv_text([valid_row]), "valid.csv")
    assert valid["rows"] == 1
    assert valid["issues"] == {}

    invalid_row = {
        **valid_row,
        "date": "",
        "store_nbr": "",
        "family": "CRYPTO_SNACKS",
        "sales": "-1",
    }
    invalid = validate_sales_csv(_csv_text([invalid_row]), "bad.csv")
    assert invalid["issues"] == {
        "null_store_nbr": 1,
        "null_date": 1,
        "unknown_family": 1,
        "negative_sales": 1,
    }


def test_sales_contract_rejects_missing_columns_empty_files_and_invalid_values():
    missing_columns = validate_sales_csv(
        io.StringIO("date,store_nbr\n2017-01-01,1\n"),
        "missing-columns.csv",
    )
    assert missing_columns["issues"]["missing_columns"] == 1

    empty_file = validate_sales_csv(
        io.StringIO(",".join(sorted(REQUIRED_SALES_COLUMNS)) + "\n"),
        "empty.csv",
    )
    assert empty_file["issues"]["empty_file"] == 1

    invalid_row = {
        "id": "1",
        "date": "not-a-date",
        "store_nbr": "1",
        "family": "BEVERAGES",
        "sales": "nan",
        "onpromotion": "0",
    }
    invalid_values = validate_sales_csv(_csv_text([invalid_row]), "invalid-values.csv")
    assert invalid_values["issues"] == {
        "invalid_date": 1,
        "invalid_sales": 1,
    }


def test_blocking_contract_and_infrastructure_retry_policy():
    check_spec = next(iter(raw_favorita_contract.check_specs))
    assert check_spec.blocking is True
    assert INFRA_RETRY_POLICY.max_retries == 3
    assert INFRA_RETRY_POLICY.delay == 15
    assert INFRA_RETRY_POLICY.backoff == dg.Backoff.EXPONENTIAL
    assert INFRA_RETRY_POLICY.jitter == dg.Jitter.PLUS_MINUS


def test_rustfs_client_uses_s3_v4_and_path_style():
    resource = MinIOResource(
        endpoint_url="http://rustfs:9000",
        access_key_id="test-access-key",
        secret_access_key="test-secret-key",
        region_name="us-east-1",
    )
    client = resource.get_client()
    assert client.meta.endpoint_url == "http://rustfs:9000"
    assert client.meta.config.signature_version == "s3v4"
    assert client.meta.config.s3["addressing_style"] == "path"
    assert client.meta.config.request_checksum_calculation == "when_required"
    assert client.meta.config.response_checksum_validation == "when_required"


def test_spark_pipes_command_forwards_pipe_environment_into_rustfs_spark_container():
    resource = SparkPipesResource(
        container_name="spark-master",
        master_url="spark://spark-master:7077",
        docker_executable="docker",
    )
    command = resource.build_command(
        "/opt/spark_jobs/etl_silver_favorita.py",
        ["--input", "s3a://bronze/raw_favorita/run/sales.csv"],
    )
    assert command[:7] == [
        "docker",
        "exec",
        "--env",
        "DAGSTER_PIPES_CONTEXT",
        "--env",
        "DAGSTER_PIPES_MESSAGES",
        "spark-master",
    ]
    assert command[-3:] == [
        "/opt/spark_jobs/etl_silver_favorita.py",
        "--input",
        "s3a://bronze/raw_favorita/run/sales.csv",
    ]
