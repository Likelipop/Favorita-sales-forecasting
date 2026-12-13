import csv
import io

import dagster as dg

from orchestrator.defs.ingestion.bronze import ingest_pending_entries
from orchestrator.defs.ingestion.checks import (
    REQUIRED_SALES_COLUMNS,
    bronze_sales_contract,
    validate_oil_csv,
    validate_sales_csv,
    validate_stores_csv,
)
from orchestrator.defs.resources import RustFSResource, SparkPipesResource
from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY
from orchestrator.landing_zone import append_manifest, mark_uploaded, pending_entries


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
    check_spec = next(iter(bronze_sales_contract.check_specs))
    assert check_spec.blocking is True
    assert INFRA_RETRY_POLICY.max_retries == 3
    assert INFRA_RETRY_POLICY.delay == 15
    assert INFRA_RETRY_POLICY.backoff == dg.Backoff.EXPONENTIAL
    assert INFRA_RETRY_POLICY.jitter == dg.Jitter.PLUS_MINUS


def test_rustfs_client_uses_s3_v4_and_path_style():
    resource = RustFSResource(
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


class _FakeS3Client:
    def __init__(self):
        self.uploads = []

    def upload_file(self, filename, bucket, key):
        self.uploads.append((filename, bucket, key))


def test_manifest_pending_and_mark_uploaded(tmp_path):
    incoming = tmp_path / "incoming"
    incoming.mkdir()
    append_manifest(
        [
            {
                "scenario": "act2_replay",
                "step": 0,
                "window_key": "2017-04-01_2017-04-07",
                "table": "sales",
                "source": "data/splits/replay_batches/batch_x.csv",
                "dest": "sales/replay_batches__batch_x.csv",
            }
        ],
        incoming_dir=incoming,
    )
    pending = pending_entries("sales", incoming_dir=incoming)
    assert len(pending) == 1
    assert pending[0]["status"] == "pending"

    mark_uploaded(
        [{"id": pending[0]["id"], "s3_key": "sales/window=w/f.csv"}],
        incoming_dir=incoming,
    )
    assert pending_entries("sales", incoming_dir=incoming) == []


def test_ingest_pending_entries_uploads_and_marks(tmp_path):
    incoming = tmp_path / "incoming"
    (incoming / "sales").mkdir(parents=True)
    local = incoming / "sales" / "batch__x.csv"
    local.write_text("id,date\n1,2017-01-01\n")
    append_manifest(
        [
            {
                "scenario": "s",
                "step": 0,
                "window_key": "2017-01-01_2017-01-07",
                "table": "sales",
                "source": "src.csv",
                "dest": "sales/batch__x.csv",
            }
        ],
        incoming_dir=incoming,
    )
    client = _FakeS3Client()
    uploaded = ingest_pending_entries(
        table="sales",
        prefix="sales",
        partitioned=True,
        client=client,
        incoming_dir=incoming,
    )
    assert len(uploaded) == 1
    assert uploaded[0]["s3_key"] == (
        "sales/window=2017-01-01_2017-01-07/batch__x.csv"
    )
    assert client.uploads[0][2] == uploaded[0]["s3_key"]
    # second run is a no-op (manifest already marked uploaded)
    again = ingest_pending_entries(
        table="sales",
        prefix="sales",
        partitioned=True,
        client=client,
        incoming_dir=incoming,
    )
    assert again == []
    assert len(client.uploads) == 1


def test_ingest_pending_entries_window_filter(tmp_path):
    incoming = tmp_path / "incoming"
    (incoming / "sales").mkdir(parents=True)
    for name in ("a.csv", "b.csv"):
        (incoming / "sales" / name).write_text("id,date\n1,2017-01-01\n")
    append_manifest(
        [
            {
                "scenario": "s",
                "step": i,
                "window_key": w,
                "table": "sales",
                "source": f"{name}.src",
                "dest": f"sales/{name}",
            }
            for i, (w, name) in enumerate(
                [("w1", "a.csv"), ("w2", "b.csv")]
            )
        ],
        incoming_dir=incoming,
    )
    client = _FakeS3Client()
    uploaded = ingest_pending_entries(
        table="sales",
        prefix="sales",
        partitioned=True,
        client=client,
        incoming_dir=incoming,
        window_key="w1",
    )
    assert len(uploaded) == 1
    assert "window=w1" in uploaded[0]["s3_key"]


def test_aux_validators_accept_contract_and_reject_violations():
    oil_ok = validate_oil_csv(
        io.StringIO("date,dcoilwtico\n2013-01-01,\n2013-01-02,93.14\n"), "oil.csv"
    )
    assert oil_ok["issues"] == {}
    oil_bad = validate_oil_csv(
        io.StringIO("date,dcoilwtico\nnot-a-date,abc\n"), "oil.csv"
    )
    assert oil_bad["issues"] == {"invalid_date": 1, "invalid_dcoilwtico": 1}

    stores_ok = validate_stores_csv(
        io.StringIO(
            "store_nbr,city,state,type,cluster\n1,Quito,Pichincha,D,13\n"
        ),
        "stores.csv",
    )
    assert stores_ok["issues"] == {}
    stores_bad = validate_stores_csv(
        io.StringIO(
            "store_nbr,city,state,type,cluster\n1,Quito,Pichincha,D,13\n"
            "1,Quito,Pichincha,D,13\nx,,C,A,1\n"
        ),
        "stores.csv",
    )
    assert stores_bad["issues"] == {
        "duplicate_store_nbr": 1,
        "invalid_store_nbr": 1,
        "null_city": 1,
    }
