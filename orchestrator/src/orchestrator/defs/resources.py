import os
from pathlib import Path
from typing import Any

import dagster as dg
import polars as pl

from orchestrator.compute.storage import delete_s3_prefix, s3_client

PROJECT_ROOT = Path(__file__).resolve().parents[4]

_BRONZE_SOURCE_PREFIXES = {
    "bronze_sales": "sales",
    "bronze_oil": "exogenous/oil",
    "bronze_transactions": "reference/transactions",
    "bronze_holidays_events": "reference/holidays_events",
    "bronze_stores": "reference/stores",
}

_SILVER_TABLES = {
    "silver_sales": "sales",
    "silver_oil": "oil",
    "silver_transactions": "transactions",
    "silver_holidays_events": "holidays_events",
    "silver_stores": "stores",
}


class BronzeSilverIOManager(dg.ConfigurableIOManager):
    """Load Bronze CSVs for inputs and persist Silver DataFrames as Parquet."""

    bronze_root: str = "s3://bronze"
    silver_root: str = "s3://silver"

    def handle_output(self, context: dg.OutputContext, obj: Any) -> None:
        asset_name = context.asset_key.path[-1]
        if asset_name in _BRONZE_SOURCE_PREFIXES:
            # Bronze ingestion already persisted these raw CSVs to RustFS.
            return

        table = _SILVER_TABLES.get(asset_name)
        if table is None:
            raise ValueError(f"unsupported output asset: {asset_name}")
        if not isinstance(obj, pl.DataFrame):
            raise TypeError(f"{asset_name} must output a Polars DataFrame")

        destination = f"{self.silver_root}/{table}"
        client = s3_client()
        if table == "stores":
            delete_s3_prefix(destination, client)
            obj.write_parquet(f"{destination}/part-0.parquet")
            return
        if "dt" not in obj.columns:
            raise ValueError(f"{asset_name} output is missing the 'dt' column")

        for partition in obj.partition_by("dt"):
            dt = partition["dt"][0]
            partition_path = f"{destination}/dt={dt}"
            delete_s3_prefix(partition_path, client)
            partition.drop("dt").write_parquet(
                f"{partition_path}/part-0.parquet"
            )

    def load_input(self, context: dg.InputContext) -> pl.DataFrame:
        if context.upstream_output is None:
            raise RuntimeError("input has no upstream asset output")

        asset_name = context.upstream_output.asset_key.path[-1]
        bronze_prefix = _BRONZE_SOURCE_PREFIXES.get(asset_name)
        if bronze_prefix is not None:
            source = f"{self.bronze_root}/{bronze_prefix}/**/*.csv"
            if context.has_asset_partitions:
                window_key = context.asset_partition_key
                source = (
                    f"{self.bronze_root}/{bronze_prefix}/"
                    f"window={window_key}/**/*.csv"
                )
            return pl.scan_csv(source).collect()

        table = _SILVER_TABLES.get(asset_name)
        if table is None:
            raise ValueError(f"unsupported input asset: {asset_name}")

        source = (
            f"{self.silver_root}/{table}/*.parquet"
            if table == "stores"
            else f"{self.silver_root}/{table}/**/*.parquet"
        )
        return pl.scan_parquet(source).collect()


class RustFSResource(dg.ConfigurableResource):
    endpoint_url: str = "http://localhost:9000"
    access_key_id: str | None = None
    secret_access_key: str | None = None
    region_name: str = "us-east-1"
    bucket: str = "bronze"

    def get_client(self) -> Any:
        import boto3
        from botocore.config import Config

        access_key_id = (
            self.access_key_id
            or os.getenv("AWS_ACCESS_KEY_ID")
            or os.getenv("RUSTFS_ACCESS_KEY")
            or os.getenv("MINIO_ROOT_USER")
        )
        secret_access_key = (
            self.secret_access_key
            or os.getenv("AWS_SECRET_ACCESS_KEY")
            or os.getenv("RUSTFS_SECRET_KEY")
            or os.getenv("MINIO_ROOT_PASSWORD")
        )
        if not access_key_id or not secret_access_key:
            raise RuntimeError(
                "Set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or "
                "RUSTFS_ACCESS_KEY/RUSTFS_SECRET_KEY for RustFS access."
            )

        return boto3.client(
            "s3",
            endpoint_url=self.endpoint_url.rstrip("/"),
            aws_access_key_id=access_key_id,
            aws_secret_access_key=secret_access_key,
            region_name=self.region_name,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                request_checksum_calculation="when_required",
                response_checksum_validation="when_required",
            ),
        )


class MLflowResource(dg.ConfigurableResource):
    tracking_uri: str = "http://localhost:5000"
    model_name: str = "favorita-forecaster"

    def get_client(self) -> Any:
        from mlflow.tracking import MlflowClient

        return MlflowClient(tracking_uri=self.tracking_uri)


class FeastResource(dg.ConfigurableResource):
    repo_path: str = "feature_repo"

    def get_store(self) -> Any:
        from feast import FeatureStore

        repo_path = Path(self.repo_path).expanduser()
        if not repo_path.is_absolute():
            repo_path = PROJECT_ROOT / repo_path
        return FeatureStore(repo_path=str(repo_path))


class SelfHealerResource(dg.ConfigurableResource):
    agent_mode: str = "mock"
    project_root: str = str(PROJECT_ROOT)


@dg.definitions
def resources() -> dg.Definitions:
    return dg.Definitions(
        resources={
            "bronze_silver_io_manager": BronzeSilverIOManager(),
            "rustfs": RustFSResource(
                endpoint_url=(
                    os.getenv("MINIO_ENDPOINT")
                    or os.getenv("MINIO_INTERNAL_ENDPOINT")
                    or "http://localhost:9000"
                ),
                region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
            ),
            "mlflow": MLflowResource(
                # MLFLOW_TRACKING_URI may be set-but-empty in container env;
                # os.getenv would return "" instead of the default, silently
                # falling back to a local ./mlruns file store
                tracking_uri=(
                    os.getenv("MLFLOW_TRACKING_URI")
                    or os.getenv("MLFLOW_INTERNAL_TRACKING_URI")
                    or "http://localhost:5000"
                )
            ),
            "feast": FeastResource(
                repo_path=os.getenv("FEAST_REPO_PATH", "feature_repo")
            ),
            "self_healer": SelfHealerResource(
                agent_mode=os.getenv("AGENT_MODE", "mock")
            ),
        }
    )
