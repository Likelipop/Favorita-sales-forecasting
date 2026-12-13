import os
from pathlib import Path
from typing import Any, Sequence

import dagster as dg


PROJECT_ROOT = Path(__file__).resolve().parents[4]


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


class SparkPipesResource(dg.ConfigurableResource):
    container_name: str = "favorita-spark-master"
    master_url: str = "spark://spark-master:7077"
    spark_submit_path: str = "/opt/spark/bin/spark-submit"
    docker_executable: str = "docker"

    def build_command(
        self,
        script_path: str,
        arguments: Sequence[str] = (),
    ) -> list[str]:
        if not script_path:
            raise ValueError("script_path must not be empty")
        return [
            self.docker_executable,
            "exec",
            "--env",
            "DAGSTER_PIPES_CONTEXT",
            "--env",
            "DAGSTER_PIPES_MESSAGES",
            self.container_name,
            self.spark_submit_path,
            "--master",
            self.master_url,
            script_path,
            *arguments,
        ]

    def submit(
        self,
        context: dg.AssetExecutionContext,
        script_path: str,
        arguments: Sequence[str] = (),
    ) -> Any:
        client = dg.PipesSubprocessClient()
        return client.run(
            context=context,
            command=self.build_command(script_path, arguments),
        )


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
            "rustfs": RustFSResource(
                endpoint_url=os.getenv(
                    "MINIO_ENDPOINT",
                    os.getenv("MINIO_INTERNAL_ENDPOINT", "http://localhost:9000"),
                ),
                region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
            ),
            "mlflow": MLflowResource(
                tracking_uri=os.getenv(
                    "MLFLOW_TRACKING_URI",
                    os.getenv("MLFLOW_INTERNAL_TRACKING_URI", "http://localhost:5000"),
                )
            ),
            "spark_pipes": SparkPipesResource(
                container_name=os.getenv(
                    "SPARK_MASTER_CONTAINER", "favorita-spark-master"
                ),
                master_url=os.getenv("SPARK_MASTER", "spark://spark-master:7077"),
            ),
            "feast": FeastResource(
                repo_path=os.getenv("FEAST_REPO_PATH", "feature_repo")
            ),
            "self_healer": SelfHealerResource(
                agent_mode=os.getenv("AGENT_MODE", "mock")
            ),
        }
    )
