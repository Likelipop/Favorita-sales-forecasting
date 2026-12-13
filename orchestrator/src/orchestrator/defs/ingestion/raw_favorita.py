from pathlib import Path
from typing import Any

import dagster as dg

from orchestrator.defs.resources import MinIOResource
from orchestrator.defs.self_healing.retry_policies import INFRA_RETRY_POLICY


PROJECT_ROOT = Path(__file__).resolve().parents[5]
AUXILIARY_FILES = ("stores.csv", "oil.csv", "holidays_events.csv", "transactions.csv")


class RawFavoritaConfig(dg.Config):
    data_root: str | None = None
    sales_paths: list[str] | None = None


def _resolve_path(value: str, data_root: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = data_root / path
    return path.resolve()


def _get_sales_paths(data_root: Path, configured_paths: list[str] | None) -> list[Path]:
    if configured_paths is not None:
        paths = [_resolve_path(path, data_root) for path in configured_paths]
    else:
        split_root = data_root / "splits"
        paths = [
            split_root / "train_baseline" / "train.csv",
            split_root / "val_holdout" / "val.csv",
            *sorted((split_root / "replay_batches").glob("batch_*.csv")),
        ]
    return list(dict.fromkeys(paths))


@dg.asset(retry_policy=INFRA_RETRY_POLICY)
def raw_favorita(
    context: dg.AssetExecutionContext,
    config: RawFavoritaConfig,
    minio: MinIOResource,
) -> dict[str, Any]:
    configured_root = Path(config.data_root).expanduser() if config.data_root else Path("data")
    data_root = (
        configured_root
        if configured_root.is_absolute()
        else PROJECT_ROOT / configured_root
    ).resolve()
    sales_paths = _get_sales_paths(data_root, config.sales_paths)
    if not sales_paths:
        raise dg.Failure(
            description="No sales CSV files were selected for raw ingestion.",
            allow_retries=False,
        )

    auxiliary_paths = [data_root / "raw" / filename for filename in AUXILIARY_FILES]
    all_paths = [*sales_paths, *auxiliary_paths]
    missing_paths = [path for path in all_paths if not path.is_file()]
    if missing_paths:
        raise dg.Failure(
            description=f"Required ingestion files are missing: {missing_paths}",
            allow_retries=False,
        )

    client = minio.get_client()
    prefix = f"raw_favorita/{context.run_id}"
    sales_keys = []
    for index, path in enumerate(sales_paths):
        key = f"{prefix}/sales/{index:04d}_{path.name}"
        client.upload_file(str(path), minio.bucket, key)
        sales_keys.append(key)

    auxiliary_keys = []
    for path in auxiliary_paths:
        key = f"{prefix}/auxiliary/{path.name}"
        client.upload_file(str(path), minio.bucket, key)
        auxiliary_keys.append(key)

    context.add_output_metadata(
        {
            "bronze_bucket": minio.bucket,
            "sales_file_count": len(sales_keys),
            "auxiliary_file_count": len(auxiliary_keys),
            "bronze_prefix": prefix,
        }
    )
    context.log.info(
        "Uploaded %s sales CSVs and %s auxiliary CSVs to s3://%s/%s",
        len(sales_keys),
        len(auxiliary_keys),
        minio.bucket,
        prefix,
    )
    return {
        "bucket": minio.bucket,
        "prefix": prefix,
        "sales_keys": sales_keys,
        "auxiliary_keys": auxiliary_keys,
    }
