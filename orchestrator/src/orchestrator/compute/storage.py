"""S3 (RustFS) helpers for Polars compute jobs.

Polars reads/writes ``s3://`` natively via the AWS env vars
(``AWS_ENDPOINT_URL``, ``AWS_ALLOW_HTTP``, ``AWS_ACCESS_KEY_ID``,
``AWS_SECRET_ACCESS_KEY``). boto3 is used only where Polars has no API —
prefix deletion for idempotent overwrites.
"""

import os
from typing import Any
from urllib.parse import urlparse

DEFAULT_ENDPOINT = "http://localhost:9000"


def s3_endpoint() -> str:
    return (
        os.getenv("AWS_ENDPOINT_URL")
        or os.getenv("MINIO_ENDPOINT")
        or os.getenv("MINIO_INTERNAL_ENDPOINT")
        or DEFAULT_ENDPOINT
    ).rstrip("/")


def s3_client() -> Any:
    import boto3
    from botocore.config import Config

    return boto3.client(
        "s3",
        endpoint_url=s3_endpoint(),
        aws_access_key_id=os.getenv("AWS_ACCESS_KEY_ID")
        or os.getenv("RUSTFS_ACCESS_KEY")
        or os.getenv("MINIO_ROOT_USER"),
        aws_secret_access_key=os.getenv("AWS_SECRET_ACCESS_KEY")
        or os.getenv("RUSTFS_SECRET_KEY")
        or os.getenv("MINIO_ROOT_PASSWORD"),
        region_name=os.getenv("AWS_DEFAULT_REGION", "us-east-1"),
        config=Config(
            signature_version="s3v4",
            s3={"addressing_style": "path"},
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )


def parse_s3_url(url: str) -> tuple[str, str]:
    """``s3://bucket/a/b`` -> ``("bucket", "a/b")``."""
    parsed = urlparse(url)
    if parsed.scheme != "s3":
        raise ValueError(f"not an s3 url: {url}")
    return parsed.netloc, parsed.path.lstrip("/")


def delete_prefix(client: Any, bucket: str, prefix: str) -> int:
    """Delete every object under ``prefix`` (no leading slash). Returns count."""
    prefix = prefix.strip("/")
    if prefix:
        prefix += "/"
    deleted = 0
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
        for i in range(0, len(keys), 1000):
            batch = keys[i : i + 1000]
            if batch:
                client.delete_objects(
                    Bucket=bucket, Delete={"Objects": batch, "Quiet": True}
                )
                deleted += len(batch)
    return deleted


def delete_s3_prefix(url: str, client: Any | None = None) -> int:
    """Delete all objects under an ``s3://bucket/prefix`` URL."""
    bucket, prefix = parse_s3_url(url)
    return delete_prefix(client or s3_client(), bucket, prefix)


def delete_s3_object(url: str, client: Any | None = None) -> int:
    """Delete a single ``s3://bucket/key`` object. Returns 1 if deleted."""
    bucket, key = parse_s3_url(url)
    (client or s3_client()).delete_object(Bucket=bucket, Key=key)
    return 1
