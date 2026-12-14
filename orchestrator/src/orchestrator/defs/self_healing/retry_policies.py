"""Tier 1 Dagster RetryPolicy presets for compute (Polars), RustFS, and MLflow steps."""

import dagster as dg

INFRA_RETRY_POLICY = dg.RetryPolicy(
    max_retries=3,
    delay=15,
    backoff=dg.Backoff.EXPONENTIAL,
    jitter=dg.Jitter.PLUS_MINUS,
)
