"""In-process Polars compute for the medallion layers.

Silver/Gold run inside the Dagster daemon — no external cluster. Data moves
through RustFS (S3 API); local ``data/gold`` is a mirror for Feast.
"""
