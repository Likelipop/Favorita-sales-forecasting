"""Assemble the training frame from Gold parquet.

Reads ``data/gold/<feature_set>/dt=*/**/*.parquet`` (the local mirror written
by ``compute/gold_features.py``), joins the three feature sets, and returns a
pandas DataFrame with the leakage-safe feature columns plus the ``sales``
target. See ``05_leakage_guardrails.md`` — the exclusion list below is the
contract; ``sales`` itself is the label and must never be a feature.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

GOLD_SUBDIRS = ("sales_features", "calendar_features", "store_profile")

#: Columns that must NEVER be model features (label / identifiers / bookkeeping)
NON_FEATURE_COLS = {
    "sales",          # the label
    "id",             # source row id
    "created",        # wall-clock write timestamp
    "dt",             # hive partition col (duplicate of date)
    "event_timestamp",# feast bookkeeping
    "date",           # kept for filtering, dropped from X
    "store_nbr", "family", "store_family_id",  # entity keys
}

#: Low-cardinality categoricals kept as strings -> pandas `category`
CATEGORICAL_COLS = {"store_type", "holiday_type"}


def default_gold_root() -> Path:
    repo_root = Path(__file__).resolve().parents[4]
    for candidate in (Path("data/gold"), repo_root / "data/gold"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("data/gold mirror not found — run gold features first")


def _scan_gold(gold_root: Path, feature_set: str) -> pl.LazyFrame:
    return pl.scan_parquet(str(gold_root / feature_set / "**" / "*.parquet"))


def load_training_frame(
    start: date | None = None,
    end: date | None = None,
    gold_root: str | Path | None = None,
) -> Any:
    """Return a pandas DataFrame: feature columns + ``sales`` target + ``date``.

    ``start``/``end`` bound the *target* date (inclusive). Pass ``end`` =
    simulated "now" for walk-forward retraining.
    """
    import pandas as pd

    root = Path(gold_root) if gold_root else default_gold_root()

    sales = _scan_gold(root, "sales_features")
    calendar = _scan_gold(root, "calendar_features")
    profile = _scan_gold(root, "store_profile")

    df = (
        sales.join(calendar, on="date", how="left")
        .join(
            profile.select(
                "store_nbr",
                "date",
                "store_avg_sales_90d",
                "store_active_days_90d",
                "store_avg_onpromotion_90d",
                "store_type",
                "city",
                "state",
                "cluster",
            ),
            on=["store_nbr", "date"],
            how="left",
        )
        .collect()
    )

    if start is not None:
        df = df.filter(pl.col("date") >= start)
    if end is not None:
        df = df.filter(pl.col("date") <= end)

    pdf = df.to_pandas()
    for col in CATEGORICAL_COLS & set(pdf.columns):
        pdf[col] = pdf[col].astype("category")
    return pdf


def feature_columns(df: Any) -> list[str]:
    """Feature columns of a frame produced by ``load_training_frame``."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def split_xy(df: Any) -> tuple[Any, Any]:
    """Return (X, y) with X restricted to feature columns."""
    cols = feature_columns(df)
    return df[cols].copy(), df["sales"]
