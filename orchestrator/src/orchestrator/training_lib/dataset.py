"""Assemble the training frame from Gold parquet.

Reads ``data/gold/<feature_set>/dt=*/**/*.parquet`` (the local mirror written
by ``compute/gold_features.py``), joins the three feature sets, and returns a
pandas DataFrame with the leakage-safe feature columns plus the ``sales``
target. See ``05_leakage_guardrails.md`` — the exclusion list below is the
contract; ``sales`` itself is the label and must never be a feature.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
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

#: Low-cardinality categoricals passed to the model families as pandas categories
CATEGORICAL_COLS = {"store_type", "holiday_type", "city", "state"}


def default_gold_root() -> Path:
    repo_root = Path(__file__).resolve().parents[4]
    for candidate in (Path("data/gold"), repo_root / "data/gold"):
        if candidate.exists():
            return candidate
    raise FileNotFoundError("data/gold mirror not found — run gold features first")


def _scan_gold(gold_root: Path, feature_set: str) -> pl.LazyFrame:
    return pl.scan_parquet(
        str(gold_root / feature_set / "**" / "*.parquet"),
        hive_partitioning=True,
    )


def _scan_dim_store(root: Path) -> pl.LazyFrame:
    return pl.scan_parquet(str(root / "dim_store" / "*.parquet"))


def _filter_date_window(
    frame: pl.LazyFrame,
    start: date | None,
    end: date | None,
) -> pl.LazyFrame:
    # ``dt`` hive partition holds YYYY-MM (month granularity); the ``date``
    # column filter below still bounds rows exactly, so month over-inclusion
    # at the edges is harmless — it only skips partitions fully outside.
    if start is not None:
        frame = frame.filter(
            (pl.col("dt") >= pl.lit(start.strftime("%Y-%m")))
            & (pl.col("date") >= pl.lit(start))
        )
    if end is not None:
        frame = frame.filter(
            (pl.col("dt") <= pl.lit(end.strftime("%Y-%m")))
            & (pl.col("date") <= pl.lit(end))
        )
    return frame.drop("dt")


def _joined_lazy(
    start: date | None,
    end: date | None,
    gold_root: str | Path | None,
) -> tuple[pl.LazyFrame, Path]:
    root = Path(gold_root) if gold_root else default_gold_root()

    sales = _filter_date_window(
        _scan_gold(root, "sales_features"), start, end
    ).drop(["id", "created", "event_timestamp"])
    calendar = _filter_date_window(
        _scan_gold(root, "calendar_features"), start, end
    ).drop(["created", "event_timestamp"])
    profile = _filter_date_window(
        _scan_gold(root, "store_profile"), start, end
    )

    # static store attrs come from dim_store (one row per store) — the fact
    # tables no longer carry strings, so nothing object-typed reaches pandas
    dim_store = _scan_dim_store(root)

    frame = (
        sales.join(calendar, on="date", how="left")
        .join(
            profile.select(
                "store_nbr",
                "date",
                "store_avg_sales_90d",
                "store_active_days_90d",
                "store_avg_onpromotion_90d",
            ),
            on=["store_nbr", "date"],
            how="left",
        )
        .join(
            dim_store.select("store_nbr", "store_type", "city", "state", "cluster"),
            on="store_nbr",
            how="left",
        )
    )
    return frame, root


def _numeric_cols(schema: dict[str, pl.DataType]) -> list[str]:
    return [
        name
        for name, dtype in schema.items()
        if name not in NON_FEATURE_COLS
        and name != "date"
        and dtype.is_numeric()
    ]


def joined_feature_frame(
    start: date | None = None,
    end: date | None = None,
    gold_root: str | Path | None = None,
) -> tuple[pl.LazyFrame, Path]:
    """Public accessor for the joined Gold lazy frame.

    Same joins as the training loaders, exposed for monitoring consumers
    (drift evaluation) that need the raw frame — feature columns plus the
    ``sales`` label and entity keys, before any dtype narrowing.
    """
    return _joined_lazy(start, end, gold_root)


def load_training_frame(
    start: date | None = None,
    end: date | None = None,
    gold_root: str | Path | None = None,
) -> Any:
    """Return a pandas DataFrame: feature columns + ``sales`` target + ``date``.

    ``start``/``end`` bound the *target* date (inclusive). Pass ``end`` =
    simulated "now" for walk-forward retraining.
    """
    frame, _ = _joined_lazy(start, end, gold_root)

    float_columns = [
        name
        for name, dtype in frame.collect_schema().items()
        if dtype == pl.Float64 and name != "sales"
    ]
    if float_columns:
        frame = frame.with_columns(pl.col(float_columns).cast(pl.Float32))

    pdf = frame.collect().to_pandas()
    for col in CATEGORICAL_COLS & set(pdf.columns):
        pdf[col] = pdf[col].astype("category")
    return pdf


@dataclass
class TrainingData:
    """Memory-lean training matrices — no pandas, no object dtypes.

    ``X_num`` is float32, ``X_cat`` holds ordinal codes (int16) for the
    categorical columns, ``dates`` is sorted ascending so ``window()``
    returns views, not copies.
    """

    X_num: np.ndarray
    X_cat: np.ndarray
    y: np.ndarray
    dates: np.ndarray
    num_cols: list[str]
    cat_cols: list[str]
    cat_levels: list[list[str]]

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def window(self, start: date, end: date) -> "TrainingData":
        lo = int(np.searchsorted(self.dates, np.datetime64(start)))
        hi = int(np.searchsorted(self.dates, np.datetime64(end), side="right"))
        return replace(
            self,
            X_num=self.X_num[lo:hi],
            X_cat=self.X_cat[lo:hi],
            y=self.y[lo:hi],
            dates=self.dates[lo:hi],
        )


def _cat_codes(df: pl.DataFrame, col: str) -> tuple[np.ndarray, list[str]]:
    levels = sorted(
        s for s in df[col].drop_nulls().unique().to_list() if s is not None
    )
    mapping = {v: i for i, v in enumerate(levels)}
    codes = (
        df[col]
        .cast(pl.String)
        .fill_null("")
        .replace_strict(mapping, return_dtype=pl.Int16)
        .to_numpy()
    )
    return codes, levels


def load_training_data(
    start: date | None = None,
    end: date | None = None,
    gold_root: str | Path | None = None,
) -> TrainingData:
    """Load the joined Gold frame as numpy arrays sorted by date.

    Same leakage contract as ``load_training_frame`` but skips pandas:
    numeric features stay float32 end-to-end and categoricals become
    ordinal codes. ``dates`` is sorted so date windows are zero-copy
    slices — this is the path ``run_arena`` uses on memory-constrained
    hosts.
    """
    frame, _ = _joined_lazy(start, end, gold_root)
    schema = frame.collect_schema()
    cat_cols = [c for c in sorted(CATEGORICAL_COLS) if c in schema]
    num_cols = _numeric_cols(schema)
    keep = ["date", "sales", *num_cols, *cat_cols]

    # cast every numeric feature to Float32 (ints included) for a uniform
    # float32 matrix downstream
    casts = [
        pl.col(c).cast(pl.Float32)
        for c in num_cols
        if schema[c] != pl.Float32
    ]
    if casts:
        frame = frame.with_columns(casts)

    df = frame.select(keep).sort("date").collect()

    X_num = (
        np.column_stack([df[c].to_numpy() for c in num_cols])
        if num_cols
        else np.empty((df.height, 0), np.float32)
    ).astype(np.float32, copy=False)
    cat_parts = [_cat_codes(df, c) for c in cat_cols]
    X_cat = (
        np.column_stack([codes for codes, _ in cat_parts])
        if cat_parts
        else np.empty((df.height, 0), np.int16)
    )
    return TrainingData(
        X_num=X_num,
        X_cat=X_cat,
        y=df["sales"].to_numpy(),
        dates=df["date"].to_numpy().astype("datetime64[D]"),
        num_cols=num_cols,
        cat_cols=cat_cols,
        cat_levels=[levels for _, levels in cat_parts],
    )


def feature_columns(df: Any) -> list[str]:
    """Feature columns of a frame produced by ``load_training_frame``."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def split_xy(df: Any) -> tuple[Any, Any]:
    """Return (X, y) with X restricted to feature columns."""
    cols = feature_columns(df)
    return df[cols].copy(), df["sales"]
