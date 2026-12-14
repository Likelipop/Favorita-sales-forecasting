"""Assemble model inputs for /predict — the serving-side feature contract.

Two paths, merged into one DataFrame:

- **gold**: the forecast date is inside a materialized gold partition —
  read the exact training row (sales_features ⋈ calendar_features ⋈
  store_profile ⋈ dim_store).
- **live**: the date is beyond gold — recompute the same features from
  silver on the fly. The lag/rolling expressions below mirror
  ``orchestrator/compute/gold_features.py`` (the source of truth); keep
  them in sync.

Documented approximations for live dates (see
``mi_doc/notes/08_phase6_inference_plan.md`` risks):

- ``onpromotion`` for date D is unknowable → we reuse ``onpromotion_lag_1d``.
- calendar holiday/oil fields for D come from the latest gold calendar row
  ``<= D`` (future holidays are unknowable anyway); deterministic fields
  (weekday, payday, month edges) are computed exactly.
- ``transactions_lag_1d`` uses silver transactions of D-1 (same rule as
  gold: transactions are never same-day).
"""

from __future__ import annotations

import calendar as _calendar
import os
from bisect import bisect_right
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl

from .schemas import PredictEntity

# ---------------------------------------------------------------- contract
# Copied from orchestrator/training_lib/dataset.py — the leakage contract.
# The API image does not ship the orchestrator package, so the exclusion
# set is duplicated here intentionally. Keep in sync.

NON_FEATURE_COLS = {
    "sales", "id", "created", "dt", "event_timestamp", "date",
    "store_nbr", "family", "store_family_id",
}

#: Columns the model treats as categoricals (ordinal-encoded by the
#: ForecastPyfunc wrapper at predict time).
CATEGORICAL_COLS = {"store_type", "holiday_type", "city", "state"}

#: How far back live feature computation looks. Must cover the largest
#: window gold uses: store_profile rolling 90d + sales lags 28d.
LIVE_LOOKBACK_DAYS = 150

#: Bookkeeping columns dropped from the output frame.
BOOKKEEPING_COLS = {"id", "created", "dt", "event_timestamp"}

GOLD_ROOT = Path(os.getenv("GOLD_ROOT", "data/gold"))
SILVER_ROOT = os.getenv("SILVER_ROOT", "s3://silver")


# ------------------------------------------------------------------ helpers


def _month_has_parquet(table: str, month: str) -> bool:
    """True if ``data/gold/<table>/dt=<month>/`` exists and holds parquet."""
    directory = GOLD_ROOT / table / f"dt={month}"
    return directory.is_dir() and any(directory.glob("*.parquet"))


def _scan_gold_table(table: str, month: str | None = None) -> pl.LazyFrame | None:
    """Scan one gold feature set; ``month`` (YYYY-MM) prunes partitions.

    Returns ``None`` when the month partition does not exist — scanning an
    empty glob raises ComputeError, and a missing month simply means no
    gold coverage for those dates.
    """
    if month and not _month_has_parquet(table, month):
        return None
    if month:
        pattern = str(GOLD_ROOT / table / f"dt={month}" / "*.parquet")
    else:
        pattern = str(GOLD_ROOT / table / "**" / "*.parquet")
    return pl.scan_parquet(pattern, hive_partitioning=True)


def _scan_silver_table(table: str, start: date, end: date) -> pl.LazyFrame:
    """Scan a silver table restricted to ``dt`` partitions in [start, end]."""
    return pl.scan_parquet(
        f"{SILVER_ROOT}/{table}/**/*.parquet",
        hive_partitioning=True,
    ).filter((pl.col("dt") >= pl.lit(start)) & (pl.col("dt") <= pl.lit(end)))


def _requests_frame(requests: list[PredictEntity]) -> pl.DataFrame:
    """Requests as a polars frame with a stable row order ``_ord``."""
    return pl.DataFrame(
        {
            "_ord": list(range(len(requests))),
            "store_nbr": [r.store_nbr for r in requests],
            "family": [r.family for r in requests],
            "forecast_date": [r.forecast_date for r in requests],
        }
    ).with_columns(pl.col("forecast_date").cast(pl.Date))


# ------------------------------------------------------------ gold-covered


def _gold_rows(req: pl.DataFrame) -> tuple[pd.DataFrame, set[tuple[int, str, date]]]:
    """Return (feature rows incl. ``_ord``, matched keys) for gold-covered requests."""
    matched_keys: set[tuple[int, str, date]] = set()
    frames: list[pl.DataFrame] = []

    dim_store = (
        _scan_gold_table("dim_store")
        .select("store_nbr", "store_type", "city", "state", "cluster")
        .collect()
    )

    months = sorted({d.strftime("%Y-%m") for d in req["forecast_date"].to_list()})
    for month in months:
        month_req = req.filter(
            pl.col("forecast_date").dt.strftime("%Y-%m") == month
        )
        store_ids = month_req["store_nbr"].unique().to_list()
        families = month_req["family"].unique().to_list()
        dates = month_req["forecast_date"].to_list()

        sales_lazy = _scan_gold_table("sales_features", month)
        if sales_lazy is None:
            continue  # no gold coverage for this month at all
        sales = (
            sales_lazy.filter(
                pl.col("store_nbr").is_in(store_ids)
                & pl.col("family").is_in(families)
                & pl.col("date").is_in(dates)
            )
            .collect()
        )
        sales = sales.drop(
            [c for c in ("id", "created", "event_timestamp", "dt", "sales") if c in sales.columns]
        )
        if not sales.is_empty():
            sales = sales.join(
                month_req.select("_ord", "store_nbr", "family", "forecast_date"),
                left_on=["store_nbr", "family", "date"],
                right_on=["store_nbr", "family", "forecast_date"],
                how="inner",
            )
            if "forecast_date" in sales.columns:
                sales = sales.drop("forecast_date")
        if sales.is_empty():
            continue

        calendar_lazy = _scan_gold_table("calendar_features", month)
        calendar = (
            calendar_lazy.filter(pl.col("date").is_in(dates)).collect()
            if calendar_lazy is not None
            else pl.DataFrame()
        )
        calendar = calendar.drop(
            [c for c in ("created", "event_timestamp", "dt") if c in calendar.columns]
        )
        profile_lazy = _scan_gold_table("store_profile", month)
        if profile_lazy is not None:
            profile = (
                profile_lazy.select(
                    "store_nbr",
                    "date",
                    "store_avg_sales_90d",
                    "store_active_days_90d",
                    "store_avg_onpromotion_90d",
                )
                .filter(pl.col("store_nbr").is_in(store_ids) & pl.col("date").is_in(dates))
                .collect()
            )
        else:
            profile = pl.DataFrame(
                schema={
                    "store_nbr": pl.Int64,
                    "date": pl.Date,
                    "store_avg_sales_90d": pl.Float32,
                    "store_active_days_90d": pl.Int64,
                    "store_avg_onpromotion_90d": pl.Float32,
                }
            )

        joined = sales
        if "date" in calendar.columns:
            joined = joined.join(calendar, on="date", how="left")
        if not profile.is_empty():
            joined = joined.join(profile, on=["store_nbr", "date"], how="left")
        joined = joined.join(dim_store, on="store_nbr", how="left")
        frames.append(joined)
        for row in joined.select("store_nbr", "family", "date").iter_rows():
            matched_keys.add((int(row[0]), row[1], row[2]))

    if not frames:
        return pd.DataFrame(), matched_keys
    out = pl.concat(frames, how="diagonal_relaxed").to_pandas()
    return out, matched_keys


# ------------------------------------------------------------------ live


@dataclass
class _LiveContext:
    """Precomputed lookups shared by all live-path requests."""

    sales_by_series: dict[tuple[int, str], pd.DataFrame]
    store_daily: dict[int, pd.DataFrame]
    transactions_by_store: dict[int, pd.Series]
    calendar_by_date: dict[date, dict[str, Any]]
    calendar_dates: list[date]
    dim_by_store: dict[int, dict[str, Any]]


def _load_live_context(req: pl.DataFrame) -> _LiveContext:
    forecast_dates = req["forecast_date"].to_list()
    min_date = min(forecast_dates) - timedelta(days=LIVE_LOOKBACK_DAYS)
    max_date = max(forecast_dates)
    store_ids = req["store_nbr"].unique().to_list()
    families = req["family"].unique().to_list()

    # --- silver sales: per (store, family) daily series before forecast dates
    sales = (
        _scan_silver_table("sales", min_date, max_date)
        .filter(pl.col("store_nbr").is_in(store_ids) & pl.col("family").is_in(families))
        .select("store_nbr", "family", "date", "sales", "onpromotion")
        .collect()
        .to_pandas()
    )
    sales_by_series = {
        key: grp.sort_values("date").reset_index(drop=True)
        for key, grp in sales.groupby(["store_nbr", "family"], sort=False)
    }

    # --- store-level daily aggregates for the trailing-90d profile baselines
    store_daily: dict[int, pd.DataFrame] = {}
    if not sales.empty:
        daily = (
            sales.groupby(["store_nbr", "date"], as_index=False)
            .agg(day_sales=("sales", "sum"), day_onpromotion=("onpromotion", "mean"))
            .sort_values(["store_nbr", "date"])
        )
        store_daily = {
            int(store): grp.reset_index(drop=True)
            for store, grp in daily.groupby("store_nbr", sort=False)
        }

    # --- transactions per store per date (feature for D uses transactions of D-1)
    transactions_by_store: dict[int, pd.Series] = {}
    transactions = (
        _scan_silver_table("transactions", min_date, max_date)
        .filter(pl.col("store_nbr").is_in(store_ids))
        .select("store_nbr", "date", "transactions")
        .collect()
        .to_pandas()
    )
    if not transactions.empty:
        for store, grp in transactions.groupby("store_nbr"):
            transactions_by_store[int(store)] = (
                grp.set_index("date")["transactions"].sort_index()
            )

    # --- gold calendar: lookup table date -> feature row (for <= D fallback)
    calendar_all = _scan_gold_table("calendar_features").collect()
    calendar_all = calendar_all.drop(
        [c for c in ("created", "event_timestamp", "dt") if c in calendar_all.columns]
    )
    calendar_all = calendar_all.to_pandas()
    calendar_by_date = {
        _as_date(row["date"]): {k: v for k, v in row.items() if k != "date"}
        for _, row in calendar_all.iterrows()
    }
    calendar_dates = sorted(calendar_by_date)

    # --- dim_store: static store attributes
    dim = (
        _scan_gold_table("dim_store")
        .select("store_nbr", "store_type", "city", "state", "cluster")
        .collect()
        .to_pandas()
    )
    dim_by_store = {
        int(row["store_nbr"]): {k: v for k, v in row.items() if k != "store_nbr"}
        for _, row in dim.iterrows()
    }

    return _LiveContext(
        sales_by_series=sales_by_series,
        store_daily=store_daily,
        transactions_by_store=transactions_by_store,
        calendar_by_date=calendar_by_date,
        calendar_dates=calendar_dates,
        dim_by_store=dim_by_store,
    )


def _month_end(d: date) -> date:
    """Last calendar day of ``d``'s month."""
    return date(d.year, d.month, _calendar.monthrange(d.year, d.month)[1])


def _as_date(value: Any) -> date:
    """Normalize pandas Timestamps / datetime64 scalars to ``datetime.date``."""
    if isinstance(value, pd.Timestamp):
        return value.date()
    return value


def _calendar_row(fc_date: date, ctx: _LiveContext) -> dict[str, Any]:
    """Calendar features for ``fc_date``.

    Deterministic fields are computed exactly; holiday/oil fields reuse the
    latest gold calendar row ``<= fc_date`` (approximation — see module
    docstring).
    """
    row: dict[str, Any] = {
        "weekday": fc_date.isoweekday(),
        "day_of_month": fc_date.day,
        "is_weekend": int(fc_date.isoweekday() in (6, 7)),
        "is_month_start": int(fc_date.day == 1),
        "is_month_end": int(fc_date == _month_end(fc_date)),
        "is_payday": int(fc_date.day == 15 or fc_date == _month_end(fc_date)),
    }
    # latest gold calendar row <= fc_date (bisect on sorted dates)
    pos = bisect_right(ctx.calendar_dates, fc_date)
    if pos > 0:
        gold = ctx.calendar_by_date[ctx.calendar_dates[pos - 1]]
        for key in (
            "holiday_count",
            "transfer_day_count",
            "is_holiday",
            "is_transfer_day",
            "holiday_type",
            "dcoilwtico_lag_1d",
            "oil_roll_mean_7d",
        ):
            if key in gold:
                row[key] = gold[key]
    else:
        row.update(
            holiday_count=0,
            transfer_day_count=0,
            is_holiday=0,
            is_transfer_day=0,
            holiday_type="None",
            dcoilwtico_lag_1d=np.nan,
            oil_roll_mean_7d=np.nan,
        )
    return row


def _sales_features(series: pd.DataFrame | None, fc_date: date) -> dict[str, Any]:
    """Lag/rolling sales features for one (store, family) series at fc_date.

    Mirrors ``build_sales_features`` in compute/gold_features.py: gold's
    ``shift(k).over(group)`` counts *rows* of the daily series (one row per
    date with data), and ``shift(1).rolling_*(N)`` needs a full N-row
    window — partial windows yield null, so we emit NaN likewise.
    """
    empty = {
        "sales_lag_1d": np.nan, "sales_lag_7d": np.nan,
        "sales_lag_14d": np.nan, "sales_lag_28d": np.nan,
        "sales_roll_mean_7d": np.nan, "sales_roll_mean_28d": np.nan,
        "sales_roll_std_28d": np.nan,
        "onpromotion": np.nan, "onpromotion_lag_1d": np.nan,
    }
    if series is None or series.empty:
        return empty

    fc_ts = pd.Timestamp(fc_date)
    hist = series[series["date"] < fc_ts]
    if hist.empty:
        return empty

    sales_vals = hist["sales"].to_numpy(dtype=np.float64)
    onpromo_vals = hist["onpromotion"].to_numpy(dtype=np.float64)

    # gold computes shift(k) relative to the *current* row D. Live requests
    # have no row at D, so the virtual current row sits one past the last
    # history row: lag_kd = the k-th row back from that position, i.e.
    # sales_vals[-k] (lag_1d = most recent day before D).
    def row_lag(k: int) -> float:
        return float(sales_vals[-k]) if len(sales_vals) >= k else np.nan

    onpromotion_lag_1d = (
        float(onpromo_vals[-1]) if len(onpromo_vals) else np.nan
    )
    return {
        "sales_lag_1d": row_lag(1),
        "sales_lag_7d": row_lag(7),
        "sales_lag_14d": row_lag(14),
        "sales_lag_28d": row_lag(28),
        "sales_roll_mean_7d": (
            float(np.mean(sales_vals[-7:])) if len(sales_vals) >= 7 else np.nan
        ),
        "sales_roll_mean_28d": (
            float(np.mean(sales_vals[-28:])) if len(sales_vals) >= 28 else np.nan
        ),
        # polars rolling_std uses ddof=1 — match it
        "sales_roll_std_28d": (
            float(np.std(sales_vals[-28:], ddof=1)) if len(sales_vals) >= 28 else np.nan
        ),
        # onpromotion for D is unknowable -> reuse yesterday's flag
        # (documented heuristic, see module docstring)
        "onpromotion": onpromotion_lag_1d,
        "onpromotion_lag_1d": onpromotion_lag_1d,
    }


def _store_profile_features(
    daily: pd.DataFrame | None, fc_date: date
) -> dict[str, Any]:
    """Trailing-90d store baselines ending at D-1 (mirrors gold)."""
    empty = {
        "store_avg_sales_90d": np.nan,
        "store_active_days_90d": np.nan,
        "store_avg_onpromotion_90d": np.nan,
    }
    if daily is None:
        return empty
    hist = daily[daily["date"] < pd.Timestamp(fc_date)].tail(90)
    if hist.empty:
        return empty
    return {
        "store_avg_sales_90d": float(hist["day_sales"].mean()),
        "store_active_days_90d": float(hist["day_sales"].notna().sum()),
        "store_avg_onpromotion_90d": float(hist["day_onpromotion"].mean()),
    }


def _live_rows(req: pl.DataFrame, unmatched: set[tuple[int, str, date]]) -> pd.DataFrame:
    """Feature rows for requests not covered by gold, with ``_ord``."""
    ctx = _load_live_context(req)
    records = []
    for ord_, store_nbr, family, fc_date in req.select(
        "_ord", "store_nbr", "family", "forecast_date"
    ).iter_rows():
        if (int(store_nbr), family, fc_date) not in unmatched:
            continue
        row: dict[str, Any] = {
            "_ord": ord_,
            "store_nbr": int(store_nbr),
            "family": family,
            "date": fc_date,
        }
        series = ctx.sales_by_series.get((int(store_nbr), family))
        row.update(_sales_features(series, fc_date))
        row.update(_store_profile_features(ctx.store_daily.get(int(store_nbr)), fc_date))
        row.update(_calendar_row(fc_date, ctx))
        row.update(ctx.dim_by_store.get(int(store_nbr), {}))

        txn_lag = np.nan
        txn_series = ctx.transactions_by_store.get(int(store_nbr))
        if txn_series is not None:
            target = pd.Timestamp(fc_date - timedelta(days=1))
            if target in txn_series.index:
                txn_lag = float(txn_series.loc[target])
        row["transactions_lag_1d"] = txn_lag
        records.append(row)

    return pd.DataFrame(records) if records else pd.DataFrame()


# ------------------------------------------------------------------ public


def build_features(
    requests: list[PredictEntity],
) -> tuple[pd.DataFrame, list[str]]:
    """Return ``(feature_frame, sources)`` — one row per request, in order.

    ``sources[i]`` is ``"gold"`` or ``"live"`` for ``requests[i]``.
    Columns match the gold training schema minus bookkeeping/label; the
    ForecastPyfunc wrapper picks the columns it needs and ignores extras.
    """
    req = _requests_frame(requests)

    gold_df, matched = _gold_rows(req)

    all_keys = {
        (int(s), f, d)
        for s, f, d in req.select("store_nbr", "family", "forecast_date").iter_rows()
    }
    unmatched = all_keys - matched
    live_df = _live_rows(req, unmatched) if unmatched else pd.DataFrame()

    # canonical columns: everything except bookkeeping/label/entity keys,
    # plus ``date`` and ``_ord`` for ordering — the model ignores extras
    frames = [df for df in (gold_df, live_df) if not df.empty]
    if not frames:
        return pd.DataFrame(), ["live"] * len(requests)
    excluded = BOOKKEEPING_COLS | (NON_FEATURE_COLS - {"date", "_ord"})
    canonical = [
        c
        for c in dict.fromkeys(c for df in frames for c in df.columns)
        if c not in excluded
    ]
    out_frames = []
    for df in frames:
        df = df.copy()
        for col in canonical:
            if col not in df.columns:
                df[col] = np.nan
        out_frames.append(df[canonical])
    out = pd.concat(out_frames, ignore_index=True)

    # restore exact request order (and duplicate requests) via _ord
    out = out.sort_values("_ord", kind="stable").reset_index(drop=True)
    # _ord came from the request row number — one output row per request
    # because unmatched requests each produced a live row and matched ones
    # produced exactly one gold row per request key.
    out = out.drop(columns=[c for c in ("_ord",) if c in out.columns])

    sources = [
        "gold" if (int(s), f, d) in matched else "live"
        for s, f, d in req.select("store_nbr", "family", "forecast_date").iter_rows()
    ]
    return out, sources
