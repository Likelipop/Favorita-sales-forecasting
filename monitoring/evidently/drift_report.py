"""Feature drift + trailing RMSLE report.

Compares the feature distribution of a *current* window (a fed batch's
gold partitions) against the *reference* window (training baseline).

Metrics per feature:
- **PSI** (Population Stability Index) — works for numeric and
  categorical columns. ``psi > PSI_THRESHOLD`` flags drift.
- **KS test** p-value — numeric columns only, second opinion.
  ``p < KS_ALPHA`` flags drift.

Plus a dataset-level ``dataset_drift_score`` (share of drifted features)
and ``trailing_rmsle`` when the current window has ground truth — every
gold row carries ``sales``, so replay/synthetic windows can be scored
against the current ``@champion`` model.

Why not the ``evidently`` package: it is heavy and we only need two
metrics over ~20 features — scipy/numpy/polars (already deps) suffice.
Decision recorded in ``mi_doc/final/progress.md`` (D0).

Usage (inside the Dagster/evidently container, which has the
``orchestrator`` package + mlflow installed):

    python /app/monitoring/evidently/drift_report.py \
        --start 2017-04-01 --end 2017-04-07 \
        --out /app/data/monitoring/drift_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import stats

# orchestrator is installed in the Dagster image venv; when running from a
# repo checkout, fall back to the source tree.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "orchestrator" / "src"))

from orchestrator.training_lib.dataset import (  # noqa: E402
    CATEGORICAL_COLS,
    NON_FEATURE_COLS,
    default_gold_root,
    joined_feature_frame,
)

# ---------------------------------------------------------------------------
# Thresholds — starting guesses, tuned during the T7.11 demo run. A feature
# is "drifted" when EITHER signal fires ( PSI is sensitive to binning,
# KS to shape ); the check asset uses the aggregate counts below.
# ---------------------------------------------------------------------------
PSI_THRESHOLD = 0.2
KS_ALPHA = 0.01
#: KS p-values are ~0 for ANY difference at our sample sizes (n≈300k), so
#: the test alone flags everything. Require a minimum *effect size* too —
#: KS statistic is the sup-norm distance between the two CDFs.
KS_STAT_THRESHOLD = 0.15
N_BINS = 10
#: Cap rows per window so PSI/KS stay fast and memory stays bounded.
#: Quantile estimates are stable far below the full ~2.7M baseline rows.
MAX_SAMPLE_ROWS = 300_000
#: Training baseline = the reference distribution (pre-drift by design).
BASELINE_START = date(2013, 1, 1)
BASELINE_END = date(2016, 12, 31)
DEFAULT_GOLD_ROOT = Path("data/gold")
DEFAULT_OUT = Path("data/monitoring/drift_report.json")
#: Registered model + alias the trailing RMSLE is computed against.
MODEL_NAME = "favorita-forecaster"
MODEL_ALIAS = "champion"

#: Deterministic calendar features are EXCLUDED from drift monitoring:
#: they are defined by the date itself, so two arbitrary windows always
#: show different marginals (day_of_month, weekday mix, holiday schedule)
#: without any data having drifted. Monitoring them produces guaranteed
#: false alarms — observed on the first normal-batch run (I8/D7).
CALENDAR_FEATURES = {
    "weekday", "day_of_month", "is_weekend", "is_month_start",
    "is_month_end", "is_payday", "holiday_count", "transfer_day_count",
    "holiday_type", "is_holiday", "is_transfer_day",
}

#: Minimum non-null support per side before PSI/KS mean anything.
#: Date-level features (e.g. the weekly oil index) repeat one value per
#: entity row but only have a handful of *distinct dates* per window —
#: PSI on 5 effective points is noise, not signal.
MIN_SUPPORT = 50


# ---------------------------------------------------------------------------
# PSI helpers — pure numpy, easy to unit test
# ---------------------------------------------------------------------------

def _psi_from_probs(ref_prob: np.ndarray, cur_prob: np.ndarray) -> float:
    """PSI = sum((actual - expected) * ln(actual / expected))."""
    eps = 1e-4
    ref = np.clip(ref_prob, eps, 1.0)
    cur = np.clip(cur_prob, eps, 1.0)
    ref = ref / ref.sum()
    cur = cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_numeric(reference: np.ndarray, current: np.ndarray) -> float | None:
    """PSI over equal-frequency bins whose edges come from the reference."""
    ref = reference[~np.isnan(reference)]
    cur = current[~np.isnan(current)]
    if ref.size == 0 or cur.size == 0:
        return None
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, N_BINS + 1)))
    if edges.size < 3:
        # Degenerate column: both sides ~constant. Equal -> no drift;
        # different -> clear drift (return a value above threshold).
        if np.allclose(np.nanmean(ref), np.nanmean(cur)):
            return 0.0
        return PSI_THRESHOLD * 2.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_hist = np.histogram(ref, bins=edges)[0] / ref.size
    cur_hist = np.histogram(cur, bins=edges)[0] / cur.size
    return _psi_from_probs(ref_hist, cur_hist)


def psi_categorical(reference: pl.Series, current: pl.Series) -> float | None:
    """PSI over category frequencies (smoothing handles unseen categories)."""
    ref_counts = dict(
        reference.drop_nulls().value_counts().iter_rows()
    )
    cur_counts = dict(
        current.drop_nulls().value_counts().iter_rows()
    )
    if not ref_counts or not cur_counts:
        return None
    categories = set(ref_counts) | set(cur_counts)
    ref_total = sum(ref_counts.values())
    cur_total = sum(cur_counts.values())
    ref_prob = np.array(
        [ref_counts.get(c, 0) / ref_total for c in categories]
    )
    cur_prob = np.array(
        [cur_counts.get(c, 0) / cur_total for c in categories]
    )
    return _psi_from_probs(ref_prob, cur_prob)


# ---------------------------------------------------------------------------
# Window loading
# ---------------------------------------------------------------------------

def _feature_columns(schema: dict[str, pl.DataType]) -> tuple[list[str], list[str]]:
    """Split feature columns into (numeric, categorical) per the contract."""
    features = [
        name for name in schema if name not in NON_FEATURE_COLS
    ]
    cat = [c for c in features if c in CATEGORICAL_COLS]
    num = [
        c for c in features
        if c not in cat and schema[c].is_numeric()
    ]
    return num, cat


def _collect_window(
    start: date,
    end: date,
    gold_root: Path,
    extra_cols: tuple[str, ...] = (),
    max_rows: int = MAX_SAMPLE_ROWS,
) -> pl.DataFrame:
    """Join Gold for ``[start, end]`` and collect feature columns (+ extras).

    Deterministic row-index stride sampling bounds memory on the ~2.7M-row
    baseline while staying representative (every k-th row of a stable scan
    order). Windows below ``max_rows`` collect in full.
    """
    frame, _ = joined_feature_frame(start, end, gold_root)
    num_cols, cat_cols = _feature_columns(frame.collect_schema())
    keep = [*num_cols, *cat_cols, *[c for c in extra_cols if c not in num_cols + cat_cols]]
    frame = frame.select(keep)

    n_rows = frame.select(pl.len()).collect().item()
    if n_rows > max_rows:
        stride = math.ceil(n_rows / max_rows)
        frame = (
            frame.with_row_index("_ridx")
            .filter(pl.col("_ridx") % stride == 0)
            .drop("_ridx")
        )
    return frame.collect()


def compute_drift(
    reference: pl.DataFrame,
    current: pl.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
) -> list[dict[str, Any]]:
    """Per-feature drift metrics. Returns one dict per feature."""
    results: list[dict[str, Any]] = []
    for col in num_cols:
        ref_arr = reference[col].to_numpy().astype(np.float64)
        cur_arr = current[col].to_numpy().astype(np.float64)
        ref_nn = ref_arr[~np.isnan(ref_arr)]
        cur_nn = cur_arr[~np.isnan(cur_arr)]
        if ref_nn.size < MIN_SUPPORT or cur_nn.size < MIN_SUPPORT:
            results.append(
                {
                    "name": col,
                    "kind": "numeric",
                    "psi": None,
                    "ks_statistic": None,
                    "ks_pvalue": None,
                    "drifted": False,
                    "skipped_reason": (
                        f"insufficient_support "
                        f"(ref={ref_nn.size}, cur={cur_nn.size} "
                        f"< {MIN_SUPPORT})"
                    ),
                }
            )
            continue
        psi = psi_numeric(ref_arr, cur_arr)
        ks_stat = ks_p = None
        ks = stats.ks_2samp(ref_nn, cur_nn)
        ks_stat = float(ks.statistic)
        ks_p = float(ks.pvalue)
        drifted = (psi is not None and psi > PSI_THRESHOLD) or (
            ks_p is not None
            and ks_p < KS_ALPHA
            and ks_stat is not None
            and ks_stat > KS_STAT_THRESHOLD
        )
        results.append(
            {
                "name": col,
                "kind": "numeric",
                "psi": psi,
                "ks_statistic": ks_stat,
                "ks_pvalue": ks_p,
                "drifted": drifted,
            }
        )
    for col in cat_cols:
        ref_support = reference[col].drop_nulls().len()
        cur_support = current[col].drop_nulls().len()
        if ref_support < MIN_SUPPORT or cur_support < MIN_SUPPORT:
            results.append(
                {
                    "name": col,
                    "kind": "categorical",
                    "psi": None,
                    "ks_pvalue": None,
                    "drifted": False,
                    "skipped_reason": (
                        f"insufficient_support "
                        f"(ref={ref_support}, cur={cur_support} "
                        f"< {MIN_SUPPORT})"
                    ),
                }
            )
            continue
        psi = psi_categorical(reference[col], current[col])
        drifted = psi is not None and psi > PSI_THRESHOLD
        results.append(
            {
                "name": col,
                "kind": "categorical",
                "psi": psi,
                "ks_pvalue": None,
                "drifted": drifted,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Trailing RMSLE (only when ground truth exists)
# ---------------------------------------------------------------------------

def _champion_version(tracking_uri: str) -> str | None:
    try:
        import mlflow
        from mlflow.tracking import MlflowClient

        client = MlflowClient(tracking_uri=tracking_uri)
        return client.get_model_version_by_alias(MODEL_NAME, MODEL_ALIAS).version
    except Exception:
        return None


def trailing_rmsle(
    current: pl.DataFrame,
    tracking_uri: str,
) -> tuple[float | None, str | None]:
    """Score the @champion model on the current window's gold rows.

    Returns ``(rmsle, error)`` — exactly one is non-null. ``sales`` is the
    ground-truth label already materialized in gold; predictions come from
    the same pyfunc contract used by the inference API.
    """
    if "sales" not in current.columns:
        return None, "no 'sales' column in window frame"
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        model = mlflow.pyfunc.load_model(
            f"models:/{MODEL_NAME}@{MODEL_ALIAS}"
        )
        pdf = current.to_pandas()
        pred = np.asarray(model.predict(pdf), dtype=np.float64)
        actual = pdf["sales"].to_numpy(dtype=np.float64)
        mask = np.isfinite(actual) & np.isfinite(pred)
        if not mask.any():
            return None, "no finite actual/pred pairs"
        rmsle = float(
            np.sqrt(
                np.mean(
                    (np.log1p(pred[mask]) - np.log1p(actual[mask])) ** 2
                )
            )
        )
        return rmsle, None
    except Exception as exc:  # mlflow unreachable, model missing, etc.
        return None, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# Report assembly + CLI
# ---------------------------------------------------------------------------

def build_report(
    current_start: date,
    current_end: date,
    reference_start: date = BASELINE_START,
    reference_end: date = BASELINE_END,
    gold_root: str | Path | None = None,
    tracking_uri: str | None = None,
    regime: str | None = None,
    max_rows: int = MAX_SAMPLE_ROWS,
    skip_rmsle: bool = False,
) -> dict[str, Any]:
    if gold_root:
        root = Path(gold_root)
    elif DEFAULT_GOLD_ROOT.exists():
        root = DEFAULT_GOLD_ROOT
    else:
        # inside containers the cwd differs — ask the dataset module,
        # which knows the repo layout
        root = default_gold_root()
    tracking_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", "http://localhost:5000"
    )

    reference = _collect_window(
        reference_start, reference_end, root, max_rows=max_rows
    )
    # current window keeps `sales` for the RMSLE section
    current = _collect_window(
        current_start, current_end, root, extra_cols=("sales",),
        max_rows=max_rows,
    )

    # feature column lists are identical by construction (same gold schema);
    # deterministic calendar features are excluded — see CALENDAR_FEATURES
    num_cols = [
        c for c in reference.columns
        if c in reference.schema and reference.schema[c].is_numeric()
        and c not in NON_FEATURE_COLS and c != "sales"
        and c not in CALENDAR_FEATURES
    ]
    cat_cols = [
        c for c in CATEGORICAL_COLS
        if c in reference.columns and c not in CALENDAR_FEATURES
    ]

    features = compute_drift(reference, current, num_cols, cat_cols)
    drifted = [f for f in features if f["drifted"]]
    # score over *evaluated* features only — insufficient-support skips
    # must not dilute (or inflate) the denominator
    evaluated = [f for f in features if f["psi"] is not None]
    score = len(drifted) / len(evaluated) if evaluated else 0.0

    rmsle, rmsle_error = (None, None)
    champion_version = None
    if not skip_rmsle:
        rmsle, rmsle_error = trailing_rmsle(current, tracking_uri)
        champion_version = _champion_version(tracking_uri)

    return {
        "generated_at": date.today().isoformat(),
        "reference_window": {
            "start": reference_start.isoformat(),
            "end": reference_end.isoformat(),
        },
        "current_window": {
            "start": current_start.isoformat(),
            "end": current_end.isoformat(),
        },
        "regime_hint": regime,
        "champion_version": champion_version,
        "features": features,
        "dataset_drift_score": score,
        "drifted_features_count": len(drifted),
        "evaluated_features_count": len(evaluated),
        "drifted_feature_names": [f["name"] for f in drifted],
        "trailing_rmsle": rmsle,
        "rmsle_error": rmsle_error,
        "sample_rows": {
            "reference": reference.height,
            "current": current.height,
        },
    }


def _parse_date(value: str) -> date:
    return date.fromisoformat(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", required=True, type=_parse_date,
                        help="current window start (YYYY-MM-DD)")
    parser.add_argument("--end", required=True, type=_parse_date,
                        help="current window end (YYYY-MM-DD)")
    parser.add_argument("--ref-start", type=_parse_date,
                        default=BASELINE_START)
    parser.add_argument("--ref-end", type=_parse_date,
                        default=BASELINE_END)
    parser.add_argument("--gold-root", type=Path, default=DEFAULT_GOLD_ROOT)
    parser.add_argument("--tracking-uri", default=None,
                        help="MLflow tracking URI (env MLFLOW_TRACKING_URI "
                             "or http://localhost:5000)")
    parser.add_argument("--regime", default=None,
                        help="expected regime label (metadata only)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-rows", type=int, default=MAX_SAMPLE_ROWS)
    parser.add_argument("--skip-rmsle", action="store_true",
                        help="skip champion scoring (no mlflow needed)")
    args = parser.parse_args(argv)

    report = build_report(
        current_start=args.start,
        current_end=args.end,
        reference_start=args.ref_start,
        reference_end=args.ref_end,
        gold_root=args.gold_root,
        tracking_uri=args.tracking_uri,
        regime=args.regime,
        max_rows=args.max_rows,
        skip_rmsle=args.skip_rmsle,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"drift_score={report['dataset_drift_score']:.3f} "
        f"drifted={report['drifted_features_count']} "
        f"rmsle={report['trailing_rmsle']} -> {args.out}"
    )
    if report["rmsle_error"]:
        print(f"rmsle_error: {report['rmsle_error']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
