"""Push Gold feature views into the Feast online store (Redis).

Uses ``materialize(start, end)`` over a bounded lookback window (default:
60 days before the latest gold date) — a full-history materialization
would push ~2.7M entity rows into Redis and OOM the constrained Docker
VM. ``/predict`` does not read the online store (see
08_phase6_inference_plan.md A2); this asset completes the Feast story for
the training/registry path and future online work.
"""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import dagster as dg

from orchestrator.defs.resources import FeastResource, PROJECT_ROOT

DEFAULT_LOOKBACK_DAYS = 60


def _latest_gold_date() -> date | None:
    "Latest ``dt=YYYY-MM`` partition dir under data/gold/sales_features."""
    root = PROJECT_ROOT / "data" / "gold" / "sales_features"
    months = sorted(p.name[3:] for p in root.glob("dt=*") if p.is_dir())
    if not months:
        return None
    # month dirs are YYYY-MM; latest day file inside gives the exact date
    last_month = root / f"dt={months[-1]}"
    days = sorted(p.stem.replace("part-", "") for p in last_month.glob("*.parquet"))
    if not days:
        return None
    return date.fromisoformat(days[-1])


@dg.asset(
    name="feast_materialize",
    group_name="feature_store",
    deps=["gold_sales_features", "gold_calendar_features", "gold_store_profile", "gold_dim_store"],
    description="Incrementally materialize Gold feature views into the Feast online store.",
)
def feast_materialize(
    context: dg.AssetExecutionContext,
    feast: FeastResource,
) -> dg.MaterializeResult:
    op_config = context.op_config or {}
    lookback = int(op_config.get("lookback_days", DEFAULT_LOOKBACK_DAYS))

    end_date = datetime.now(timezone.utc)
    latest = _latest_gold_date()
    if latest is not None:
        # never materialize past the data — Feast would scan empty ranges
        end_date = min(end_date, datetime.combine(latest, datetime.min.time(), timezone.utc))
    start_date = end_date - timedelta(days=lookback)

    store = feast.get_store()
    store.materialize(start_date=start_date, end_date=end_date)
    context.log.info(
        "feast materialize_incremental %s -> %s", start_date.date(), end_date.date()
    )
    return dg.MaterializeResult(
        metadata={
            "start_date": dg.MetadataValue.text(start_date.date().isoformat()),
            "end_date": dg.MetadataValue.text(end_date.date().isoformat()),
            "lookback_days": dg.MetadataValue.int(lookback),
        }
    )
