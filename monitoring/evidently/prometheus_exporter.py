"""Expose drift and RMSLE gauges for Prometheus scraping.

Reads the latest report written by ``drift_report.py``
(``data/monitoring/drift_report.json`` by default, override with
``DRIFT_REPORT_PATH``) and mirrors its fields into gauges. The file is
rewritten atomically-ish by the report script; a missing or corrupt file
keeps the last known gauge values rather than crashing the exporter.
"""

import json
import logging
import os
import signal
import sys
import time
from pathlib import Path

from prometheus_client import Gauge, start_http_server

log = logging.getLogger("favorita_exporter")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

DATASET_DRIFT_SCORE = Gauge(
    "favorita_dataset_drift_score",
    "Share of drifted features from latest Evidently evaluation",
)
DRIFTED_FEATURES_COUNT = Gauge(
    "favorita_drifted_features_count",
    "Number of drifted features detected by Evidently",
)
TRAILING_RMSLE = Gauge(
    "favorita_trailing_rmsle",
    "Trailing evaluation RMSLE when delayed ground truth is available",
)
REPORT_FRESHNESS = Gauge(
    "favorita_drift_report_age_seconds",
    "Age of the drift report file in seconds (staleness signal)",
)

POLL_SECONDS = 15
DEFAULT_REPORT_PATH = Path(
    os.getenv("DRIFT_REPORT_PATH", "data/monitoring/drift_report.json")
)


def _apply_report(path: Path) -> bool:
    """Load the report JSON and update gauges. Returns True on success."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("cannot read drift report %s: %s", path, exc)
        return False

    try:
        DATASET_DRIFT_SCORE.set(float(report["dataset_drift_score"]))
        DRIFTED_FEATURES_COUNT.set(int(report["drifted_features_count"]))
        # trailing_rmsle is null for windows without ground truth — keep the
        # last real value instead of publishing NaN.
        rmsle = report.get("trailing_rmsle")
        if rmsle is not None:
            TRAILING_RMSLE.set(float(rmsle))
        REPORT_FRESHNESS.set(time.time() - path.stat().st_mtime)
        log.info(
            "report applied: drift_score=%.3f drifted=%s rmsle=%s",
            report["dataset_drift_score"],
            report["drifted_features_count"],
            rmsle,
        )
        return True
    except (KeyError, TypeError, ValueError) as exc:
        log.warning("drift report %s has unexpected shape: %s", path, exc)
        return False


def main() -> None:
    port = int(os.getenv("EVIDENTLY_EXPORTER_PORT", "8001"))
    start_http_server(port)
    log.info("serving metrics on :%d, watching %s", port, DEFAULT_REPORT_PATH)

    def _handle_signal(_signum: int, _frame: object) -> None:
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    last_mtime: float | None = None
    while True:
        try:
            mtime = DEFAULT_REPORT_PATH.stat().st_mtime
            if mtime != last_mtime:
                if _apply_report(DEFAULT_REPORT_PATH):
                    last_mtime = mtime
        except FileNotFoundError:
            # No report yet — gauges stay at their initial values.
            pass
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
