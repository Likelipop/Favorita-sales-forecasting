"""Expose drift and RMSLE gauges for Prometheus scraping."""

import os
import signal
import sys
import time

from prometheus_client import Gauge, start_http_server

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


def main() -> None:
    """Start Prometheus HTTP server and keep process alive."""
    port = int(os.getenv("EVIDENTLY_EXPORTER_PORT", "8001"))
    start_http_server(port)

    def _handle_signal(_signum: int, _frame: object) -> None:
        sys.exit(0)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    while True:
        time.sleep(15)


if __name__ == "__main__":
    main()
