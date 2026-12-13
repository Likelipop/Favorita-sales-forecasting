"""FastAPI app exposing /health, /model-info, and /predict."""

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

app = FastAPI(title="Favorita Sales Forecasting Inference API", version="0.1.0")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness/readiness endpoint for container healthchecks."""
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus metrics endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
