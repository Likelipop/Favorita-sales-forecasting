"""FastAPI app exposing /health, /metrics, /model-info, and /predict.

/predict assembles features via ``feature_builder`` (gold row when the
date is materialized, live recomputation from silver otherwise) and calls
the MLflow ``@champion`` pyfunc, which carries its own feature contract.
"""

import time

from fastapi import FastAPI, HTTPException, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    Counter,
    Histogram,
    generate_latest,
)

from .feature_builder import build_features
from .model_loader import ChampionModel
from .schemas import (
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    PredictionResult,
)

app = FastAPI(title="Favorita Sales Forecasting Inference API", version="0.2.0")

PREDICTIONS_TOTAL = Counter(
    "predictions_total", "Prediction requests", ["status"]
)
PREDICT_LATENCY = Histogram(
    "predict_latency_seconds", "End-to-end /predict latency"
)

# lazy singleton — first /predict or /model-info call resolves the champion
_champion: ChampionModel | None = None


def _get_champion() -> ChampionModel:
    global _champion
    if _champion is None:
        _champion = ChampionModel()
    return _champion


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness/readiness endpoint for container healthchecks."""
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Response:
    """Prometheus metrics endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    """Champion model metadata (version, family, val RMSLE)."""
    try:
        return ModelInfoResponse(**_get_champion().info())
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"champion unavailable: {exc}")


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    """Forecast sales for a batch of (store, family, date) entities."""
    start = time.perf_counter()
    try:
        champion = _get_champion()
        info = champion.info()
        feature_df, sources = build_features(request.predictions)

        # the wrapper selects the columns it needs; extra columns are fine
        preds = champion.predict(feature_df)
        preds = [float(p) for p in preds]
    except Exception as exc:
        PREDICTIONS_TOTAL.labels(status="error").inc()
        raise HTTPException(status_code=500, detail=f"predict failed: {exc}")

    PREDICT_LATENCY.observe(time.perf_counter() - start)
    PREDICTIONS_TOTAL.labels(status="ok").inc(len(preds))

    # per-request results; rows whose features could not be assembled get
    # an error entry instead of failing the whole batch
    results = []
    for entity, pred, source in zip(request.predictions, preds, sources):
        is_nan = pred != pred  # NaN check without importing math
        results.append(
            PredictionResult(
                store_nbr=entity.store_nbr,
                family=entity.family,
                forecast_date=entity.forecast_date,
                sales_predicted=None if is_nan else max(pred, 0.0),
                features_source=source,
                error="features unavailable" if is_nan else None,
            )
        )

    return PredictResponse(
        model_version=info.get("champion_version"),
        model_family=info.get("model_family"),
        predictions=results,
    )
