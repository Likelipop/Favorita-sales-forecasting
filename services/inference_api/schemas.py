"""Request/response schemas for the forecasting API."""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

MAX_BATCH_SIZE = 500


class PredictEntity(BaseModel):
    """One series to forecast: a store, a product family, a target date."""

    store_nbr: int
    family: str
    forecast_date: date


class PredictRequest(BaseModel):
    predictions: list[PredictEntity] = Field(
        ..., min_length=1, max_length=MAX_BATCH_SIZE
    )


class PredictionResult(BaseModel):
    store_nbr: int
    family: str
    forecast_date: date
    sales_predicted: float | None = None
    features_source: Literal["gold", "live"] | None = None
    error: str | None = None


class PredictResponse(BaseModel):
    model_version: str | None
    model_family: str | None
    predictions: list[PredictionResult]


class ModelInfoResponse(BaseModel):
    model_name: str
    champion_version: str | None
    model_family: str | None
    val_rmsle: float | None
    source_run_id: str | None
    tracking_uri: str
    loaded_uri: str | None
