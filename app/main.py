from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any

from fastapi import FastAPI
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from pydantic import BaseModel, Field

from src.mp253.clean import FEATURE_COLS, load_params

MODEL_ALIAS = "champion"
FALLBACK_MODEL_PATH = Path("models/model.joblib")
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"


class JsonFormatter(logging.Formatter):
  """Format log records as single-line JSON for stdout ingestion."""

  def format(self, record: logging.LogRecord) -> str:
    payload: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": record.levelname,
        "logger": record.name,
        "message": record.getMessage(),
    }
    extra_fields = getattr(record, "extra_fields", None)
    if isinstance(extra_fields, dict):
      payload.update(extra_fields)
    return json.dumps(payload)


def _configure_logger() -> logging.Logger:
  log = logging.getLogger("mp253.api")
  log.setLevel(logging.INFO)
  log.propagate = False
  if not log.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    log.addHandler(handler)
  return log


logger = _configure_logger()


class PredictionRequest(BaseModel):
  """Validated trip input features matching PROBLEM.md section 5 rules."""

  distance_km: float = Field(
      ..., le=35.0, description="Trip distance in km (must be <= 35)"
  )
  tiffins: int = Field(..., description="Number of tiffins in the batch")
  handovers: int = Field(..., description="Number of relay handovers")
  wait_at_station_min: float = Field(
      ..., ge=0.0, description="Station wait time in minutes (must be >= 0)"
  )
  rider_age: int = Field(..., description="Age of the main courier in years")
  temp_c: float = Field(..., description="Ambient temperature at noon (deg C)")
  transport: str = Field(
      ..., description="Primary transport mode (bicycle, local_train, scooter)"
  )
  route_zone: str = Field(
      ..., description="City route zone (Central, Suburb, Old City)"
  )


class HealthResponse(BaseModel):
  status: str
  model_name: str
  model_alias: str
  model_source: str


class PredictionResponse(BaseModel):
  predicted_delivery_min: float
  model_name: str
  model_alias: str


class _ModelState:
  """Caches loaded model and metadata across requests."""

  def __init__(self) -> None:
    self.model: Any = None
    self.model_name: str = "mp253-tiffin-delivery"
    self.model_source: str = ""

  def load(self) -> tuple[Any, str, str]:
    if self.model is not None:
      return self.model, self.model_name, self.model_source

    params = load_params("params.yaml")
    self.model_name = params.get("model", {}).get(
        "name", "mp253-tiffin-delivery"
    )
    model_uri = f"models:/{self.model_name}@{MODEL_ALIAS}"

    try:
      mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
      self.model = mlflow.sklearn.load_model(model_uri)
      self.model_source = model_uri
    except Exception as exc:
      logger.warning(
          "MLflow champion load failed; falling back to local joblib",
          extra={"extra_fields": {"error": str(exc), "fallback": str(FALLBACK_MODEL_PATH)}},
      )
      self.model = joblib.load(FALLBACK_MODEL_PATH)
      self.model_source = str(FALLBACK_MODEL_PATH)

    return self.model, self.model_name, self.model_source


_state = _ModelState()

app = FastAPI(
    title="MP253 Tiffin Relay Delivery Time API",
    description="Predicts tiffin relay delivery duration in minutes for Surat.",
    version="1.0.0",
)


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
  """Return service health and active champion model metadata."""
  _, model_name, model_source = _state.load()
  return HealthResponse(
      status="ok",
      model_name=model_name,
      model_alias=MODEL_ALIAS,
      model_source=model_source,
  )


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
  """Predict total delivery time in minutes for a single tiffin relay trip."""
  start = time.perf_counter()
  model, model_name, model_source = _state.load()

  row = pd.DataFrame([payload.model_dump()])[FEATURE_COLS]
  prediction = float(model.predict(row)[0])
  latency_ms = round((time.perf_counter() - start) * 1000.0, 2)

  logger.info(
      "prediction_served",
      extra={
          "extra_fields": {
              "event": "prediction",
              "endpoint": "/predict",
              "model_name": model_name,
              "model_alias": MODEL_ALIAS,
              "model_source": model_source,
              "predicted_delivery_min": round(prediction, 4),
              "latency_ms": latency_ms,
          }
      },
  )

  return PredictionResponse(
      predicted_delivery_min=round(prediction, 4),
      model_name=model_name,
      model_alias=MODEL_ALIAS,
  )
