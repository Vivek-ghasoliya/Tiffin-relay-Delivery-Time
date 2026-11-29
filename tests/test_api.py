from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def _sample_payload(**overrides) -> dict:
  payload = {
      "distance_km": 10.5,
      "tiffins": 25,
      "handovers": 3,
      "wait_at_station_min": 8.0,
      "rider_age": 30,
      "temp_c": 28.5,
      "transport": "scooter",
      "route_zone": "Central",
  }
  payload.update(overrides)
  return payload


def test_health_returns_ok_and_champion_metadata():
  response = client.get("/health")
  assert response.status_code == 200
  data = response.json()
  assert data["status"] == "ok"
  assert data["model_name"] == "mp253-tiffin-delivery"
  assert data["model_alias"] == "champion"


def test_predict_returns_positive_float():
  response = client.post("/predict", json=_sample_payload())
  assert response.status_code == 200
  data = response.json()
  assert isinstance(data["predicted_delivery_min"], float)
  assert data["predicted_delivery_min"] > 0.0
  assert data["model_alias"] == "champion"


def test_predict_rejects_distance_above_35():
  response = client.post("/predict", json=_sample_payload(distance_km=35.1))
  assert response.status_code == 422


def test_predict_rejects_negative_wait_at_station():
  response = client.post(
      "/predict", json=_sample_payload(wait_at_station_min=-1.0)
  )
  assert response.status_code == 422


def test_predict_rejects_missing_required_field():
  payload = _sample_payload()
  del payload["route_zone"]
  response = client.post("/predict", json=payload)
  assert response.status_code == 422


def test_model_state_falls_back_to_joblib(monkeypatch):
  from app import main

  def _fail_load(_uri):
    raise RuntimeError("artifact directory missing")

  monkeypatch.setattr(main.mlflow.sklearn, "load_model", _fail_load)
  fresh_state = main._ModelState()
  model, model_name, model_source = fresh_state.load()
  assert model is not None
  assert model_name == "mp253-tiffin-delivery"
  assert model_source.replace("\\", "/") == "models/model.joblib"
