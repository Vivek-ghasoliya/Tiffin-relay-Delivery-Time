# SCSE3040 MLOps Mini Project — Group G098 (MP253)

End-to-end reproducible MLOps pipeline for **MP253: Tiffin Relay Delivery Time Prediction (Surat)** built for the **Surat Dabba Relay Union**. Predicts total midday lunchbox relay duration (`delivery_min`) in minutes, evaluated using Mean Absolute Error (MAE).

- **Group ID:** G098
- **Problem ID:** MP253 (Tiffin Relay Delivery Time — Surat)
- **Batch:** 81
- **Active Members & Contributions:**
  - `S24CSEU2076` — **Vivek Ghasoliya**: Stages 1–3 (DVC setup, data audit & cleaning pipeline, MLflow v1 tracking/registry, FastAPI service, Pydantic validation, JSON logging, API tests, Dockerfile, GitHub Actions CI, Kubernetes manifests)
  - `S24CSEU2084` — **Akshay Choudhary**: Stage 4 (10-bin PSI drift monitoring, per-zone slice MAE audit, candidate v2 retraining & 8% promotion gate, holdout predictions, monitoring tests)
  - Full group roster is recorded in [GROUP.md](GROUP.md).

---

## Architecture & End-to-End Pipeline

```text
data/raw/*.csv (.dvc tracked)
   │
   ├─► src/mp253/find_data_issues.py   ──► reports/findings.yaml (data_issues)
   │
   ├─► src/mp253/clean.py              ──► Repairs Old City unit mixup (÷60),
   │                                       sentinel handovers (-1 → NaN), target typos (÷10)
   │
   ├─► src/mp253/train.py              ──► MLflow (sqlite:///mlflow.db) + models/model.joblib
   │                                       (SHA-256 data logging, Ridge / RF / GBR benchmark)
   │
   ├─► app/main.py (FastAPI)           ──► GET /health, POST /predict (Pydantic rules + JSON logs)
   │     ├── Dockerfile + .dockerignore    (mp253-api:1.0 on port 8000)
   │     ├── k8s/deployment.yaml & service.yaml (3 replicas, /health probes)
   │     └── .github/workflows/ci.yml      (pytest + Docker build on push/PR)
   │
   └─► src/mp253/monitor.py            ──► 10-bin PSI drift + route_zone MAE slices
                                           + temporal 70/30 v2 promotion gate (≥8% lower MAE)
                                           ──► predictions/holdout_predictions.csv
```

---

## Repository Layout

| Path | Purpose |
|---|---|
| `params.yaml` | Central configuration for data paths, cleaning rules, and model parameters |
| `src/mp253/find_data_issues.py` | Audits `train.csv` across all 7 anomaly classes |
| `src/mp253/clean.py` | Deterministic DataFrame cleaning driven by `params.yaml` |
| `src/mp253/train.py` | Trains v1 candidates, logs SHA-256 & MAE to `mlflow.db`, registers model |
| `src/mp253/monitor.py` | Computes 10-bin PSI, per-zone MAE, v1 vs v2 promotion gate, and holdout predictions |
| `app/main.py` | FastAPI inference server (`/health`, `/predict`) with Pydantic schema rules & JSON stdout logging |
| `tests/` | Unit, API (`TestClient`), and monitoring tests (`test_pipeline.py`, `test_api.py`, `test_monitoring.py`) |
| `Dockerfile` / `.dockerignore` | Slim Python 3.13 container image for `mp253-api:1.0` |
| `.github/workflows/ci.yml` | GitHub Actions workflow running `pytest` and Docker image build verification |
| `k8s/` | Kubernetes `Deployment` (`mp253-api`, 3 replicas) and `Service` (`mp253-svc`, port `80` → `8000`) |
| `reports/findings.yaml` | Completed audit, MLflow tracking, and monitoring report |
| `predictions/holdout_predictions.csv` | Final `@champion` predictions (`record_id,prediction`) for `holdout_features.csv` |

---

## Setup & Usage

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Pipeline & Monitoring
```bash
python -m src.mp253.find_data_issues
python -m src.mp253.train
python -m src.mp253.monitor
```

### 3. Run Automated Tests
```bash
python -m pytest -v
```

### 4. Serve the Prediction API
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
- `GET /health` returns `{"status": "ok", ...}` and champion model metadata.
- `POST /predict` accepts `distance_km`, `tiffins`, `handovers`, `wait_at_station_min`, `rider_age`, `temp_c`, `transport`, `route_zone` and enforces `distance_km <= 35.0` and `wait_at_station_min >= 0.0` via Pydantic (HTTP `422` on invalid input).

### 5. Docker & Kubernetes
```bash
docker build -t mp253-api:1.0 .
docker run -p 8000:8000 mp253-api:1.0
```
Kubernetes manifests in `k8s/deployment.yaml` and `k8s/service.yaml` deploy 3 replicas of `mp253-api:1.0` with readiness and liveness probes on `/health`.

---

## Key Findings Summary (`reports/findings.yaml`)

- **Data Quality Audit (`data/raw/train.csv`, 1,000 rows):**
  - `unit_mixup`: `wait_at_station_min` recorded in seconds instead of minutes for `route_zone == "Old City"` (`factor: 60`)
  - `sentinel_value`: `handovers == -1` in `34` rows (converted to `NaN` for pipeline median imputation)
  - `target_typos`: `10` rows with `delivery_min > 150.0` inflated `10x` (repaired via `÷ 10`)
  - Absent anomalies: `leaking_column`, `duplicate_rows`, `stuck_sensor`, `spelling_variants`
- **Experiment Tracking & Registry (`sqlite:///mlflow.db`):**
  - Experiment: `mp253_tiffin_relay` | Registered model: `mp253-tiffin-delivery`
  - v1 best run ID: `8c25221f5fb34cd5b11ccfbd2e65292b`
  - Promoted `@champion` version: `3`
- **Drift & Slice Monitoring (`train.csv` vs `later.csv`):**
  - Most drifted feature (10-bin PSI): `distance_km` (`5.232303`)
  - v1 MAE by `route_zone`: `Central` (`4.201199`), `Suburb` (`4.006688`), `Old City` (`19.835722` — worst-served group)
  - Temporal holdout check (last 30% of `later.csv` by date): `v1 MAE = 10.127739` vs `v2 MAE = 5.428564` → Decision: **`promote`** (exceeds the ≥8% improvement threshold)