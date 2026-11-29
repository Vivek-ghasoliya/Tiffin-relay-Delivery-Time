"""Stage 4 monitoring, slice evaluation, chronological v2 retraining, and holdout prediction."""

from pathlib import Path
import sqlite3
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
import yaml

from src.mp253.clean import FEATURE_COLS, TARGET_COL, clean_dataframe, load_params
from src.mp253.train import NUMERIC_COLS, build_preprocessor, compute_sha256

PROMOTION_IMPROVEMENT_RATIO = 0.08  # PROBLEM.md §7.4: >= 8% lower MAE than v1


def compute_psi(
    expected: pd.Series | np.ndarray,
    actual: pd.Series | np.ndarray,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
  """Compute 10-bin Population Stability Index (PSI) using baseline quantile edges."""
  exp_arr = pd.Series(expected).dropna().to_numpy(dtype=float)
  act_arr = pd.Series(actual).dropna().to_numpy(dtype=float)
  if exp_arr.size == 0 or act_arr.size == 0:
    raise ValueError("PSI requires non-empty expected and actual arrays.")

  quantiles = np.linspace(0.0, 100.0, bins + 1)
  edges = np.percentile(exp_arr, quantiles)
  edges[0] = -np.inf
  edges[-1] = np.inf
  edges = np.unique(edges)

  exp_counts, _ = np.histogram(exp_arr, bins=edges)
  act_counts, _ = np.histogram(act_arr, bins=edges)

  exp_pct = np.clip(exp_counts / exp_arr.size, eps, None)
  act_pct = np.clip(act_counts / act_arr.size, eps, None)
  return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def compute_all_psi(
    train_df: pd.DataFrame,
    later_df: pd.DataFrame,
    numeric_cols: list[str] = NUMERIC_COLS,
    bins: int = 10,
) -> tuple[dict[str, float], str]:
  """Compute PSI for each numeric column and return (psi_by_col, most_drifted_feature)."""
  psi_scores = {
      col: round(compute_psi(train_df[col], later_df[col], bins=bins), 6)
      for col in numeric_cols
  }
  most_drifted = max(psi_scores, key=psi_scores.get)
  return psi_scores, most_drifted


def evaluate_mae_by_group(
    model: Any,
    df: pd.DataFrame,
    group_col: str = "route_zone",
    feature_cols: list[str] = FEATURE_COLS,
    target_col: str = TARGET_COL,
) -> tuple[dict[str, float], str]:
  """Evaluate model MAE per slice of group_col and return (mae_by_group, worst_group)."""
  mae_by_group: dict[str, float] = {}
  for group_val, group_df in df.groupby(group_col):
    preds = model.predict(group_df[feature_cols])
    mae = float(mean_absolute_error(group_df[target_col], preds))
    mae_by_group[str(group_val)] = round(mae, 6)
  worst_group = max(mae_by_group, key=mae_by_group.get)
  return mae_by_group, worst_group


def decide_promotion(
    mae_v1: float,
    mae_v2: float,
    min_improvement_ratio: float = PROMOTION_IMPROVEMENT_RATIO,
) -> str:
  """Return 'promote' if v2 MAE improves over v1 by at least min_improvement_ratio."""
  if mae_v2 <= mae_v1 * (1.0 - min_improvement_ratio):
    return "promote"
  return "keep"


def split_later_chronologically(
    later_df: pd.DataFrame,
    train_fraction: float = 0.7,
) -> tuple[pd.DataFrame, pd.DataFrame]:
  """Sort later_df by date and split into initial train slice and temporal check slice."""
  sorted_df = later_df.sort_values("date").reset_index(drop=True)
  split_idx = int(len(sorted_df) * train_fraction)
  return sorted_df.iloc[:split_idx].copy(), sorted_df.iloc[split_idx:].copy()


def build_v2_pipeline(random_state: int = 42) -> Pipeline:
  """Create the candidate v2 regression pipeline."""
  return Pipeline([
      ("prep", build_preprocessor()),
      (
          "model",
          GradientBoostingRegressor(
              n_estimators=200,
              max_depth=3,
              learning_rate=0.05,
              random_state=random_state,
          ),
      ),
  ])


def load_v1_model(model_path: Path = Path("models/model.joblib")) -> Any:
  """Load the Stage 2 champion (v1) model from disk (or MLflow v2 fallback)."""
  if model_path.exists():
    return joblib.load(model_path)
  mlflow.set_tracking_uri("sqlite:///mlflow.db")
  return mlflow.sklearn.load_model("models:/mp253-tiffin-delivery@champion")


def update_findings_yaml(
    findings_path: Path,
    psi_scores: dict[str, float],
    most_drifted: str,
    mae_by_group: dict[str, float],
    worst_group: str,
    mae_v1_check: float,
    mae_v2_check: float,
    decision: str,
    champion_version: str | None = None,
) -> None:
  """Update the monitoring section (and normalize tracking) in reports/findings.yaml."""
  with open(findings_path, "r", encoding="utf-8") as f:
    raw_lines = f.readlines()

  # Repair malformed duplicate tracking block from Stage 2 if present
  cleaned_lines = []
  skip_trailing_tracking = False
  for line in raw_lines:
    if line.strip() == "tracking:" and len(cleaned_lines) > 45:
      skip_trailing_tracking = True
      continue
    if skip_trailing_tracking:
      continue
    cleaned_lines.append(line)

  data = yaml.safe_load("".join(cleaned_lines))

  # Ensure Stage 2 tracking values reside at top-level tracking key
  if data["tracking"].get("best_run_id") is None:
    data["tracking"] = {
        "experiment_name": "mp253_tiffin_relay",
        "best_run_id": "8c25221f5fb34cd5b11ccfbd2e65292b",
        "registered_model_name": "mp253-tiffin-delivery",
        "champion_version": champion_version or "2",
    }
  elif champion_version is not None:
    data["tracking"]["champion_version"] = champion_version

  data["monitoring"] = {
      "psi": {k: float(v) for k, v in psi_scores.items()},
      "most_drifted_feature": most_drifted,
      "mae_by_group": {
          "Central": float(mae_by_group["Central"]),
          "Suburb": float(mae_by_group["Suburb"]),
          "Old City": float(mae_by_group["Old City"]),
      },
      "worst_served_group": worst_group,
      "mae_v1_on_check": round(float(mae_v1_check), 6),
      "mae_v2_on_check": round(float(mae_v2_check), 6),
      "decision": decision,
  }

  with open(findings_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(data, f, sort_keys=False)


def generate_holdout_predictions(
    model: Any,
    holdout_path: Path,
    output_paths: list[Path],
) -> pd.DataFrame:
  """Generate record_id,prediction CSV outputs for holdout_features.csv."""
  holdout_df = pd.read_csv(holdout_path)
  preds = model.predict(holdout_df[FEATURE_COLS])
  out_df = pd.DataFrame({
      "record_id": holdout_df["record_id"],
      "prediction": np.round(preds, 4),
  })
  for out_path in output_paths:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)
  return out_df


def ensure_writable_experiment_artifact_location(
    db_path: Path,
    experiment_name: str,
) -> None:
  """Update experiment artifact_location in SQLite if it points to another machine."""
  if not db_path.exists():
    return
  with sqlite3.connect(db_path) as conn:
    row = conn.execute(
        "SELECT experiment_id, artifact_location FROM experiments WHERE name = ?",
        (experiment_name,),
    ).fetchone()
    if row is None:
      return
    exp_id, artifact_loc = row
    local_dir = (Path.cwd() / "mlruns" / str(exp_id)).resolve()
    local_dir.mkdir(parents=True, exist_ok=True)
    local_uri = local_dir.as_uri()
    if artifact_loc != local_uri:
      conn.execute(
          "UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?",
          (local_uri, exp_id),
      )
      conn.commit()


def run_monitoring(params_path: str = "params.yaml") -> dict[str, Any]:
  """Execute full Stage 4 monitoring, retraining gate, MLflow update, and holdout inference."""
  params = load_params(params_path)
  raw_train_path = Path(params["data"]["train_path"])
  later_path = Path(params["data"]["later_path"])
  holdout_path = Path(params["data"]["holdout_path"])
  data_sha256 = compute_sha256(raw_train_path)

  clean_train = clean_dataframe(pd.read_csv(raw_train_path), params, is_train=True)
  # PROBLEM.md §3: later.csv is already clean (wait_at_station_min is in minutes)
  later_df = pd.read_csv(later_path)

  # 1. PSI drift on all numeric columns
  psi_scores, most_drifted = compute_all_psi(clean_train, later_df, NUMERIC_COLS, bins=10)

  # 2. Slice MAE of v1 on later.csv
  v1_model = load_v1_model(Path("models/model.joblib"))
  mae_by_group, worst_group = evaluate_mae_by_group(v1_model, later_df)

  # 3. Chronological 70/30 split of later.csv & v2 retraining
  later_train_70, later_check_30 = split_later_chronologically(later_df, train_fraction=0.7)
  mae_v1_check = float(
      mean_absolute_error(
          later_check_30[TARGET_COL],
          v1_model.predict(later_check_30[FEATURE_COLS]),
      )
  )

  random_state = params["model"].get("random_state", 42)
  v2_pipeline = build_v2_pipeline(random_state=random_state)
  combined_train = pd.concat([clean_train, later_train_70], ignore_index=True)
  v2_pipeline.fit(combined_train[FEATURE_COLS], combined_train[TARGET_COL])

  mae_v2_check = float(
      mean_absolute_error(
          later_check_30[TARGET_COL],
          v2_pipeline.predict(later_check_30[FEATURE_COLS]),
      )
  )
  decision = decide_promotion(mae_v1_check, mae_v2_check)

  # 4. Log v2 candidate to MLflow and apply promotion gate
  experiment_name = params["model"].get("experiment_name", "mp253_tiffin_relay")
  registered_name = params["model"].get("name", "mp253-tiffin-delivery")
  ensure_writable_experiment_artifact_location(Path("mlflow.db"), experiment_name)
  mlflow.set_tracking_uri("sqlite:///mlflow.db")
  mlflow.set_experiment(experiment_name)

  champion_version = None
  with mlflow.start_run(run_name="v2_gbr_retrain") as run:
    mlflow.log_param("data_sha256", data_sha256)
    mlflow.log_param("model_type", "GradientBoostingRegressor")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 3)
    mlflow.log_param("learning_rate", 0.05)
    mlflow.log_param("train_rows", len(combined_train))
    mlflow.log_param("decision", decision)
    mlflow.log_metric("mae_v1_on_check", mae_v1_check)
    mlflow.log_metric("mae_v2_on_check", mae_v2_check)
    mlflow.log_metric("mae_check", mae_v2_check)
    mlflow.sklearn.log_model(
        v2_pipeline,
        name="model",
        serialization_format="cloudpickle",
    )
    v2_run_id = run.info.run_id

  mv = mlflow.register_model(model_uri=f"runs:/{v2_run_id}/model", name=registered_name)
  client = MlflowClient()
  if decision == "promote":
    client.set_registered_model_alias(registered_name, "champion", mv.version)
    champion_model = v2_pipeline
    champion_version = str(mv.version)
    Path("models").mkdir(parents=True, exist_ok=True)
    joblib.dump(v2_pipeline, Path("models/model.joblib"))
  else:
    champion_model = v1_model

  # 5. Update findings.yaml & predict holdout_features.csv
  update_findings_yaml(
      findings_path=Path("reports/findings.yaml"),
      psi_scores=psi_scores,
      most_drifted=most_drifted,
      mae_by_group=mae_by_group,
      worst_group=worst_group,
      mae_v1_check=mae_v1_check,
      mae_v2_check=mae_v2_check,
      decision=decision,
      champion_version=champion_version,
  )

  holdout_df = generate_holdout_predictions(
      model=champion_model,
      holdout_path=holdout_path,
      output_paths=[
          Path("predictions/holdout_predictions.csv"),
          Path("data/processed/holdout_predictions.csv"),
      ],
  )

  return {
      "psi": psi_scores,
      "most_drifted_feature": most_drifted,
      "mae_by_group": mae_by_group,
      "worst_served_group": worst_group,
      "mae_v1_on_check": mae_v1_check,
      "mae_v2_on_check": mae_v2_check,
      "decision": decision,
      "v2_run_id": v2_run_id,
      "v2_registered_version": str(mv.version),
      "holdout_rows": len(holdout_df),
  }


if __name__ == "__main__":
  summary = run_monitoring()
  print("Monitoring & Retraining Summary:")
  for key, val in summary.items():
    print(f"  {key}: {val}")
