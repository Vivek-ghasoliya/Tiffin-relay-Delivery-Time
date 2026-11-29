import numpy as np
import pandas as pd

from src.mp253.monitor import (
    compute_all_psi,
    compute_psi,
    decide_promotion,
    evaluate_mae_by_group,
    split_later_chronologically,
)


def test_compute_psi_identical_distributions_near_zero():
  rng = np.random.default_rng(42)
  baseline = pd.Series(rng.normal(loc=10.0, scale=2.0, size=200))
  psi = compute_psi(baseline, baseline, bins=10)
  assert np.isclose(psi, 0.0, atol=1e-6)


def test_compute_all_psi_identifies_most_drifted_feature():
  rng = np.random.default_rng(7)
  n = 150
  train_df = pd.DataFrame({
      "distance_km": rng.uniform(1.0, 15.0, size=n),
      "tiffins": rng.integers(5, 50, size=n),
      "handovers": rng.integers(1, 5, size=n),
      "wait_at_station_min": rng.uniform(0.0, 20.0, size=n),
      "rider_age": rng.integers(20, 55, size=n),
      "temp_c": rng.uniform(15.0, 40.0, size=n),
  })
  later_df = train_df.copy()
  later_df["distance_km"] = later_df["distance_km"] + 20.0

  psi_scores, most_drifted = compute_all_psi(train_df, later_df)
  assert most_drifted == "distance_km"
  assert psi_scores["distance_km"] > 1.0
  assert psi_scores["temp_c"] < 0.05


def test_evaluate_mae_by_group_finds_worst_served_zone():
  class DummyModel:

    def predict(self, X: pd.DataFrame) -> np.ndarray:
      return np.full(len(X), 40.0)

  df = pd.DataFrame({
      "distance_km": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
      "tiffins": [10, 15, 20, 25, 30, 35],
      "handovers": [1, 2, 3, 2, 3, 4],
      "wait_at_station_min": [5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
      "rider_age": [25, 28, 30, 35, 38, 40],
      "temp_c": [28.0, 29.0, 30.0, 31.0, 32.0, 33.0],
      "transport": ["scooter"] * 6,
      "route_zone": ["Central", "Central", "Suburb", "Suburb", "Old City", "Old City"],
      "delivery_min": [41.0, 39.0, 42.0, 38.0, 60.0, 62.0],
  })

  mae_by_group, worst_group = evaluate_mae_by_group(DummyModel(), df)
  assert np.isclose(mae_by_group["Central"], 1.0)
  assert np.isclose(mae_by_group["Suburb"], 2.0)
  assert np.isclose(mae_by_group["Old City"], 21.0)
  assert worst_group == "Old City"


def test_decide_promotion_enforces_eight_percent_rule():
  assert decide_promotion(mae_v1=10.0, mae_v2=9.2) == "promote"
  assert decide_promotion(mae_v1=10.0, mae_v2=8.5) == "promote"
  assert decide_promotion(mae_v1=10.0, mae_v2=9.5) == "keep"


def test_split_later_chronologically_preserves_order():
  df = pd.DataFrame({
      "date": ["2026-08-10", "2026-07-01", "2026-07-15", "2026-08-25", "2026-07-20",
               "2026-08-01", "2026-07-05", "2026-08-15", "2026-07-10", "2026-08-30"],
      "val": list(range(10)),
  })
  first_70, last_30 = split_later_chronologically(df, train_fraction=0.7)
  assert len(first_70) == 7
  assert len(last_30) == 3
  assert first_70["date"].max() <= last_30["date"].min()
