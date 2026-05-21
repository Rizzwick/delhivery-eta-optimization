"""Train just the baseline LightGBM model from cached processed data."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from src.utils.config import TRIP_LEVEL_FILE, OUT_MODELS, OUT_BENCH, TEST_FRACTION
from src.utils.helpers import get_logger, timed
from src.data.feature_engineering import build_feature_matrix
from src.models.baseline import time_split, fit_lightgbm, evaluate, save_model

log = get_logger("train_baseline")


def main() -> None:
    trips = pd.read_parquet(TRIP_LEVEL_FILE)
    train_idx, test_idx = time_split(trips, "trip_creation_time", TEST_FRACTION)
    X_train, y_train = build_feature_matrix(trips.loc[train_idx])
    X_test, y_test = build_feature_matrix(trips.loc[test_idx])
    n_val = int(0.1 * len(X_train))
    with timed("baseline fit"):
        model = fit_lightgbm(X_train.iloc[:-n_val], y_train.iloc[:-n_val],
                              X_train.iloc[-n_val:], y_train.iloc[-n_val:])
    metrics = evaluate(model, X_test, y_test)
    log.info(f"Baseline metrics: {metrics}")
    save_model(model, OUT_MODELS / "baseline_lgbm.joblib")
    pd.DataFrame([metrics]).to_csv(OUT_BENCH / "baseline_metrics.csv", index=False)


if __name__ == "__main__":
    main()
