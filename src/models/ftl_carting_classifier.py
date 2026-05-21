"""FTL vs Carting decision framework.

For corridors where both route types occur, this module compares their
delivery time and breach rate, then trains a classifier that recommends
the better choice given corridor + temporal features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report

from src.utils.config import RANDOM_STATE
from src.utils.helpers import get_logger

log = get_logger("models.ftl_carting")


def corridor_route_comparison(trip_df: pd.DataFrame, min_trips_per_type: int = 5) -> pd.DataFrame:
    """For every corridor that has both FTL and Carting trips, compute
    side-by-side aggregates."""
    g = trip_df.groupby(["source_center", "destination_center", "route_type"])
    stats = g.agg(
        n=("trip_uuid", "size"),
        median_time=("actual_time", "median"),
        mean_time=("actual_time", "mean"),
        breach_rate=("is_breach", "mean"),
        median_delay_ratio=("delay_ratio", "median"),
    ).reset_index()
    piv = stats.pivot_table(index=["source_center", "destination_center"],
                              columns="route_type",
                              values=["n", "median_time", "mean_time", "breach_rate",
                                       "median_delay_ratio"])
    piv.columns = [f"{a}_{b}" for a, b in piv.columns]
    piv = piv.reset_index()
    both = piv.dropna(subset=["n_FTL", "n_Carting"])
    both = both[(both["n_FTL"] >= min_trips_per_type) & (both["n_Carting"] >= min_trips_per_type)]
    if both.empty:
        return both
    both["time_savings_ftl"] = both["median_time_Carting"] - both["median_time_FTL"]
    both["breach_diff_ftl_minus_carting"] = both["breach_rate_FTL"] - both["breach_rate_Carting"]
    # Recommended = the route type with lower median time
    both["recommended"] = np.where(both["median_time_FTL"] <= both["median_time_Carting"],
                                     "FTL", "Carting")
    return both.reset_index(drop=True)


def label_each_trip(trip_df: pd.DataFrame, comparison: pd.DataFrame) -> pd.DataFrame:
    """Attach the recommended route type to each trip via corridor join.

    Trips on corridors that don't appear in the comparison table are dropped
    (we don't have evidence to recommend on them).
    """
    if comparison.empty:
        return pd.DataFrame()
    merged = trip_df.merge(
        comparison[["source_center", "destination_center", "recommended"]],
        on=["source_center", "destination_center"],
        how="inner",
    )
    return merged


def train_classifier(df: pd.DataFrame, feature_cols: list[str]) -> tuple[xgb.XGBClassifier, dict]:
    X = df[feature_cols].copy()
    y = (df["recommended"] == "FTL").astype(int)
    # chronological split if time available
    if "trip_creation_time" in df.columns:
        order = df["trip_creation_time"].argsort()
        n_test = int(round(0.2 * len(df)))
        train_idx = df.index[order][:-n_test]
        test_idx = df.index[order][-n_test:]
    else:
        from sklearn.model_selection import train_test_split
        train_idx, test_idx = train_test_split(df.index, test_size=0.2,
                                                  random_state=RANDOM_STATE, stratify=y)
    X_train, X_test = X.loc[train_idx], X.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    clf = xgb.XGBClassifier(
        n_estimators=400, max_depth=6, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9,
        random_state=RANDOM_STATE, eval_metric="logloss",
        enable_categorical=True,
    )
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    report = {
        "accuracy": float(accuracy_score(y_test, pred)),
        "report": classification_report(y_test, pred, output_dict=True),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    return clf, report
