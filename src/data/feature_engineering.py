"""Trip-level feature engineering for the ETA models.

The most important rule here is **no leakage**: any feature that summarises
historical behaviour of a corridor or hub must be computed using only past
data relative to the trip in question.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.utils.config import TIME_BIN_EDGES, TIME_BIN_LABELS
from src.utils.helpers import get_logger

log = get_logger("data.fe")


def add_time_features(df: pd.DataFrame, time_col: str = "trip_creation_time") -> pd.DataFrame:
    df = df.copy()
    t = df[time_col]
    h = t.dt.hour.fillna(0)
    dow = t.dt.dayofweek.fillna(0)
    df["hour_of_day"] = h
    df["day_of_week"] = dow
    df["is_weekend"] = (dow >= 5).astype(int)
    df["hour_sin"] = np.sin(2 * np.pi * h / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * h / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)
    df["time_bin"] = pd.cut(h, bins=TIME_BIN_EDGES, labels=TIME_BIN_LABELS,
                              right=False, include_lowest=True).astype(str)
    return df


def _expanding_mean_past(values: pd.Series) -> pd.Series:
    """Causal expanding mean: at row i, mean of values[0..i-1]."""
    csum = values.cumsum().shift(1)
    n = pd.Series(np.arange(len(values)), index=values.index)
    return csum / n.replace(0, np.nan)


def add_historical_features(
    df: pd.DataFrame,
    time_col: str = "trip_creation_time",
    delay_col: str = "delay_ratio",
) -> pd.DataFrame:
    """Add leakage-safe historical aggregates per corridor and per source hub.

    For each trip, we compute the expanding-mean of past delay ratios on the
    same corridor (source_center -> destination_center) and at the source hub.
    Rows are sorted by trip_creation_time first.
    """
    df = df.sort_values(time_col).reset_index(drop=True).copy()

    df["corridor_hist_delay"] = (
        df.groupby(["source_center", "destination_center"])[delay_col]
        .transform(_expanding_mean_past)
    )
    df["source_hub_hist_delay"] = (
        df.groupby("source_center")[delay_col].transform(_expanding_mean_past)
    )
    df["dest_hub_hist_delay"] = (
        df.groupby("destination_center")[delay_col].transform(_expanding_mean_past)
    )

    # Global fallback for cold-start rows
    global_mean = df[delay_col].expanding().mean().shift(1).bfill().fillna(1.0)
    for c in ["corridor_hist_delay", "source_hub_hist_delay", "dest_hub_hist_delay"]:
        df[c] = df[c].fillna(global_mean)

    # 7-day rolling volume at the source hub (causal)
    if time_col in df.columns:
        df["_one"] = 1
        df = df.sort_values(time_col).set_index(time_col)
        roll = (
            df.groupby("source_center", group_keys=False)["_one"]
              .rolling("7D", closed="left").sum()
        )
        df["source_hub_volume_7d"] = roll.reset_index(level=0, drop=True).fillna(0).astype(int)
        df = df.reset_index()
        df.drop(columns=["_one"], inplace=True)

    return df


def build_feature_matrix(df: pd.DataFrame, *, include_graph: bool = False,
                         graph_feat_cols: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Return X, y ready for LightGBM."""
    base_features = [
        "osrm_time", "osrm_distance", "actual_distance_to_destination",
        "hour_of_day", "day_of_week", "is_weekend",
        "hour_sin", "hour_cos", "dow_sin", "dow_cos",
        "n_segments",
        "corridor_hist_delay", "source_hub_hist_delay", "dest_hub_hist_delay",
        "source_hub_volume_7d",
    ]
    cat_features = ["route_type", "time_bin", "source_state", "destination_state"]

    use = [c for c in base_features if c in df.columns]
    X = df[use].copy()
    for c in cat_features:
        if c in df.columns:
            X[c] = df[c].astype("category")

    if include_graph and graph_feat_cols:
        for c in graph_feat_cols:
            if c in df.columns:
                X[c] = df[c]

    y = df["actual_time"]
    return X, y
