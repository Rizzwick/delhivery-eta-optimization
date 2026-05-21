"""Common regression metrics for ETA models."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def within_pct(y_true, y_pred, pct: float = 0.15) -> float:
    """% of predictions within `pct` of the actual value."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true > 0
    if not mask.any():
        return float("nan")
    err = np.abs(y_pred[mask] - y_true[mask]) / y_true[mask]
    return float((err < pct).mean())


def metric_table(y_true, y_pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
        "within_15pct": within_pct(y_true, y_pred, 0.15),
        "within_25pct": within_pct(y_true, y_pred, 0.25),
    }


def comparison_table(baseline: dict, enhanced: dict) -> pd.DataFrame:
    rows = []
    for k in baseline:
        b = baseline[k]
        e = enhanced.get(k)
        if e is None:
            continue
        if k in ("MAE", "RMSE"):
            delta_pct = (b - e) / b * 100 if b else float("nan")
        else:
            delta_pct = (e - b) / b * 100 if b else float("nan")
        rows.append({"metric": k, "baseline": b, "graph_enhanced": e, "delta_pct": delta_pct})
    return pd.DataFrame(rows)
