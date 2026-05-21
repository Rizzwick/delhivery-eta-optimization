"""LightGBM baseline ETA regressor."""
from __future__ import annotations

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from src.utils.config import LGBM_PARAMS, OUT_MODELS
from src.utils.helpers import get_logger
from src.models.evaluation import metric_table

log = get_logger("models.baseline")


def time_split(df: pd.DataFrame, time_col: str = "trip_creation_time",
                test_fraction: float = 0.2) -> tuple[pd.Index, pd.Index]:
    """Chronological split: last `test_fraction` of rows by time are test."""
    order = df[time_col].argsort()
    n = len(df)
    n_test = max(1, int(round(n * test_fraction)))
    idx = df.index[order]
    return idx[:-n_test], idx[-n_test:]


def fit_lightgbm(X_train: pd.DataFrame, y_train: pd.Series,
                  X_val: pd.DataFrame | None = None,
                  y_val: pd.Series | None = None,
                  **kwargs) -> lgb.LGBMRegressor:
    params = {**LGBM_PARAMS, **kwargs}
    model = lgb.LGBMRegressor(**params)
    cat_cols = [c for c in X_train.columns if str(X_train[c].dtype) == "category"]
    fit_kwargs = dict(categorical_feature=cat_cols if cat_cols else "auto")
    if X_val is not None:
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["callbacks"] = [lgb.early_stopping(50, verbose=False),
                                    lgb.log_evaluation(0)]
    model.fit(X_train, y_train, **fit_kwargs)
    return model


def evaluate(model: lgb.LGBMRegressor, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    preds = model.predict(X_test)
    return metric_table(y_test.values, preds)


def save_model(model, path) -> None:
    joblib.dump(model, path)
    log.info(f"Saved model to {path}")
