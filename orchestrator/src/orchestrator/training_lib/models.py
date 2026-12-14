"""Five-model arena: fit/predict wrappers returning (val_pred, artifact).

All fitters consume ``TrainingData`` (numpy float32 + ordinal cat codes)
rather than pandas — the pandas path peaked at ~3.9GB on the full baseline
and OOM-killed the constrained Docker VM. Categorical handling differs per
family: LightGBM gets true categorical indices; Ridge one-hot encodes them;
XGBoost/CatBoost receive ordinal codes as numeric features (CatBoost
rejects float cat columns on numpy input — documented tradeoff).

Artifacts are the fitted estimator (or a small wrapper for the seasonal-naive
baseline). MLflow logging happens in the Dagster asset layer, not here.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from orchestrator.training_lib.dataset import TrainingData

MODEL_FAMILIES = ("seasonal_naive", "ridge", "lightgbm", "xgboost", "catboost")
MODEL_THREADS = 1


def _x_all(td: TrainingData) -> np.ndarray:
    """(n, num+cat) float32 matrix — cat codes appended as float columns."""
    n_num = len(td.num_cols)
    n_cat = len(td.cat_cols)
    X = np.empty((len(td), n_num + n_cat), np.float32)
    if n_num:
        X[:, :n_num] = td.X_num
    if n_cat:
        X[:, n_num:] = td.X_cat.astype(np.float32)
    return X


def _cat_idx(td: TrainingData) -> list[int]:
    return list(range(len(td.num_cols), len(td.num_cols) + len(td.cat_cols)))


# ------------------------------------------------------------- seasonal naive


def seasonal_naive_fit_predict(
    train: TrainingData, val: TrainingData
) -> tuple[np.ndarray, dict[str, Any]]:
    """Predict the average of lag_7 and lag_28 — the classic retail heuristic."""
    idx = [
        val.num_cols.index(c)
        for c in ("sales_lag_7d", "sales_lag_28d")
        if c in val.num_cols
    ]
    if not idx:
        idx = [i for i, c in enumerate(val.num_cols) if c.startswith("sales_lag")][:1]
    pred = val.X_num[:, idx].mean(axis=1)
    pred = np.nan_to_num(pred, nan=0.0)
    return np.clip(pred, 0, None), {"kind": "heuristic", "cols": [val.num_cols[i] for i in idx]}


# --------------------------------------------------------------------- ridge


def ridge_fit_predict(
    train: TrainingData, val: TrainingData
) -> tuple[np.ndarray, Any]:
    """Ridge on the dense float32 matrix with ordinal cat codes.

    The one-hot/ColumnTransformer variant peaked at ~1.5GB (dense->CSR
    conversion of the numeric block) and OOM'd the container; sklearn's
    cholesky solver on float32 normal equations peaks at ~0.8GB. Tradeoff:
    ordinal-encoded cats are a weak linear signal — acceptable for a
    baseline; LightGBM carries the true-categorical model.
    """
    from sklearn.linear_model import Ridge

    Xtr = np.nan_to_num(_x_all(train), nan=0.0, copy=True)
    Xva = np.nan_to_num(_x_all(val), nan=0.0, copy=True)
    model = Ridge(alpha=1.0)
    model.fit(Xtr, train.y)
    return np.clip(model.predict(Xva), 0, None), model


# -------------------------------------------------------------------- lightgbm


def lightgbm_fit_predict(train: TrainingData, val: TrainingData):
    import lightgbm as lgb

    model = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, n_jobs=MODEL_THREADS,
        verbose=-1,
    )
    model.fit(
        _x_all(train), train.y,
        categorical_feature=_cat_idx(train) or "auto",
        eval_set=[(_x_all(val), val.y)],
    )
    return np.clip(model.predict(_x_all(val)), 0, None), model


# -------------------------------------------------------------------- xgboost


def xgboost_fit_predict(train: TrainingData, val: TrainingData):
    import xgboost as xgb

    model = xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=8,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        n_jobs=MODEL_THREADS, eval_metric="rmse",
    )
    model.fit(_x_all(train), train.y, eval_set=[(_x_all(val), val.y)], verbose=False)
    return np.clip(model.predict(_x_all(val)), 0, None), model


# -------------------------------------------------------------------- catboost


def catboost_fit_predict(train: TrainingData, val: TrainingData):
    from catboost import CatBoostRegressor

    # CatBoost rejects float cat columns on numpy input; ordinal codes are
    # passed as plain numeric features instead (documented degradation).
    model = CatBoostRegressor(
        iterations=300, learning_rate=0.05, depth=8,
        loss_function="RMSE", verbose=0, thread_count=MODEL_THREADS,
    )
    model.fit(_x_all(train), train.y, eval_set=(_x_all(val), val.y), verbose=0)
    return np.clip(model.predict(_x_all(val)), 0, None), model


# ------------------------------------------------------------------ registry

FITTERS: dict[str, Callable[[TrainingData, TrainingData], tuple[np.ndarray, Any]]] = {
    "seasonal_naive": seasonal_naive_fit_predict,
    "ridge": ridge_fit_predict,
    "lightgbm": lightgbm_fit_predict,
    "xgboost": xgboost_fit_predict,
    "catboost": catboost_fit_predict,
}


def fit_predict(family: str, train: TrainingData, val: TrainingData):
    if family not in FITTERS:
        raise ValueError(f"unknown model family: {family}")
    return FITTERS[family](train, val)
