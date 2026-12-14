"""Five-model arena: fit/predict wrappers returning (val_pred, artifact).

Artifacts are the fitted estimator (or a small wrapper for the seasonal-naive
baseline). MLflow logging happens in the Dagster asset layer, not here.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

MODEL_FAMILIES = ("seasonal_naive", "ridge", "lightgbm", "xgboost", "catboost")

# categorical columns the GBDTs can consume natively
_CAT_COLS = ("store_type", "holiday_type")


def _Xy_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    from orchestrator.training_lib.dataset import split_xy

    return split_xy(df)


# ------------------------------------------------------------- seasonal naive


def seasonal_naive_fit_predict(
    train: pd.DataFrame, val: pd.DataFrame
) -> tuple[np.ndarray, dict[str, Any]]:
    """Predict the average of lag_7 and lag_28 — the classic retail heuristic."""
    cols = [c for c in ("sales_lag_7d", "sales_lag_28d") if c in val.columns]
    if not cols:
        cols = [c for c in val.columns if c.startswith("sales_lag")][:1]
    pred = val[cols].mean(axis=1).fillna(0.0).to_numpy()
    return np.clip(pred, 0, None), {"kind": "heuristic", "cols": cols}


# --------------------------------------------------------------------- ridge


def _sklearn_pipeline(model: Any):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder

    cat = [c for c in _CAT_COLS]
    num = [c for c in _NUMERIC_HINT if c not in cat]
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("oh", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("pre", pre), ("model", model)])


# numeric feature columns are discovered per-frame (dataset.feature_columns
# minus categoricals) — resolved inside fit_predict below.
_NUMERIC_HINT: list[str] = []


def _numeric_cols(X: pd.DataFrame) -> list[str]:
    return [
        c
        for c in X.columns
        if c not in _CAT_COLS and pd.api.types.is_numeric_dtype(X[c])
    ]


def _fit_sklearn(
    train: pd.DataFrame, val: pd.DataFrame, model: Any
) -> tuple[np.ndarray, Any]:
    global _NUMERIC_HINT
    Xtr, ytr = _Xy_split(train)
    Xva, _ = _Xy_split(val)
    _NUMERIC_HINT = _numeric_cols(Xtr)
    pipe = _sklearn_pipeline(model)
    pipe.fit(Xtr, ytr)
    return np.clip(pipe.predict(Xva), 0, None), pipe


def ridge_fit_predict(
    train: pd.DataFrame, val: pd.DataFrame
) -> tuple[np.ndarray, Any]:
    from sklearn.linear_model import Ridge

    return _fit_sklearn(train, val, Ridge(alpha=1.0))


# -------------------------------------------------------------------- lightgbm


def _lgbm_data(X: pd.DataFrame):
    cat_idx = [X.columns.get_loc(c) for c in _CAT_COLS if c in X.columns]
    for c in _CAT_COLS:
        if c in X.columns:
            X[c] = X[c].astype("category")
    return cat_idx


def _fit_lgbm_family(train, val, ctor, kwargs):
    import lightgbm as lgb

    Xtr, ytr = _Xy_split(train)
    Xva, _ = _Xy_split(val)
    cat_idx = _lgbm_data(Xtr)
    _lgbm_data(Xva)
    model = ctor(**kwargs)
    model.fit(
        Xtr,
        ytr,
        categorical_feature=cat_idx or "auto",
        eval_set=[(Xva, val["sales"])],
    )
    return np.clip(model.predict(Xva), 0, None), model


def lightgbm_fit_predict(train, val):
    def ctor(**kw):
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=300, learning_rate=0.05, num_leaves=63,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1, verbose=-1, **kw
        )

    return _fit_lgbm_family(train, val, ctor, {})


# -------------------------------------------------------------------- xgboost


def _fit_xgb(train, val):
    import xgboost as xgb

    Xtr, ytr = _Xy_split(train)
    Xva, _ = _Xy_split(val)
    for c in _CAT_COLS:
        if c in Xtr.columns:
            Xtr[c] = Xtr[c].astype("category")
            Xva[c] = Xva[c].astype("category")
    model = xgb.XGBRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=8,
        subsample=0.8, colsample_bytree=0.8, tree_method="hist",
        enable_categorical=True, n_jobs=-1, eval_metric="rmse",
    )
    model.fit(Xtr, ytr, eval_set=[(Xva, val["sales"])], verbose=False)
    return np.clip(model.predict(Xva), 0, None), model


def xgboost_fit_predict(train, val):
    return _fit_xgb(train, val)


# -------------------------------------------------------------------- catboost


def _fit_catboost(train, val):
    from catboost import CatBoostRegressor

    Xtr, ytr = _Xy_split(train)
    Xva, _ = _Xy_split(val)
    cat_idx = [Xtr.columns.get_loc(c) for c in _CAT_COLS if c in Xtr.columns]
    model = CatBoostRegressor(
        iterations=300, learning_rate=0.05, depth=8,
        loss_function="RMSE", verbose=0, thread_count=-1,
        cat_features=cat_idx or None,
    )
    model.fit(Xtr, ytr, eval_set=(Xva, val["sales"]), verbose=0)
    return np.clip(model.predict(Xva), 0, None), model


def catboost_fit_predict(train, val):
    return _fit_catboost(train, val)


# ------------------------------------------------------------------ registry

FITTERS: dict[str, Callable[[pd.DataFrame, pd.DataFrame], tuple[np.ndarray, Any]]] = {
    "seasonal_naive": seasonal_naive_fit_predict,
    "ridge": ridge_fit_predict,
    "lightgbm": lightgbm_fit_predict,
    "xgboost": xgboost_fit_predict,
    "catboost": catboost_fit_predict,
}


def fit_predict(family: str, train: pd.DataFrame, val: pd.DataFrame):
    if family not in FITTERS:
        raise ValueError(f"unknown model family: {family}")
    return FITTERS[family](train, val)
