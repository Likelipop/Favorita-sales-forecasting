"""Pyfunc serving wrapper — the contract between training and inference.

The arena fits estimators on ``TrainingData``: a float32 matrix laid out as
``[num_cols..., cat_cols...]`` where categorical columns are ordinal codes
indexed into ``cat_levels`` (sorted unique strings, see
``dataset._cat_codes``). Raw flavor ``log_model`` artifacts do not carry
that layout, so ``/predict`` could not rebuild inputs. This wrapper
cloudpickles the estimator *together with* the column contract, so
``mlflow.pyfunc.load_model(...).predict(df)`` accepts a plain pandas
DataFrame with named columns and reproduces the exact training matrix.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel


class ForecastPyfunc(PythonModel):
    """Wrap a fitted estimator + feature contract for ``mlflow.pyfunc``.

    ``predict`` expects a DataFrame containing at least ``num_cols``
    (numeric) and ``cat_cols`` (string) — extra columns are ignored.
    Categorical strings are mapped through ``cat_levels``; unseen values
    get code ``len(levels)`` (one past the training range — tree models
    treat it as an ordinary split value, documented degradation vs a
    dedicated "unknown" bucket).
    """

    def __init__(
        self,
        estimator: Any,
        num_cols: list[str],
        cat_cols: list[str],
        cat_levels: list[list[str]],
    ) -> None:
        self.estimator = estimator
        self.num_cols = list(num_cols)
        self.cat_cols = list(cat_cols)
        self.cat_levels = [list(levels) for levels in cat_levels]
        # string -> ordinal code, built once at load
        self._cat_maps = [
            {value: i for i, value in enumerate(levels)}
            for levels in self.cat_levels
        ]

    def _encode(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        n_num = len(self.num_cols)
        n_cat = len(self.cat_cols)
        X = np.empty((n, n_num + n_cat), dtype=np.float32)

        for j, col in enumerate(self.num_cols):
            if col in df.columns:
                X[:, j] = pd.to_numeric(df[col], errors="coerce").to_numpy(
                    dtype=np.float32, na_value=np.nan
                )
            # missing column -> stays NaN; fitters were trained with NaNs
            # present (lgbm/xgb handle them natively, ridge got nan_to_num)

        for j, (col, mapping) in enumerate(zip(self.cat_cols, self._cat_maps)):
            unknown = len(mapping)
            if col in df.columns:
                series = df[col].astype("string").fillna("")
                codes = series.map(mapping).fillna(unknown).to_numpy()
            else:
                codes = np.full(n, unknown, dtype=np.int64)
            X[:, n_num + j] = codes.astype(np.float32)

        return X

    def predict(self, context: Any, model_input: pd.DataFrame) -> np.ndarray:
        X = self._encode(model_input)
        pred = np.asarray(self.estimator.predict(X), dtype=np.float64)
        return np.clip(pred, 0, None)
