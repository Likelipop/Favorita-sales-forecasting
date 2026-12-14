"""Load and hot-reload the MLflow ``@champion`` model for /predict.

Resolution order:
  1. ``models:/<model_name>@champion`` registered-model alias
  2. latest registered-model version (alias missing)
  3. latest READY LoggedModel in the experiment (no registered model yet)

The pyfunc is cached in memory; every ``predict`` call re-checks the alias
version (one cheap REST call) and reloads only when the version changes —
so ``champion_gate`` promotions propagate without a container restart.
"""

from __future__ import annotations

import os
import threading
from typing import Any

import mlflow
import pandas as pd
from mlflow.tracking import MlflowClient

MODEL_NAME = os.getenv("MODEL_NAME", "favorita-forecaster")
CHAMPION_ALIAS = os.getenv("CHAMPION_ALIAS", "champion")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "favorita-forecaster")


class ChampionModel:
    """Thread-safe lazy loader with version-based hot reload."""

    def __init__(self, tracking_uri: str | None = None) -> None:
        self.tracking_uri = tracking_uri or os.getenv(
            "MLFLOW_TRACKING_URI", "http://localhost:5000"
        )
        mlflow.set_tracking_uri(self.tracking_uri)
        self._client = MlflowClient(tracking_uri=self.tracking_uri)
        self._lock = threading.Lock()
        self._version: str | None = None
        self._model_uri: str | None = None
        self._pyfunc: Any = None

    # ------------------------------------------------------------ resolution

    def _resolve_model_uri(self) -> tuple[str, str]:
        """Return ``(model_uri, version_label)`` for the current champion."""
        try:
            mv = self._client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
            return f"models:/{MODEL_NAME}/{mv.version}", f"v{mv.version}"
        except Exception:
            pass

        # fallback 1: latest registered version
        try:
            versions = self._client.search_model_versions(
                f"name='{MODEL_NAME}'", order_by=["last_updated_timestamp DESC"], max_results=1
            )
            if versions:
                mv = versions[0]
                return f"models:/{MODEL_NAME}/{mv.version}", f"v{mv.version} (latest)"
        except Exception:
            pass

        # fallback 2: latest READY logged model in the experiment
        exp = self._client.get_experiment_by_name(EXPERIMENT_NAME)
        if exp is not None:
            for lm in self._client.search_logged_models(
                experiment_ids=[exp.experiment_id], max_results=200
            ):
                if str(lm.status).endswith("READY"):
                    return lm.model_uri, lm.model_id
        raise RuntimeError(
            f"no champion model found: no @{CHAMPION_ALIAS} alias, no registered "
            f"version, no logged model in experiment '{EXPERIMENT_NAME}'"
        )

    # ------------------------------------------------------------ hot reload

    def _current_version_label(self) -> str:
        try:
            mv = self._client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
            return f"v{mv.version}"
        except Exception:
            return "unversioned"

    def _ensure_loaded(self) -> Any:
        label = self._current_version_label()
        if self._pyfunc is not None and label == self._version:
            return self._pyfunc
        with self._lock:
            # re-check inside the lock — another thread may have loaded
            if self._pyfunc is not None and label == self._version:
                return self._pyfunc
            model_uri, resolved_label = self._resolve_model_uri()
            self._pyfunc = mlflow.pyfunc.load_model(model_uri)
            self._model_uri = model_uri
            self._version = resolved_label if label == "unversioned" else label
        return self._pyfunc

    # ------------------------------------------------------------ public API

    def predict(self, df: pd.DataFrame) -> Any:
        return self._ensure_loaded().predict(df)

    def info(self) -> dict[str, Any]:
        """Champion metadata for GET /model-info."""
        out: dict[str, Any] = {
            "model_name": MODEL_NAME,
            "alias": CHAMPION_ALIAS,
            "tracking_uri": self.tracking_uri,
            "loaded_uri": self._model_uri,
        }
        try:
            mv = self._client.get_model_version_by_alias(MODEL_NAME, CHAMPION_ALIAS)
            out["champion_version"] = mv.version
            version = self._client.get_model_version(MODEL_NAME, mv.version)
            tags = version.tags or {}
            out["val_rmsle"] = float(tags["val_rmsle"]) if "val_rmsle" in tags else None
            run_id = tags.get("source_run_id")
            out["source_run_id"] = run_id
            if run_id:
                run = self._client.get_run(run_id)
                out["model_family"] = (run.data.params or {}).get("model_family")
        except Exception:
            out["champion_version"] = None
        return out
