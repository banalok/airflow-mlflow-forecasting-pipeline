"""
Small model loader for the simple Streamlit UI.

This downloads artifacts from a chosen MLflow run and loads only the pieces
needed for inference.
"""

from __future__ import annotations

import logging
import os
import pickle
from typing import Any, Optional

import joblib
import mlflow
import numpy as np

from ensemble_model import EnsembleModel

logger = logging.getLogger(__name__)


class SimpleModelLoader:
    def __init__(self) -> None:
        self.mlflow_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5001")
        mlflow.set_tracking_uri(self.mlflow_uri)

        self.models: dict[str, Any] = {}
        self.scalers: Any = None
        self.encoders: Any = None
        self.feature_cols: Any = None
        self.loaded = False

    def _load_pickle_or_joblib(self, path: str) -> Any:
        """Try joblib first, then pickle."""
        try:
            return joblib.load(path)
        except Exception:
            with open(path, "rb") as f:
                return pickle.load(f)

    def get_latest_run(self) -> Optional[str]:
        """Return the newest finished run from the expected experiment."""
        try:
            experiment = mlflow.get_experiment_by_name("sales_forecasting")
            if not experiment:
                return None

            runs = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                filter_string="status = 'FINISHED'",
                order_by=["start_time DESC"],
                max_results=1,
            )
            if len(runs) == 0:
                return None
            return runs.iloc[0]["run_id"]
        except Exception as e:
            logger.error(f"Could not fetch latest run: {e}")
            return None

    def load_models_from_run(self, run_id: str) -> bool:
        """Download artifacts and load models/preprocessors."""
        try:
            client = mlflow.tracking.MlflowClient()
            local_dir = f"/tmp/mlflow_simple_ui/{run_id}"
            os.makedirs(local_dir, exist_ok=True)

            artifact_root = client.download_artifacts(run_id, "", dst_path=local_dir)

            scalers_path = os.path.join(artifact_root, "scalers.pkl")
            encoders_path = os.path.join(artifact_root, "encoders.pkl")
            feature_cols_path = os.path.join(artifact_root, "feature_cols.pkl")

            if os.path.exists(scalers_path):
                self.scalers = self._load_pickle_or_joblib(scalers_path)
            if os.path.exists(encoders_path):
                self.encoders = self._load_pickle_or_joblib(encoders_path)
            if os.path.exists(feature_cols_path):
                self.feature_cols = self._load_pickle_or_joblib(feature_cols_path)

            models_dir = os.path.join(artifact_root, "models")
            xgb_path = os.path.join(models_dir, "xgboost", "xgboost_model.pkl")
            lgb_path = os.path.join(models_dir, "lightgbm", "lightgbm_model.pkl")
            ensemble_path = os.path.join(models_dir, "ensemble", "ensemble_model.pkl")

            self.models = {}
            if os.path.exists(xgb_path):
                self.models["xgboost"] = self._load_pickle_or_joblib(xgb_path)
            if os.path.exists(lgb_path):
                self.models["lightgbm"] = self._load_pickle_or_joblib(lgb_path)

            if os.path.exists(ensemble_path):
                try:
                    self.models["ensemble"] = self._load_pickle_or_joblib(ensemble_path)
                except Exception:
                    # sometimes custom pickled ensemble classes are annoying to restore,
                    # so rebuilding it here is a nice little escape hatch
                    pass

            if "ensemble" not in self.models and {"xgboost", "lightgbm"}.issubset(self.models):
                self.models["ensemble"] = EnsembleModel(
                    models={
                        "xgboost": self.models["xgboost"],
                        "lightgbm": self.models["lightgbm"],
                    },
                    weights={"xgboost": 0.5, "lightgbm": 0.5},
                )

            self.loaded = len(self.models) > 0
            return self.loaded

        except Exception as e:
            logger.exception(f"Model loading failed: {e}")
            self.loaded = False
            return False

    def predict(self, X: np.ndarray, model_type: str = "ensemble") -> np.ndarray:
        """Run prediction using the selected model."""
        if model_type == "ensemble" and "ensemble" in self.models:
            return self.models["ensemble"].predict(X)

        if model_type in self.models:
            return self.models[model_type].predict(X)

        # small fallback if explicit ensemble object doesnt exist
        if model_type == "ensemble":
            preds = []
            for name in ["xgboost", "lightgbm"]:
                if name in self.models:
                    preds.append(self.models[name].predict(X))
            if preds:
                return np.mean(preds, axis=0)

        raise ValueError(f"Model '{model_type}' is not available")
