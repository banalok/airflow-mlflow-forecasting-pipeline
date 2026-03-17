"""
Ensemble model used to combine predictions coming from multiple base models.
Basic idea is pretty simple: ask each model for a prediction, then blend them
using weights.
"""

import joblib
import numpy as np
from typing import Dict, Any, List


class EnsembleModel:
    """Simple weighted ensemble that merges predictions from several models"""

    def __init__(self, models: Dict[str, Any], weights: Dict[str, float] = None):
        """
        Initialize ensemble model

        Args:
            models: mapping of model_name -> fitted model object
            weights: mapping of model_name -> weight; if None, equal weighting is used
        """
        self.models = models  # underlying trained models that will each contribute predictions

        if weights is None:
            # if user doesnt provide weights, just spread importance equally across all models
            n_models = len(models)
            self.weights = {name: 1.0 / n_models for name in models.keys()}
        else:
            # normalize given weights so they sum to 1; makes weighted averaging behave properly
            total_weight = sum(weights.values())
            self.weights = {name: w / total_weight for name, w in weights.items()}

        # make sure every model has some weight entry, even if its zero
        # this avoids key errors later when looping over models
        for model_name in self.models.keys():
            if model_name not in self.weights:
                self.weights[model_name] = 0.0

    def predict(self, X):
        """Generate ensemble prediction by blending outputs from available models"""
        predictions = []
        weights = []

        for model_name, model in self.models.items():
            if self.weights[model_name] > 0:
                pred = model.predict(X)  # ask each active model for its prediction on same input
                predictions.append(pred)
                weights.append(self.weights[model_name])

        if not predictions:
            raise ValueError("No models available for prediction")  # protects against empty ensemble / all-zero weights

        # convert collected predictions and weights into numpy arrays for vectorized averaging
        predictions = np.array(predictions)
        weights = np.array(weights)

        # renormalize just in case; safer if tiny rounding issues or partial subset of models is used
        weights = weights / weights.sum()

        # weighted average across models; axis=0 means average model outputs row-by-row
        ensemble_pred = np.average(predictions, axis=0, weights=weights)

        return ensemble_pred

    def get_params(self, deep=True):
        """Return params in sklearn-like format so object is more compatable with sklearn tooling"""
        return {
            'models': self.models,
            'weights': self.weights
        }

    def set_params(self, **params):
        """Set params in sklearn-like way; useful for compatibility / reconfiguration"""
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def save(self, filepath: str):
        """Persist the ensemble object to disk using joblib serialization"""
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str):
        """Load a previously saved ensemble object from disk"""
        return joblib.load(filepath)

    def __repr__(self):
        # build a compact text summary showing each model and its current weight
        model_info = []
        for name, weight in self.weights.items():
            model_info.append(f"{name}: {weight:.3f}")
        return f"EnsembleModel({', '.join(model_info)})"