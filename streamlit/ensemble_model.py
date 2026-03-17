"""Tiny ensemble wrapper for the simple UI."""

from __future__ import annotations

from typing import Any

import joblib
import numpy as np


class EnsembleModel:
    def __init__(self, models: dict[str, Any], weights: dict[str, float] | None = None) -> None:
        self.models = models

        if weights is None:
            n = len(models)
            self.weights = {name: 1.0 / n for name in models}
        else:
            total = sum(weights.values())
            self.weights = {name: value / total for name, value in weights.items()}

        for name in self.models:
            if name not in self.weights:
                self.weights[name] = 0.0

    def predict(self, X):
        preds = []
        weights = []

        for name, model in self.models.items():
            if self.weights.get(name, 0) > 0:
                preds.append(model.predict(X))
                weights.append(self.weights[name])

        if not preds:
            raise ValueError("No models available inside ensemble")

        preds = np.array(preds)
        weights = np.array(weights)
        weights = weights / weights.sum()
        return np.average(preds, axis=0, weights=weights)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str):
        return joblib.load(path)
