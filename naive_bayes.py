"""Gaussian naive Bayes classifier."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence


class GaussianNaiveBayes:
    """Naive Bayes classifier assuming normally distributed features."""

    def __init__(self) -> None:
        self._classes: List[Any] = []
        self._priors: Dict[Any, float] = {}
        self._means: Dict[Any, List[float]] = {}
        self._variances: Dict[Any, List[float]] = {}

    def fit(self, features: Sequence[Sequence[float]], labels: Sequence[Any]) -> "GaussianNaiveBayes":
        rows = [list(row) for row in features]
        values = list(labels)
        if not rows:
            raise ValueError("features must not be empty")
        if len(rows) != len(values):
            raise ValueError("features and labels must have the same length")
        width = len(rows[0])
        if width == 0:
            raise ValueError("features must have at least one column")
        if any(len(row) != width for row in rows):
            raise ValueError("all feature rows must have the same length")
        grouped: Dict[Any, List[List[float]]] = {}
        for row, label in zip(rows, values):
            grouped.setdefault(label, []).append(row)
        self._classes = list(grouped)
        total = float(len(rows))
        for label, group in grouped.items():
            self._priors[label] = len(group) / total
            columns = list(zip(*group))
            means = [sum(column) / len(column) for column in columns]
            variances = [
                max(sum((value - mean) ** 2 for value in column) / len(column), 1e-9)
                for column, mean in zip(columns, means)
            ]
            self._means[label] = means
            self._variances[label] = variances
        return self

    def _log_likelihood(self, label: Any, row: Sequence[float]) -> float:
        if len(row) != len(self._means[label]):
            raise ValueError("feature count does not match the fitted model")
        score = math.log(self._priors[label])
        for value, mean, variance in zip(row, self._means[label], self._variances[label]):
            score += -0.5 * math.log(2.0 * math.pi * variance)
            score -= (value - mean) ** 2 / (2.0 * variance)
        return score

    def predict_proba(self, features: Sequence[Sequence[float]]) -> List[Dict[Any, float]]:
        if not self._classes:
            raise RuntimeError("the model must be fitted before predicting")
        results = []
        for row in features:
            scores = {label: self._log_likelihood(label, row) for label in self._classes}
            highest = max(scores.values())
            weights = {label: math.exp(score - highest) for label, score in scores.items()}
            total = sum(weights.values())
            results.append({label: weight / total for label, weight in weights.items()})
        return results

    def predict(self, features: Sequence[Sequence[float]]) -> List[Any]:
        return [
            max(probabilities, key=lambda label: (probabilities[label], str(label)))
            for probabilities in self.predict_proba(features)
        ]
