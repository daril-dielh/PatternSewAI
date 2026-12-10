"""Évaluation quantitative du modèle (Accuracy/F1, MAE/RMSE)."""

from __future__ import annotations


def evaluate_predictions() -> dict[str, float]:
    """Calcule les métriques d'évaluation sur le jeu de test."""
    raise NotImplementedError("Implémenter le calcul des métriques de validation/test.")
