"""Inférence sur une paire d'images (face, dos)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def predict_from_images(
    front_path: Path,
    back_path: Path,
    checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Prédit le style et les paramètres géométriques d'un pantalon à partir de 2 vues.

    Note prototype : cette fonction est actuellement un stub retournant des valeurs fixes.
    Elle sera connectée à `load_model` (src.vision.evaluate) et `build_eval_transforms`.
    """
    return {
        "style": "pants_straight_sides",
        "parameters": {
            "length": 0.9,
            "crotch_depth": 0.5,
            "low_wideness": 0.0,
        },
        "source": {
            "front": str(front_path),
            "back": str(back_path),
            "checkpoint": str(checkpoint_path) if checkpoint_path else None,
        },
    }
