"""Lecture et validation des fichiers specification.json de patrons."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PanelSpec:
    """Description géométrique brute d'une pièce du patron."""

    name: str
    vertices: list[list[float]]
    edges: list[dict[str, Any]]
    translation: list[float]
    rotation: list[float]


@dataclass(frozen=True)
class PatternSpecification:
    """Représentation structurée d'un fichier specification.json."""

    panels: dict[str, PanelSpec]
    parameters: dict[str, Any]
    parameter_order: list[str]


def load_specification(path: Path) -> PatternSpecification:
    """Charge un fichier specification.json en objets typés."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    pattern = raw.get("pattern", {})
    raw_panels = pattern.get("panels", {})

    panels: dict[str, PanelSpec] = {}
    for name, data in raw_panels.items():
        panels[name] = PanelSpec(
            name=name,
            vertices=data.get("vertices", []),
            edges=data.get("edges", []),
            translation=data.get("translation", [0.0, 0.0, 0.0]),
            rotation=data.get("rotation", [0.0, 0.0, 0.0]),
        )

    return PatternSpecification(
        panels=panels,
        parameters=raw.get("parameters", {}),
        parameter_order=raw.get("parameter_order", []),
    )
