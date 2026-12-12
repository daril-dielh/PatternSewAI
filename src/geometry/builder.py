"""Reconstruction des polygones 2D des pièces de patron."""

from __future__ import annotations

from shapely.geometry import Polygon

from src.geometry.parser import PanelSpec, PatternSpecification


def panel_to_polygon(panel: PanelSpec) -> Polygon:
    """Convertit la liste des sommets d'un panneau en polygone 2D Shapely."""
    coords = [(float(x), float(y)) for x, y in panel.vertices]
    polygon = Polygon(coords)
    if not polygon.is_valid:
        # Répare d'éventuelles auto-intersections mineures dans les sommets bruts.
        polygon = polygon.buffer(0)
    return polygon


def build_pattern_polygons(spec: PatternSpecification) -> dict[str, Polygon]:
    """Reconstruit tous les panneaux d'une spécification en polygones 2D."""
    return {name: panel_to_polygon(panel) for name, panel in spec.panels.items()}
