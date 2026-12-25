"""Personnalisation des pièces de patron selon les mensurations utilisateur."""

from __future__ import annotations

from dataclasses import dataclass

from shapely.affinity import scale
from shapely.geometry import Polygon


@dataclass(frozen=True)
class BodyMeasurements:
    """Mensurations corporelles en centimètres saisies par l'utilisateur."""

    waist_cm: float
    hip_cm: float
    thigh_cm: float
    hem_cm: float
    outseam_cm: float
    inseam_cm: float
    crotch_depth_cm: float
    ease_cm: float = 2.0
    seam_allowance_cm: float = 1.0


def apply_seam_allowance(polygon: Polygon, allowance_cm: float) -> Polygon:
    """Ajoute une marge de couture uniforme autour d'une pièce de patron."""
    if allowance_cm <= 0:
        return polygon
    # join_style="mitre" conserve des angles nets tout en évitant les pointes excessives.
    return polygon.buffer(allowance_cm, join_style="mitre", mitre_limit=2.0)


def scale_panel_proportionally(
    polygon: Polygon,
    width_factor: float = 1.0,
    height_factor: float = 1.0,
) -> Polygon:
    """Redimensionne une pièce autour de son centroïde (base pour les règles d'ajustement)."""
    return scale(polygon, xfact=width_factor, yfact=height_factor, origin="centroid")
