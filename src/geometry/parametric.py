"""Génération paramétrique de pièces de patron 2D (pantalon) en centimètres."""

from __future__ import annotations

from shapely.geometry import Polygon

from src.geometry.personalize import BodyMeasurements, apply_seam_allowance


def _clamp(value: float, low: float, high: float) -> float:
    """Borne une valeur flottante dans [low, high]."""
    return max(low, min(high, value))


def _make_leg_panel(
    waist_w: float,
    hip_w: float,
    hem_w: float,
    total_h: float,
    crotch_drop: float,
    crotch_ext: float,
    mirror_x: bool = False,
) -> Polygon:
    """Construit le polygone 2D d'une jambe (devant ou dos) avec pointe de fourche.

    Repère local : x=0 correspond au côté extérieur (couture latérale), y=0 au bas
    de la jambe (ourlet) et y=total_h à la ligne de taille.
    """
    knee_y = (total_h - crotch_drop) * 0.52
    knee_w = (hip_w + hem_w) * 0.5
    crotch_y = max(total_h - crotch_drop, knee_y + 5.0)

    # Points ordonnés dans le sens horaire : taille -> fourche -> entrejambe -> ourlet -> côté.
    coords = [
        (0.0, total_h),
        (waist_w, total_h),
        (hip_w + crotch_ext, crotch_y),
        (knee_w, knee_y),
        (hem_w, 0.0),
        (0.0, 0.0),
    ]
    if mirror_x:
        coords = [(-x, y) for x, y in reversed(coords)]

    poly = Polygon(coords)
    return poly if poly.is_valid else poly.buffer(0)


def _hem_modulation(style: str, predicted_params: dict[str, float]) -> float:
    """Convertit `low_wideness` (selon le style) en facteur multiplicatif borné [0.88, 1.12]."""
    raw = predicted_params.get("low_wideness")
    if raw is None:
        return 1.0
    if style == "wb_pants_straight":
        # Dans wb_pants_straight, low_wideness est un ratio (~[0.4, 1.2]).
        return _clamp(0.88 + (raw - 0.4) * 0.30, 0.88, 1.12)
    # Dans pants_straight_sides, low_wideness est un delta en cm (~[-18, 10]).
    return _clamp(1.0 + raw / 120.0, 0.88, 1.12)


def build_parametric_pants_pattern(
    style: str,
    predicted_params: dict[str, float],
    measurements: BodyMeasurements,
) -> dict[str, Polygon]:
    """Génère les pièces 2D personnalisées (en cm) à partir du style et des mensurations.

    Retourne toujours `Lfront`, `Rfront`, `Lback`, `Rback`, et ajoute `wb_front` et
    `wb_back` lorsque le style prédit est `wb_pants_straight`.
    """
    has_waistband = style == "wb_pants_straight"
    wb_scale = _clamp(predicted_params.get("wb_thickness", 1.0), 0.65, 1.9)
    wb_height_cm = 4.0 * wb_scale if has_waistband else 0.0

    # Conserve la longueur totale demandée par l'utilisateur (hors ou avec ceinture).
    leg_height = max(measurements.outseam_cm - wb_height_cm, 40.0)
    crotch_drop = _clamp(measurements.crotch_depth_cm - wb_height_cm, 12.0, leg_height * 0.45)

    ease = measurements.ease_cm
    waist_front = (measurements.waist_cm + ease) * 0.24
    waist_back = (measurements.waist_cm + ease) * 0.26

    # La cuisse garantit une largeur minimale au niveau de la fourche.
    min_thigh_half = (measurements.thigh_cm + ease * 0.5) * 0.5
    hip_front = max((measurements.hip_cm + ease) * 0.24, min_thigh_half * 0.92)
    hip_back = max((measurements.hip_cm + ease) * 0.26, min_thigh_half * 1.08)

    hem_factor = _hem_modulation(style, predicted_params)
    hem_front = max((measurements.hem_cm + ease * 0.25) * 0.48 * hem_factor, 10.0)
    hem_back = max((measurements.hem_cm + ease * 0.25) * 0.52 * hem_factor, 10.0)

    crotch_ext_front = max(hip_front * 0.16, 3.5)
    crotch_ext_back = max(hip_back * 0.28, 6.0)

    panels: dict[str, Polygon] = {
        "Lfront": _make_leg_panel(
            waist_front, hip_front, hem_front, leg_height, crotch_drop, crotch_ext_front
        ),
        "Rfront": _make_leg_panel(
            waist_front,
            hip_front,
            hem_front,
            leg_height,
            crotch_drop,
            crotch_ext_front,
            mirror_x=True,
        ),
        "Lback": _make_leg_panel(
            waist_back, hip_back, hem_back, leg_height, crotch_drop, crotch_ext_back
        ),
        "Rback": _make_leg_panel(
            waist_back,
            hip_back,
            hem_back,
            leg_height,
            crotch_drop,
            crotch_ext_back,
            mirror_x=True,
        ),
    }

    if has_waistband:
        wb_half_w = (measurements.waist_cm + ease) * 0.5
        wb_rect = Polygon(
            [(0.0, 0.0), (wb_half_w, 0.0), (wb_half_w, wb_height_cm), (0.0, wb_height_cm)]
        )
        panels["wb_front"] = wb_rect
        panels["wb_back"] = wb_rect

    return {
        name: apply_seam_allowance(poly, measurements.seam_allowance_cm)
        for name, poly in panels.items()
    }


def summarize_pattern_panels(polygons: dict[str, Polygon]) -> dict[str, dict[str, float]]:
    """Calcule les dimensions (largeur, hauteur en cm) et l'aire (cm²) par pièce."""
    summary: dict[str, dict[str, float]] = {}
    for name, poly in polygons.items():
        minx, miny, maxx, maxy = poly.bounds
        summary[name] = {
            "width_cm": round(maxx - minx, 2),
            "height_cm": round(maxy - miny, 2),
            "area_cm2": round(poly.area, 2),
        }
    return summary
