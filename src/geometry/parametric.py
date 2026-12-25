"""Génération paramétrique de pièces de patron 2D (short, bermuda, pantalon) avec courbes CAO."""

from __future__ import annotations

from dataclasses import dataclass

from shapely.geometry import Polygon

from src.geometry.personalize import BodyMeasurements, apply_seam_allowance


@dataclass(frozen=True)
class PanelCAD:
    """Représentation CAO complète d'une pièce de patron (couture, coupe, repères)."""

    name: str
    role: str  # "front" | "back" | "waistband"
    seam_polygon: Polygon
    cut_polygon: Polygon
    grainline: tuple[tuple[float, float], tuple[float, float]]
    notches: list[tuple[tuple[float, float], tuple[float, float]]]
    reference_lines: list[tuple[str, tuple[float, float], tuple[float, float]]]


def _clamp(value: float, low: float, high: float) -> float:
    """Borne une valeur flottante dans [low, high]."""
    return max(low, min(high, value))


def classify_garment_length(predicted_params: dict[str, float]) -> str:
    """Classe la coupe selon le paramètre `length` (short, bermuda ou pantalon)."""
    raw_len = predicted_params.get("length")
    if raw_len is None:
        return "pantalon"
    if raw_len < -5.0:
        return "short"
    if raw_len < 18.0:
        return "bermuda"
    return "pantalon"


def _quad_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 10,
) -> list[tuple[float, float]]:
    """Échantillonne une courbe de Bézier quadratique."""
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = u * u * p0[0] + 2.0 * u * t * p1[0] + t * t * p2[0]
        y = u * u * p0[1] + 2.0 * u * t * p1[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def _cubic_bezier(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 14,
) -> list[tuple[float, float]]:
    """Échantillonne une courbe de Bézier cubique."""
    pts: list[tuple[float, float]] = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        x = (u**3) * p0[0] + 3.0 * (u**2) * t * p1[0] + 3.0 * u * (t**2) * p2[0] + (t**3) * p3[0]
        y = (u**3) * p0[1] + 3.0 * (u**2) * t * p1[1] + 3.0 * u * (t**2) * p2[1] + (t**3) * p3[1]
        pts.append((x, y))
    return pts


def _mirror_x(pts: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Miroir horizontal autour de l'axe du droit-fil (x = 0)."""
    return [(-x, y) for x, y in pts]


def _style_modulators(style: str, predicted_params: dict[str, float]) -> dict[str, float]:
    """Traduit les 5 paramètres prédits par l'IA en facteurs géométriques réalistes.

    Dans les datasets, `length` (~[-20, 45]) correspond à une hauteur de pièce
    d'environ `55 + length` cm (short ~35 cm, bermuda ~55-70 cm, pantalon ~95-105 cm).
    """
    raw_len = predicted_params.get("length")
    if raw_len is not None:
        length_ratio = _clamp((55.0 + raw_len) / 98.0, 0.30, 1.08)
    else:
        length_ratio = 1.0

    raw_crotch = predicted_params.get("crotch_depth")
    crotch_delta_cm = _clamp(raw_crotch * 0.45, -3.5, 3.5) if raw_crotch is not None else 0.0

    raw_wide = predicted_params.get("wideness")
    if raw_wide is not None and style == "wb_pants_straight":
        wideness_factor = _clamp(0.92 + (raw_wide - 1.2) * 0.55, 0.92, 1.22)
    else:
        wideness_factor = 1.0

    raw_low = predicted_params.get("low_wideness")
    if raw_low is None:
        hem_factor = 1.0
    elif 0.3 <= raw_low <= 1.3 and style == "wb_pants_straight":
        hem_factor = _clamp(0.82 + (raw_low - 0.4) * 0.50, 0.80, 1.24)
    else:
        hem_factor = _clamp(1.0 + raw_low / 65.0, 0.80, 1.24)

    raw_wb = predicted_params.get("wb_thickness")
    wb_scale = _clamp(raw_wb, 0.65, 1.90) if raw_wb is not None else 1.0

    return {
        "length_ratio": length_ratio,
        "crotch_delta_cm": crotch_delta_cm,
        "wideness_factor": wideness_factor,
        "hem_factor": hem_factor,
        "wb_scale": wb_scale,
    }


@dataclass(frozen=True)
class PlacedPanel:
    """Positionnement 2D calculé d'une pièce sur le plan de coupe (en cm)."""

    name: str
    shift_x: float
    shift_y: float
    width_cm: float
    height_cm: float


def layout_cad_panels(
    cad_panels: dict[str, PanelCAD],
    gap_x: float = 10.0,
    gap_y: float = 14.0,
    pair_gap_x: float = 6.0,
) -> tuple[list[PlacedPanel], float, float]:
    """Dispose les jambes sur la rangée supérieure et les ceintures centrées dessous.

    Retourne `(placements, total_width_cm, total_height_cm)` avec `y = 0` en bas.
    """
    legs = [
        p for p in cad_panels.values() if p.role in {"front", "back"} and not p.cut_polygon.is_empty
    ]
    waistbands = [
        p for p in cad_panels.values() if p.role == "waistband" and not p.cut_polygon.is_empty
    ]
    others = [
        p
        for p in cad_panels.values()
        if p.role not in {"front", "back", "waistband"} and not p.cut_polygon.is_empty
    ]

    placements: list[PlacedPanel] = []
    leg_row_items = legs + others

    # Largeur de la rangée des jambes (espace réduit entre L/R d'une même paire).
    leg_widths = [p.cut_polygon.bounds[2] - p.cut_polygon.bounds[0] for p in leg_row_items]
    leg_heights = [p.cut_polygon.bounds[3] - p.cut_polygon.bounds[1] for p in leg_row_items]
    leg_gaps: list[float] = []
    for i in range(max(len(leg_row_items) - 1, 0)):
        same_role = leg_row_items[i].role == leg_row_items[i + 1].role
        leg_gaps.append(pair_gap_x if same_role else gap_x)
    legs_total_w = sum(leg_widths) + sum(leg_gaps)
    legs_max_h = max(leg_heights, default=0.0)

    # Largeur de la rangée des ceintures.
    wb_widths = [p.cut_polygon.bounds[2] - p.cut_polygon.bounds[0] for p in waistbands]
    wb_heights = [p.cut_polygon.bounds[3] - p.cut_polygon.bounds[1] for p in waistbands]
    wb_total_w = sum(wb_widths) + gap_x * max(len(waistbands) - 1, 0)
    wb_max_h = max(wb_heights, default=0.0)

    total_w = max(legs_total_w, wb_total_w)
    leg_base_y = (wb_max_h + gap_y) if waistbands else 0.0
    total_h = leg_base_y + legs_max_h

    # Placement rangée jambes (centrée horizontalement, alignée sur l'ourlet en bas).
    cursor_x = (total_w - legs_total_w) / 2.0
    for i, panel in enumerate(leg_row_items):
        minx, miny, maxx, maxy = panel.cut_polygon.bounds
        w = maxx - minx
        h = maxy - miny
        placements.append(
            PlacedPanel(
                name=panel.name,
                shift_x=cursor_x - minx,
                shift_y=leg_base_y - miny,
                width_cm=w,
                height_cm=h,
            )
        )
        cursor_x += w + (leg_gaps[i] if i < len(leg_gaps) else 0.0)

    # Placement rangée ceintures (centrée sous les jambes).
    cursor_x = (total_w - wb_total_w) / 2.0
    for i, panel in enumerate(waistbands):
        minx, miny, maxx, maxy = panel.cut_polygon.bounds
        w = maxx - minx
        h = maxy - miny
        placements.append(
            PlacedPanel(
                name=panel.name,
                shift_x=cursor_x - minx,
                shift_y=-miny,
                width_cm=w,
                height_cm=h,
            )
        )
        cursor_x += w + (gap_x if i < len(waistbands) - 1 else 0.0)

    return placements, total_w, total_h


def _build_leg_panel_cad(
    name: str,
    role: str,
    waist_w: float,
    hip_w: float,
    knee_w: float,
    hem_w: float,
    total_h: float,
    crotch_drop: float,
    crotch_ext: float,
    center_rise: float,
    mirror: bool,
    seam_allowance_cm: float,
    has_knee: bool,
) -> PanelCAD:
    """Construit une pièce de jambe courbée (short sans genou ou pantalon avec genou)."""
    crotch_y = max(total_h - crotch_drop, 5.0)
    hip_y = crotch_y + crotch_drop * 0.38
    knee_y = crotch_y * 0.52

    side_waist_x = -waist_w * 0.50
    center_waist_x = waist_w * 0.50
    side_hip_x = -hip_w * 0.52
    center_hip_x = hip_w * 0.48
    crotch_x = center_hip_x + crotch_ext
    side_knee_x = -knee_w * 0.50
    in_knee_x = knee_w * 0.50
    side_hem_x = -hem_w * 0.50
    in_hem_x = hem_w * 0.50

    waist_pts = _quad_bezier(
        (side_waist_x, total_h),
        (0.0, total_h + center_rise * 0.40),
        (center_waist_x, total_h + center_rise),
        steps=6,
    )
    # Courbe de fourche en J : descente presque verticale puis arrondi franc vers la pointe.
    crotch_pts = _cubic_bezier(
        (center_waist_x, total_h + center_rise),
        (center_waist_x + (center_hip_x - center_waist_x) * 0.35, hip_y + (total_h - hip_y) * 0.25),
        (center_hip_x, crotch_y + crotch_drop * 0.14),
        (crotch_x, crotch_y),
        steps=16,
    )

    if has_knee:
        inseam_pts = _quad_bezier(
            (crotch_x, crotch_y),
            ((crotch_x + in_knee_x) * 0.44, (crotch_y + knee_y) * 0.52),
            (in_knee_x, knee_y),
            steps=10,
        ) + [(in_hem_x, 0.0)]
        side_lower = [(side_hem_x, 0.0), (side_knee_x, knee_y)]
        side_upper_start = (side_knee_x, knee_y)
    else:
        # Short / bermuda court : entrejambe directe galbée de la fourche à l'ourlet cuisse.
        inseam_pts = _quad_bezier(
            (crotch_x, crotch_y),
            ((crotch_x + in_hem_x) * 0.46, crotch_y * 0.50),
            (in_hem_x, 0.0),
            steps=10,
        )
        side_lower = [(side_hem_x, 0.0)]
        side_upper_start = (side_hem_x, 0.0)

    side_upper = _cubic_bezier(
        side_upper_start,
        (side_hip_x, crotch_y + (hip_y - crotch_y) * 0.22),
        (side_hip_x * 1.01, hip_y + (total_h - hip_y) * 0.30),
        (side_waist_x, total_h),
        steps=12,
    )

    # IMPORTANT : conserver le dernier point de `inseam_pts` (in_hem_x, 0.0) pour un ourlet plat.
    coords = waist_pts[:-1] + crotch_pts[:-1] + inseam_pts + side_lower[:-1] + side_upper[:-1]
    if mirror:
        coords = _mirror_x(list(reversed(coords)))

    seam_poly = Polygon(coords)
    if not seam_poly.is_valid:
        seam_poly = seam_poly.buffer(0)
    cut_poly = apply_seam_allowance(seam_poly, seam_allowance_cm)

    grainline = ((0.0, total_h * 0.12), (0.0, total_h * 0.86))
    # Crans d'assemblage : 1 cran côté sur le devant, 2 crans côté sur le dos (convention couture).
    sign = -1.0 if mirror else 1.0
    notch_len = 1.2
    side_crotch_x = sign * side_hip_x
    crotch_tip_x = sign * crotch_x
    in_crotch_dir = -sign

    notches = [((side_crotch_x, crotch_y), (side_crotch_x + sign * notch_len, crotch_y))]
    if role == "back":
        notches.append(
            (
                (side_crotch_x, crotch_y + 1.4),
                (side_crotch_x + sign * notch_len, crotch_y + 1.4),
            )
        )
    raw_refs: list[tuple[str, tuple[float, float], tuple[float, float]]] = [
        (
            "Fourche",
            (side_crotch_x, crotch_y),
            (crotch_tip_x, crotch_y),
        ),
    ]
    if has_knee:
        sk_x = sign * side_knee_x
        ik_x = sign * in_knee_x
        notches.extend(
            [
                ((sk_x, knee_y), (sk_x + sign * notch_len, knee_y)),
                ((ik_x, knee_y), (ik_x + in_crotch_dir * notch_len, knee_y)),
            ]
        )
        raw_refs.append(("Genou", (sk_x, knee_y), (ik_x, knee_y)))

    ref_clean: list[tuple[str, tuple[float, float], tuple[float, float]]] = []
    for label, p_a, p_b in raw_refs:
        if p_a[0] <= p_b[0]:
            ref_clean.append((label, p_a, p_b))
        else:
            ref_clean.append((label, p_b, p_a))

    return PanelCAD(
        name=name,
        role=role,
        seam_polygon=seam_poly,
        cut_polygon=cut_poly,
        grainline=grainline,
        notches=notches,
        reference_lines=ref_clean,
    )


def build_parametric_pants_cad(
    style: str,
    predicted_params: dict[str, float],
    measurements: BodyMeasurements,
) -> dict[str, PanelCAD]:
    """Génère les pièces CAO 2D adaptées à la longueur détectée (short, bermuda, pantalon)."""
    mods = _style_modulators(style, predicted_params)
    has_waistband = style == "wb_pants_straight"
    wb_height_cm = 4.0 * mods["wb_scale"] if has_waistband else 0.0

    total_outseam = max(measurements.outseam_cm * mods["length_ratio"], 28.0)
    leg_height = max(total_outseam - wb_height_cm, 24.0)
    crotch_drop = _clamp(
        measurements.crotch_depth_cm - wb_height_cm + mods["crotch_delta_cm"],
        14.0,
        max(leg_height - 5.0, 14.0),
    )
    inseam_len = leg_height - crotch_drop
    has_knee = inseam_len >= 22.0

    ease = measurements.ease_cm
    wideness_f = mods["wideness_factor"]
    hem_f = mods["hem_factor"]

    waist_front = (measurements.waist_cm + ease) * 0.24
    waist_back = (measurements.waist_cm + ease) * 0.26

    # Répartition devant/dos cohérente avec le tour de bassin et le tour d'une cuisse complète.
    thigh_target = (measurements.thigh_cm + ease * 0.5) * wideness_f
    hip_front = max((measurements.hip_cm + ease) * 0.24 * wideness_f, thigh_target * 0.42)
    hip_back = max((measurements.hip_cm + ease) * 0.26 * wideness_f, thigh_target * 0.46)

    # Pour un short (coupe au-dessus du genou), le bas suit la cuisse plutôt que la cheville.
    ankle_weight = _clamp((mods["length_ratio"] - 0.35) / 0.55, 0.0, 1.0)
    target_hem_circ = (1.0 - ankle_weight) * measurements.thigh_cm + ankle_weight * (
        measurements.hem_cm
    )
    hem_front = max((target_hem_circ + ease * 0.25) * 0.47 * hem_f, 10.0)
    hem_back = max((target_hem_circ + ease * 0.25) * 0.53 * hem_f, 10.0)

    knee_front = (hip_front + hem_front) * 0.50
    knee_back = (hip_back + hem_back) * 0.52

    crotch_ext_front = max(hip_front * 0.18, 4.0)
    crotch_ext_back = max(hip_back * 0.30, 7.0)

    cad_panels: dict[str, PanelCAD] = {
        "Lfront": _build_leg_panel_cad(
            "Lfront",
            "front",
            waist_front,
            hip_front,
            knee_front,
            hem_front,
            leg_height,
            crotch_drop,
            crotch_ext_front,
            center_rise=-1.0,
            mirror=False,
            seam_allowance_cm=measurements.seam_allowance_cm,
            has_knee=has_knee,
        ),
        "Rfront": _build_leg_panel_cad(
            "Rfront",
            "front",
            waist_front,
            hip_front,
            knee_front,
            hem_front,
            leg_height,
            crotch_drop,
            crotch_ext_front,
            center_rise=-1.0,
            mirror=True,
            seam_allowance_cm=measurements.seam_allowance_cm,
            has_knee=has_knee,
        ),
        "Lback": _build_leg_panel_cad(
            "Lback",
            "back",
            waist_back,
            hip_back,
            knee_back,
            hem_back,
            leg_height,
            crotch_drop,
            crotch_ext_back,
            center_rise=2.2,
            mirror=False,
            seam_allowance_cm=measurements.seam_allowance_cm,
            has_knee=has_knee,
        ),
        "Rback": _build_leg_panel_cad(
            "Rback",
            "back",
            waist_back,
            hip_back,
            knee_back,
            hem_back,
            leg_height,
            crotch_drop,
            crotch_ext_back,
            center_rise=2.2,
            mirror=True,
            seam_allowance_cm=measurements.seam_allowance_cm,
            has_knee=has_knee,
        ),
    }

    if has_waistband:
        wb_half_w = (measurements.waist_cm + ease) * 0.5
        for wb_name in ("wb_front", "wb_back"):
            seam_wb = Polygon(
                [(0.0, 0.0), (wb_half_w, 0.0), (wb_half_w, wb_height_cm), (0.0, wb_height_cm)]
            )
            cut_wb = apply_seam_allowance(seam_wb, measurements.seam_allowance_cm)
            cad_panels[wb_name] = PanelCAD(
                name=wb_name,
                role="waistband",
                seam_polygon=seam_wb,
                cut_polygon=cut_wb,
                grainline=(
                    (wb_half_w * 0.15, wb_height_cm * 0.5),
                    (wb_half_w * 0.85, wb_height_cm * 0.5),
                ),
                notches=[((wb_half_w * 0.5, 0.0), (wb_half_w * 0.5, 0.6))],
                reference_lines=[],
            )

    return cad_panels


def build_parametric_pants_pattern(
    style: str,
    predicted_params: dict[str, float],
    measurements: BodyMeasurements,
) -> dict[str, Polygon]:
    """Génère les polygones de coupe (avec marge de couture) pour compatibilité directe."""
    cad = build_parametric_pants_cad(style, predicted_params, measurements)
    return {name: panel.cut_polygon for name, panel in cad.items()}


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
