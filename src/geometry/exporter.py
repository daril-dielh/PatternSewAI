"""Exportation des patrons reconstruits aux formats SVG, PDF et DXF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ezdxf
import svgwrite
from reportlab.pdfgen import canvas as pdf_canvas
from shapely.geometry import Polygon

from src.geometry.parametric import layout_cad_panels

_ROLE_STYLE: dict[str, tuple[str, str]] = {
    "front": ("#1e3a8a", "#dbeafe"),
    "back": ("#0f766e", "#ccfbf1"),
    "waistband": ("#b45309", "#fef3c7"),
}


def _hex_to_rgb01(hex_color: str) -> tuple[float, float, float]:
    """Convertit une couleur hex (#rrggbb) en triplet RGB [0, 1] pour ReportLab."""
    value = hex_color.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _best_label_position(
    poly: Polygon,
    cad: Any | None,
) -> tuple[float, float]:
    """Choisit une position (x, y) au centre de la plus grande zone libre entre repères."""
    minx, miny, maxx, maxy = poly.bounds
    cx = (minx + maxx) / 2.0
    if cad is None:
        return cx, (miny + maxy) / 2.0
    x_center = float(cad.grainline[0][0])
    y_low = miny + 1.5
    y_high = maxy - 3.0
    ref_ys = sorted(p_a[1] for _, p_a, _ in cad.reference_lines if y_low < p_a[1] < y_high)
    bands = list(zip([y_low, *ref_ys], [*ref_ys, y_high], strict=True))
    best_low, best_high = max(bands, key=lambda b: b[1] - b[0])
    return x_center, (best_low + best_high) / 2.0


def _simple_row_layout(
    polygons: dict[str, Polygon],
    gap_x: float = 10.0,
) -> tuple[list[tuple[str, float, float, float, float]], float, float]:
    """Dispose des polygones sur une rangée unique quand aucun PanelCAD n'est fourni."""
    items: list[tuple[str, float, float, float, float]] = []
    offset_x = 0.0
    max_h = 0.0
    for name, poly in polygons.items():
        if poly.is_empty:
            continue
        minx, miny, maxx, maxy = poly.bounds
        w, h = maxx - minx, maxy - miny
        items.append((name, offset_x - minx, -miny, w, h))
        offset_x += w + gap_x
        max_h = max(max_h, h)
    total_w = max(offset_x - gap_x, 0.0)
    return items, total_w, max_h


def export_svg(
    polygons: dict[str, Polygon],
    output_path: Path,
    seam_polygons: dict[str, Polygon] | None = None,
    cad_panels: dict[str, Any] | None = None,
) -> Path:
    """Exporte les pièces de patron vers un fichier SVG orienté droit (repère y vers le haut)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if cad_panels:
        placed_cad, total_w, total_h = layout_cad_panels(cad_panels)
        placements = [(p.name, p.shift_x, p.shift_y, p.width_cm, p.height_cm) for p in placed_cad]
    else:
        placements, total_w, total_h = _simple_row_layout(polygons)

    margin = 10.0
    legend_h = 12.0 if cad_panels else 0.0
    canvas_w = max(total_w + 2 * margin, 40.0)
    canvas_h = max(total_h + 2 * margin + legend_h, 40.0)

    def _to_svg(x: float, y: float, shift_x: float, shift_y: float) -> tuple[float, float]:
        # Inverse l'axe Y pour que la taille soit en haut et l'ourlet en bas dans les visionneuses.
        return margin + x + shift_x, margin + (total_h - (y + shift_y))

    drawing = svgwrite.Drawing(
        str(output_path),
        size=(f"{canvas_w:.1f}mm", f"{canvas_h:.1f}mm"),
        viewBox=f"0 0 {canvas_w:.2f} {canvas_h:.2f}",
        profile="full",
    )
    drawing.add(
        drawing.rect(insert=(0, 0), size=(canvas_w, canvas_h), fill="#ffffff", stroke="none")
    )

    # Flèches réutilisables pour les lignes de droit-fil.
    marker_end = drawing.marker(insert=(5, 3), size=(6, 6), orient="auto")
    marker_end.add(drawing.path(d="M0,0 L6,3 L0,6 Z", fill="#2563eb"))
    marker_start = drawing.marker(insert=(1, 3), size=(6, 6), orient="auto")
    marker_start.add(drawing.path(d="M6,0 L0,3 L6,6 Z", fill="#2563eb"))
    drawing.defs.add(marker_end)
    drawing.defs.add(marker_start)

    for name, shift_x, shift_y, width_cm, height_cm in placements:
        poly = polygons.get(name)
        if poly is None or poly.is_empty:
            continue
        cad = cad_panels.get(name) if cad_panels else None
        stroke, fill = (
            _ROLE_STYLE.get(cad.role, ("#111827", "#f3f4f6")) if cad else ("#111827", "#f3f4f6")
        )

        # Ligne de coupe extérieure (trait plein) + remplissage doux.
        points = [_to_svg(x, y, shift_x, shift_y) for x, y in poly.exterior.coords]
        drawing.add(
            drawing.polygon(
                points=points,
                fill=fill,
                fill_opacity=0.45,
                stroke=stroke,
                stroke_width=0.65,
            )
        )

        # Ligne de couture intérieure (pointillés).
        seam = seam_polygons.get(name) if seam_polygons else None
        if seam is not None and not seam.is_empty:
            seam_pts = [_to_svg(x, y, shift_x, shift_y) for x, y in seam.exterior.coords]
            drawing.add(
                drawing.polygon(
                    points=seam_pts,
                    fill="none",
                    stroke=stroke,
                    stroke_width=0.35,
                    stroke_dasharray="2.2,1.5",
                )
            )

        if cad is not None:
            for ref_label, p_a, p_b in cad.reference_lines:
                a_pt = _to_svg(p_a[0], p_a[1], shift_x, shift_y)
                b_pt = _to_svg(p_b[0], p_b[1], shift_x, shift_y)
                drawing.add(
                    drawing.line(
                        start=a_pt,
                        end=b_pt,
                        stroke="#6b7280",
                        stroke_width=0.25,
                        stroke_dasharray="1.0,1.2",
                    )
                )
                drawing.add(
                    drawing.text(
                        ref_label,
                        insert=(a_pt[0] + 1.4, a_pt[1] - 0.9),
                        font_size="2.3px",
                        fill="#4b5563",
                        font_family="sans-serif",
                    )
                )

            g0, g1 = cad.grainline
            g0_svg = _to_svg(g0[0], g0[1], shift_x, shift_y)
            g1_svg = _to_svg(g1[0], g1[1], shift_x, shift_y)
            grain = drawing.line(
                start=g0_svg,
                end=g1_svg,
                stroke="#2563eb",
                stroke_width=0.35,
            )
            grain.set_markers((marker_start, False, marker_end))
            drawing.add(grain)

            for n0, n1 in cad.notches:
                drawing.add(
                    drawing.line(
                        start=_to_svg(n0[0], n0[1], shift_x, shift_y),
                        end=_to_svg(n1[0], n1[1], shift_x, shift_y),
                        stroke="#dc2626",
                        stroke_width=0.5,
                    )
                )

        minx, _, maxx, maxy = poly.bounds
        cx_world = (minx + maxx) / 2.0
        if cad is not None and cad.role == "waistband":
            label_x, label_y = _to_svg(cx_world, maxy + 2.2, shift_x, shift_y)
            drawing.add(
                drawing.text(
                    f"{name} ({width_cm:.1f} × {height_cm:.1f} cm)",
                    insert=(label_x, label_y),
                    text_anchor="middle",
                    font_size="3.1px",
                    font_weight="bold",
                    fill="#111827",
                    font_family="sans-serif",
                )
            )
        else:
            lx_world, ly_world = _best_label_position(poly, cad)
            label_x, label_y = _to_svg(lx_world, ly_world, shift_x, shift_y)
            drawing.add(
                drawing.text(
                    name,
                    insert=(label_x, label_y - 0.8),
                    text_anchor="middle",
                    font_size="3.4px",
                    font_weight="bold",
                    fill="#111827",
                    font_family="sans-serif",
                )
            )
            drawing.add(
                drawing.text(
                    f"{width_cm:.1f} × {height_cm:.1f} cm",
                    insert=(label_x, label_y + 2.6),
                    text_anchor="middle",
                    font_size="2.6px",
                    fill="#374151",
                    font_family="sans-serif",
                )
            )

    if cad_panels:
        ly = canvas_h - 4.5
        drawing.add(
            drawing.text(
                "Bleu : Devant  |  Vert : Dos  |  Ambre : Ceinture  |  Pointillés : Ligne de couture  |  Flèche bleue : Droit-fil  |  Rouge : Crans",
                insert=(canvas_w / 2.0, ly),
                text_anchor="middle",
                font_size="2.6px",
                fill="#4b5563",
                font_family="sans-serif",
            )
        )

    drawing.save()
    return output_path


def export_dxf(
    polygons: dict[str, Polygon],
    output_path: Path,
    seam_polygons: dict[str, Polygon] | None = None,
) -> Path:
    """Exporte les pièces de patron vers un fichier DXF pour CAO textile."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()

    offset_x = 0.0
    for name, poly in polygons.items():
        if poly.is_empty:
            continue
        if name not in doc.layers:
            doc.layers.add(name)
        minx, miny, maxx, _ = poly.bounds
        shift_x = offset_x - minx
        points = [(x + shift_x, y - miny) for x, y in poly.exterior.coords]
        msp.add_lwpolyline(points, close=True, dxfattribs={"layer": name})

        seam = seam_polygons.get(name) if seam_polygons else None
        if seam is not None and not seam.is_empty:
            seam_layer = f"{name}_SEAM"
            if seam_layer not in doc.layers:
                doc.layers.add(seam_layer)
            seam_pts = [(x + shift_x, y - miny) for x, y in seam.exterior.coords]
            msp.add_lwpolyline(seam_pts, close=True, dxfattribs={"layer": seam_layer})

        offset_x += (maxx - minx) + 10.0

    doc.saveas(output_path)
    return output_path


def export_pdf(
    polygons: dict[str, Polygon],
    output_path: Path,
    seam_polygons: dict[str, Polygon] | None = None,
    cad_panels: dict[str, Any] | None = None,
) -> Path:
    """Exporte un aperçu PDF paysage A4 des pièces de patron avec repères CAO."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_width, page_height = 842.0, 595.0  # A4 paysage en points
    margin_x = 36.0
    margin_top = 48.0
    margin_bottom = 36.0
    usable_w = page_width - 2 * margin_x
    usable_h = page_height - margin_top - margin_bottom

    if cad_panels:
        placed_cad, total_w, total_h = layout_cad_panels(cad_panels)
        placements = [(p.name, p.shift_x, p.shift_y, p.width_cm, p.height_cm) for p in placed_cad]
    else:
        placements, total_w, total_h = _simple_row_layout(polygons)

    scale = min(usable_w / total_w, usable_h / total_h) if total_w > 0 and total_h > 0 else 1.0
    origin_x = margin_x + (usable_w - total_w * scale) / 2.0
    origin_y = margin_bottom + (usable_h - total_h * scale) / 2.0

    def _to_pdf(x: float, y: float, shift_x: float, shift_y: float) -> tuple[float, float]:
        return origin_x + (x + shift_x) * scale, origin_y + (y + shift_y) * scale

    c = pdf_canvas.Canvas(str(output_path), pagesize=(page_width, page_height))
    c.setTitle("PatternSewAI - Patron Pantalon")
    c.setFont("Helvetica-Bold", 13)
    c.setFillColorRGB(0.07, 0.09, 0.15)
    c.drawString(
        margin_x, page_height - 28.0, f"PatternSewAI — Plan de coupe ({len(placements)} pièces)"
    )
    c.setFont("Helvetica", 8.5)
    c.setFillColorRGB(0.35, 0.39, 0.45)
    c.drawRightString(
        page_width - margin_x, page_height - 28.0, "Aperçu mis à l'échelle (cotes en cm)"
    )

    for name, shift_x, shift_y, width_cm, height_cm in placements:
        poly = polygons.get(name)
        if poly is None or poly.is_empty:
            continue
        cad = cad_panels.get(name) if cad_panels else None
        stroke_hex, fill_hex = (
            _ROLE_STYLE.get(cad.role, ("#111827", "#f3f4f6")) if cad else ("#111827", "#f3f4f6")
        )
        sr, sg, sb = _hex_to_rgb01(stroke_hex)
        fr, fg, fb = _hex_to_rgb01(fill_hex)

        path = c.beginPath()
        for i, (x, y) in enumerate(poly.exterior.coords):
            px, py = _to_pdf(x, y, shift_x, shift_y)
            path.moveTo(px, py) if i == 0 else path.lineTo(px, py)
        path.close()
        c.setStrokeColorRGB(sr, sg, sb)
        c.setFillColorRGB(fr, fg, fb)
        c.setLineWidth(1.4)
        c.drawPath(path, stroke=1, fill=1)

        seam = seam_polygons.get(name) if seam_polygons else None
        if seam is not None and not seam.is_empty:
            c.saveState()
            c.setDash(3, 2)
            c.setStrokeColorRGB(sr, sg, sb)
            c.setLineWidth(0.8)
            spath = c.beginPath()
            for i, (x, y) in enumerate(seam.exterior.coords):
                px, py = _to_pdf(x, y, shift_x, shift_y)
                spath.moveTo(px, py) if i == 0 else spath.lineTo(px, py)
            spath.close()
            c.drawPath(spath, stroke=1, fill=0)
            c.restoreState()

        if cad is not None:
            c.saveState()
            c.setDash(1.5, 2)
            c.setStrokeColorRGB(0.42, 0.45, 0.50)
            c.setLineWidth(0.6)
            for ref_label, p_a, p_b in cad.reference_lines:
                ax, ay = _to_pdf(p_a[0], p_a[1], shift_x, shift_y)
                bx, by = _to_pdf(p_b[0], p_b[1], shift_x, shift_y)
                c.line(ax, ay, bx, by)
                c.setFont("Helvetica", 6.5)
                c.setFillColorRGB(0.30, 0.34, 0.40)
                c.drawString(ax + 3.0, ay + 2.5, ref_label)
            c.restoreState()

            g0, g1 = cad.grainline
            gx0, gy0 = _to_pdf(g0[0], g0[1], shift_x, shift_y)
            gx1, gy1 = _to_pdf(g1[0], g1[1], shift_x, shift_y)
            c.saveState()
            c.setStrokeColorRGB(0.15, 0.39, 0.92)
            c.setLineWidth(0.8)
            c.line(gx0, gy0, gx1, gy1)
            c.setStrokeColorRGB(0.86, 0.15, 0.15)
            c.setLineWidth(1.2)
            for n0, n1 in cad.notches:
                nx0, ny0 = _to_pdf(n0[0], n0[1], shift_x, shift_y)
                nx1, ny1 = _to_pdf(n1[0], n1[1], shift_x, shift_y)
                c.line(nx0, ny0, nx1, ny1)
            c.restoreState()

        minx, _, maxx, maxy = poly.bounds
        cx_world = (minx + maxx) / 2.0
        if cad is not None and cad.role == "waistband":
            lx, ly = _to_pdf(cx_world, maxy + 2.0, shift_x, shift_y)
            c.setFillColorRGB(0.07, 0.09, 0.15)
            c.setFont("Helvetica-Bold", 8.0)
            c.drawCentredString(lx, ly, f"{name} ({width_cm:.1f} × {height_cm:.1f} cm)")
        else:
            lx_world, ly_world = _best_label_position(poly, cad)
            lx, ly = _to_pdf(lx_world, ly_world, shift_x, shift_y)
            c.setFillColorRGB(0.07, 0.09, 0.15)
            c.setFont("Helvetica-Bold", 9.0)
            c.drawCentredString(lx, ly + 4.0, name)
            c.setFont("Helvetica", 7.2)
            c.setFillColorRGB(0.25, 0.29, 0.35)
            c.drawCentredString(lx, ly - 5.5, f"{width_cm:.1f} × {height_cm:.1f} cm")

    if cad_panels:
        c.setFont("Helvetica", 7.8)
        c.setFillColorRGB(0.35, 0.39, 0.45)
        c.drawCentredString(
            page_width / 2.0,
            16.0,
            "Bleu : Devant  |  Vert : Dos  |  Ambre : Ceinture  |  Pointillés : Ligne de couture  |  Bleu fin : Droit-fil  |  Rouge : Crans",
        )

    c.showPage()
    c.save()
    return output_path
