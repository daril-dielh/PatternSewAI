"""Exportation des patrons reconstruits aux formats SVG, PDF et DXF."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import ezdxf
import svgwrite
from reportlab.pdfgen import canvas as pdf_canvas
from shapely.geometry import Polygon


def export_svg(
    polygons: dict[str, Polygon],
    output_path: Path,
    seam_polygons: dict[str, Polygon] | None = None,
    cad_panels: dict[str, Any] | None = None,
) -> Path:
    """Exporte les pièces de patron vers un fichier vectoriel SVG (coupe + couture + droit-fil)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drawing = svgwrite.Drawing(str(output_path), profile="full")

    offset_x = 0.0
    for name, poly in polygons.items():
        if poly.is_empty:
            continue
        minx, miny, maxx, maxy = poly.bounds
        shift_x = offset_x - minx
        shift_y = -miny

        # Ligne de coupe extérieure (trait plein).
        points = [(x + shift_x, y + shift_y) for x, y in poly.exterior.coords]
        drawing.add(drawing.polygon(points=points, fill="none", stroke="#111827", stroke_width=0.7))

        # Ligne de couture intérieure (pointillés) si fournie.
        seam = seam_polygons.get(name) if seam_polygons else None
        if seam is not None and not seam.is_empty:
            seam_pts = [(x + shift_x, y + shift_y) for x, y in seam.exterior.coords]
            drawing.add(
                drawing.polygon(
                    points=seam_pts,
                    fill="none",
                    stroke="#0f766e",
                    stroke_width=0.45,
                    stroke_dasharray="3,2",
                )
            )

        # Droit-fil et crans si les métadonnées CAO sont disponibles.
        cad = cad_panels.get(name) if cad_panels else None
        if cad is not None:
            g0, g1 = cad.grainline
            drawing.add(
                drawing.line(
                    start=(g0[0] + shift_x, g0[1] + shift_y),
                    end=(g1[0] + shift_x, g1[1] + shift_y),
                    stroke="#2563eb",
                    stroke_width=0.4,
                )
            )
            for n0, n1 in cad.notches:
                drawing.add(
                    drawing.line(
                        start=(n0[0] + shift_x, n0[1] + shift_y),
                        end=(n1[0] + shift_x, n1[1] + shift_y),
                        stroke="#dc2626",
                        stroke_width=0.5,
                    )
                )

        drawing.add(
            drawing.text(
                name,
                insert=(shift_x + (maxx - minx) / 2, (maxy - miny) / 2),
                text_anchor="middle",
                font_size="5px",
            )
        )
        offset_x += (maxx - minx) + 10.0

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
) -> Path:
    """Exporte un aperçu PDF des pièces de patron (contours mis à l'échelle de la page)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    page_width, page_height = 595.0, 842.0  # A4 en points
    margin = 40.0
    usable_w = page_width - 2 * margin
    usable_h = page_height - 2 * margin - 30.0  # place pour le titre

    nonempty = {n: p for n, p in polygons.items() if not p.is_empty}
    total_w = sum((p.bounds[2] - p.bounds[0]) + 10.0 for p in nonempty.values())
    max_h = max(((p.bounds[3] - p.bounds[1]) for p in nonempty.values()), default=0.0)
    scale = min(usable_w / total_w, usable_h / max_h) if total_w > 0 and max_h > 0 else 1.0

    c = pdf_canvas.Canvas(str(output_path), pagesize=(page_width, page_height))
    c.setTitle("PatternSewAI - Patron Pantalon")
    c.drawString(margin, page_height - margin, f"PatternSewAI - {len(polygons)} pieces")

    offset_x = margin
    for name, poly in nonempty.items():
        minx, miny, maxx, maxy = poly.bounds
        path = c.beginPath()
        for i, (x, y) in enumerate(poly.exterior.coords):
            px = offset_x + (x - minx) * scale
            py = margin + (y - miny) * scale
            path.moveTo(px, py) if i == 0 else path.lineTo(px, py)
        path.close()
        c.setStrokeColorRGB(0.07, 0.09, 0.15)
        c.setFillColorRGB(0.97, 0.98, 0.99)
        c.drawPath(path, stroke=1, fill=1)

        seam = seam_polygons.get(name) if seam_polygons else None
        if seam is not None and not seam.is_empty:
            c.saveState()
            c.setDash(3, 2)
            c.setStrokeColorRGB(0.06, 0.46, 0.43)
            spath = c.beginPath()
            for i, (x, y) in enumerate(seam.exterior.coords):
                px = offset_x + (x - minx) * scale
                py = margin + (y - miny) * scale
                spath.moveTo(px, py) if i == 0 else spath.lineTo(px, py)
            spath.close()
            c.drawPath(spath, stroke=1, fill=0)
            c.restoreState()

        c.setFillColorRGB(0, 0, 0)
        c.drawCentredString(
            offset_x + (maxx - minx) * scale / 2,
            margin + (maxy - miny) * scale + 5,
            name,
        )
        offset_x += ((maxx - minx) + 10.0) * scale

    c.showPage()
    c.save()
    return output_path
