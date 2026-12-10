"""Exportation des patrons reconstruits aux formats SVG, PDF et DXF."""

from __future__ import annotations

from pathlib import Path

import ezdxf
import svgwrite
from reportlab.pdfgen import canvas as pdf_canvas
from shapely.geometry import Polygon


def export_svg(polygons: dict[str, Polygon], output_path: Path) -> Path:
    """Exporte les pièces de patron vers un fichier vectoriel SVG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drawing = svgwrite.Drawing(str(output_path), profile="tiny")

    offset_x = 0.0
    for name, poly in polygons.items():
        if poly.is_empty:
            continue
        minx, miny, maxx, maxy = poly.bounds
        shift_x = offset_x - minx
        shift_y = -miny
        points = [(x + shift_x, y + shift_y) for x, y in poly.exterior.coords]
        drawing.add(drawing.polygon(points=points, fill="none", stroke="black", stroke_width=0.5))
        drawing.add(drawing.text(name, insert=(shift_x + (maxx - minx) / 2, (maxy - miny) / 2)))
        offset_x += (maxx - minx) + 10.0

    drawing.save()
    return output_path


def export_dxf(polygons: dict[str, Polygon], output_path: Path) -> Path:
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
        offset_x += (maxx - minx) + 10.0

    doc.saveas(output_path)
    return output_path


def export_pdf(polygons: dict[str, Polygon], output_path: Path) -> Path:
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
        c.setStrokeColorRGB(0, 0, 0)
        c.setFillColorRGB(1, 1, 1)
        c.drawPath(path, stroke=1, fill=1)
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
