"""Tests unitaires du moteur géométrique et de l'export."""

from __future__ import annotations

from pathlib import Path

import ezdxf

from src.geometry.builder import build_pattern_polygons
from src.geometry.exporter import export_dxf, export_pdf, export_svg
from src.geometry.parser import PanelSpec, PatternSpecification, load_specification
from src.geometry.personalize import apply_seam_allowance


def test_build_and_export_synthetic_panel(tmp_path: Path) -> None:
    """Construit un panneau minimal, ajoute une marge et vérifie les exports SVG/DXF."""
    spec = PatternSpecification(
        panels={
            "Lfront": PanelSpec(
                name="Lfront",
                vertices=[[0.0, 0.0], [20.0, 0.0], [20.0, -90.0], [0.0, -90.0]],
                edges=[],
                translation=[0.0, 0.0, 0.0],
                rotation=[0.0, 0.0, 0.0],
            )
        },
        parameters={},
        parameter_order=[],
    )
    polygons = build_pattern_polygons(spec)
    assert polygons["Lfront"].is_valid
    assert polygons["Lfront"].area > 0

    with_margin = {"Lfront": apply_seam_allowance(polygons["Lfront"], 1.0)}
    assert with_margin["Lfront"].area > polygons["Lfront"].area

    svg_file = export_svg(with_margin, tmp_path / "pattern.svg")
    dxf_file = export_dxf(with_margin, tmp_path / "pattern.dxf")
    pdf_file = export_pdf(with_margin, tmp_path / "pattern.pdf")
    assert svg_file.is_file()
    assert dxf_file.is_file()
    assert pdf_file.is_file() and pdf_file.stat().st_size > 0

    # Chaque pièce doit être sur son propre layer DXF déclaré dans le fichier.
    doc = ezdxf.readfile(dxf_file)
    assert "Lfront" in [layer.dxf.name for layer in doc.layers]
    assert {entity.dxf.layer for entity in doc.modelspace()} == {"Lfront"}


def test_load_real_specification_if_present() -> None:
    """Valide la lecture d'un fichier specification.json du dataset local si présent."""
    sample_spec = (
        Path(__file__).resolve().parents[1]
        / "pants_straight_sides_1000"
        / "pants_straight_sides_02LK7BEVSJ"
        / "specification.json"
    )
    if not sample_spec.is_file():
        return

    spec = load_specification(sample_spec)
    polygons = build_pattern_polygons(spec)
    assert {"Lfront", "Rfront", "Lback", "Rback"}.issubset(polygons.keys())
    assert all(poly.is_valid and poly.area > 0 for poly in polygons.values())
