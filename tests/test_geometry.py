"""Tests unitaires du moteur géométrique et de l'export."""

from __future__ import annotations

from pathlib import Path

import ezdxf

from src.geometry.builder import build_pattern_polygons
from src.geometry.exporter import export_dxf, export_pdf, export_svg
from src.geometry.parametric import (
    build_parametric_pants_cad,
    build_parametric_pants_pattern,
    classify_garment_length,
    layout_cad_panels,
    summarize_pattern_panels,
)
from src.geometry.parser import PanelSpec, PatternSpecification, load_specification
from src.geometry.personalize import BodyMeasurements, apply_seam_allowance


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


def test_build_parametric_pants_pattern_both_styles(tmp_path: Path) -> None:
    """Vérifie la génération 2D paramétrique avec et sans ceinture puis export."""
    measurements = BodyMeasurements(
        waist_cm=76.0,
        hip_cm=98.0,
        thigh_cm=58.0,
        hem_cm=40.0,
        outseam_cm=102.0,
        inseam_cm=76.0,
        crotch_depth_cm=26.0,
        ease_cm=2.0,
        seam_allowance_cm=1.0,
    )

    no_wb = build_parametric_pants_pattern(
        "pants_straight_sides",
        {"length": 10.0, "crotch_depth": 1.0, "low_wideness": 0.0},
        measurements,
    )
    assert set(no_wb) == {"Lfront", "Rfront", "Lback", "Rback"}
    assert all(poly.is_valid and poly.area > 0 for poly in no_wb.values())

    with_wb = build_parametric_pants_pattern(
        "wb_pants_straight",
        {"length": 0.0, "crotch_depth": 0.0, "low_wideness": 0.9, "wb_thickness": 1.2},
        measurements,
    )
    assert set(with_wb) == {"Lfront", "Rfront", "Lback", "Rback", "wb_front", "wb_back"}
    assert all(poly.is_valid and poly.area > 0 for poly in with_wb.values())

    summary = summarize_pattern_panels(with_wb)
    assert summary["Lback"]["width_cm"] > summary["Lfront"]["width_cm"]
    svg_out = export_svg(with_wb, tmp_path / "parametric.svg")
    assert svg_out.is_file() and svg_out.stat().st_size > 0


def test_parametric_cad_varies_visibly_with_ai_parameters() -> None:
    """Vérifie que deux prédictions IA distinctes produisent des coupes distinctes."""
    measurements = BodyMeasurements(
        waist_cm=76.0,
        hip_cm=98.0,
        thigh_cm=58.0,
        hem_cm=40.0,
        outseam_cm=102.0,
        inseam_cm=76.0,
        crotch_depth_cm=26.0,
        ease_cm=2.0,
        seam_allowance_cm=1.0,
    )
    slim_cad = build_parametric_pants_cad(
        "wb_pants_straight",
        {
            "length": -15.0,
            "crotch_depth": -5.0,
            "low_wideness": 0.4,
            "wideness": 1.2,
            "wb_thickness": 0.8,
        },
        measurements,
    )
    wide_cad = build_parametric_pants_cad(
        "wb_pants_straight",
        {
            "length": 25.0,
            "crotch_depth": 3.0,
            "low_wideness": 1.2,
            "wideness": 1.7,
            "wb_thickness": 1.6,
        },
        measurements,
    )
    assert wide_cad["Lfront"].cut_polygon.area > slim_cad["Lfront"].cut_polygon.area
    assert wide_cad["wb_front"].cut_polygon.area > slim_cad["wb_front"].cut_polygon.area
    assert len(wide_cad["Lback"].notches) >= 2
    assert wide_cad["Lfront"].cut_polygon.area > wide_cad["Lfront"].seam_polygon.area


def test_short_vs_trouser_distinct_geometry() -> None:
    """Vérifie qu'un short prédit produit un patron court distinct d'un pantalon long."""
    measurements = BodyMeasurements(
        waist_cm=76.0,
        hip_cm=98.0,
        thigh_cm=58.0,
        hem_cm=40.0,
        outseam_cm=102.0,
        inseam_cm=76.0,
        crotch_depth_cm=26.0,
        ease_cm=2.0,
        seam_allowance_cm=1.0,
    )
    short_params = {"length": -18.0, "crotch_depth": 0.0, "low_wideness": 0.0}
    long_params = {"length": 42.0, "crotch_depth": 0.0, "low_wideness": 0.0}

    assert classify_garment_length(short_params) == "short"
    assert classify_garment_length(long_params) == "pantalon"

    short_cad = build_parametric_pants_cad("pants_straight_sides", short_params, measurements)
    long_cad = build_parametric_pants_cad("pants_straight_sides", long_params, measurements)

    short_h = short_cad["Lfront"].cut_polygon.bounds[3] - short_cad["Lfront"].cut_polygon.bounds[1]
    long_h = long_cad["Lfront"].cut_polygon.bounds[3] - long_cad["Lfront"].cut_polygon.bounds[1]

    assert short_h < 45.0
    assert long_h > 95.0
    assert all(label != "Genou" for label, _, _ in short_cad["Lfront"].reference_lines)
    assert any(label == "Genou" for label, _, _ in long_cad["Lfront"].reference_lines)


def test_hem_is_flat_and_layout_separates_waistbands(tmp_path: Path) -> None:
    """Vérifie que l'ourlet est bien horizontal (pas en pointe) et que la ceinture est en rangée basse."""
    measurements = BodyMeasurements(
        waist_cm=76.0,
        hip_cm=98.0,
        thigh_cm=58.0,
        hem_cm=40.0,
        outseam_cm=102.0,
        inseam_cm=76.0,
        crotch_depth_cm=26.0,
        ease_cm=2.0,
        seam_allowance_cm=1.0,
    )
    for params in (
        {
            "length": 42.0,
            "crotch_depth": 0.0,
            "low_wideness": 0.8,
            "wideness": 1.4,
            "wb_thickness": 1.2,
        },
        {
            "length": 5.0,
            "crotch_depth": 1.0,
            "low_wideness": 0.6,
            "wideness": 1.3,
            "wb_thickness": 1.0,
        },
        {
            "length": -18.0,
            "crotch_depth": 0.0,
            "low_wideness": 0.4,
            "wideness": 1.2,
            "wb_thickness": 1.0,
        },
    ):
        cad = build_parametric_pants_cad("wb_pants_straight", params, measurements)
        for leg_name in ("Lfront", "Rfront", "Lback", "Rback"):
            hem_pts = [x for x, y in cad[leg_name].seam_polygon.exterior.coords if abs(y) < 1e-6]
            assert len(hem_pts) >= 2
            assert max(hem_pts) - min(hem_pts) >= 12.0

        placements, _, _ = layout_cad_panels(cad)
        by_name = {p.name: p for p in placements}
        assert by_name["wb_front"].shift_y < by_name["Lfront"].shift_y

        polys = {k: v.cut_polygon for k, v in cad.items()}
        seams = {k: v.seam_polygon for k, v in cad.items()}
        svg_path = export_svg(polys, tmp_path / "cad.svg", seam_polygons=seams, cad_panels=cad)
        pdf_path = export_pdf(polys, tmp_path / "cad.pdf", seam_polygons=seams, cad_panels=cad)
        assert "viewBox=" in svg_path.read_text(encoding="utf-8")
        assert pdf_path.stat().st_size > 0
