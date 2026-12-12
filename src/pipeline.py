"""Orchestration complète : prédiction bi-vue -> patron 2D personnalisé -> exports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.geometry.exporter import export_dxf, export_pdf, export_svg
from src.geometry.parametric import build_parametric_pants_pattern, summarize_pattern_panels
from src.geometry.personalize import BodyMeasurements
from src.vision.predict import predict_from_images


def reconstruct_pattern_pipeline(
    front_path: Path,
    back_path: Path,
    measurements: BodyMeasurements,
    output_dir: Path,
    checkpoint_path: Path | None = None,
    allow_fallback: bool = False,
) -> dict[str, Any]:
    """Exécute la chaîne hybride complète et écrit les exports SVG, PDF et DXF."""
    prediction = predict_from_images(
        front_path=front_path,
        back_path=back_path,
        checkpoint_path=checkpoint_path,
        allow_fallback=allow_fallback,
    )
    polygons = build_parametric_pants_pattern(
        style=prediction["style"],
        predicted_params=prediction["parameters"],
        measurements=measurements,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    svg_path = export_svg(polygons, output_dir / "pattern.svg")
    pdf_path = export_pdf(polygons, output_dir / "pattern.pdf")
    dxf_path = export_dxf(polygons, output_dir / "pattern.dxf")

    return {
        "prediction": prediction,
        "polygons": polygons,
        "panels": summarize_pattern_panels(polygons),
        "exports": {
            "svg": svg_path,
            "pdf": pdf_path,
            "dxf": dxf_path,
        },
    }
