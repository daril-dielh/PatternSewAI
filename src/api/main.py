"""API FastAPI pour la reconstruction et personnalisation de patrons de pantalons."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import UnidentifiedImageError

from src.api.schemas import HealthResponse, MeasurementsInput
from src.geometry.personalize import BodyMeasurements
from src.pipeline import reconstruct_pattern_pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[2]
API_OUTPUTS_DIR = PROJECT_ROOT / "outputs" / "api"

app = FastAPI(title="PatternSewAI API", version="0.1.0")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Vérifie que le service API est opérationnel."""
    return HealthResponse(status="ok", prototype="pants-v1")


@app.post("/reconstruct")
async def reconstruct_pattern(
    front_image: Annotated[UploadFile, File()],
    back_image: Annotated[UploadFile, File()],
    waist_cm: Annotated[float, Form()],
    hip_cm: Annotated[float, Form()],
    thigh_cm: Annotated[float, Form()],
    hem_cm: Annotated[float, Form()],
    outseam_cm: Annotated[float, Form()],
    inseam_cm: Annotated[float, Form()],
    crotch_depth_cm: Annotated[float, Form()],
    ease_cm: Annotated[float, Form()] = 2.0,
    seam_allowance_cm: Annotated[float, Form()] = 1.0,
    allow_fallback: Annotated[bool, Form()] = False,
) -> dict[str, object]:
    """Reçoit 2 vues + mensurations, prédit le style et génère les exports SVG/PDF/DXF."""
    validated = MeasurementsInput(
        waist_cm=waist_cm,
        hip_cm=hip_cm,
        thigh_cm=thigh_cm,
        hem_cm=hem_cm,
        outseam_cm=outseam_cm,
        inseam_cm=inseam_cm,
        crotch_depth_cm=crotch_depth_cm,
        ease_cm=ease_cm,
        seam_allowance_cm=seam_allowance_cm,
    )
    measurements = BodyMeasurements(**validated.model_dump())

    job_id = uuid.uuid4().hex[:12]
    job_dir = API_OUTPUTS_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    front_path = job_dir / "front.png"
    back_path = job_dir / "back.png"
    front_path.write_bytes(await front_image.read())
    back_path.write_bytes(await back_image.read())

    try:
        result = reconstruct_pattern_pipeline(
            front_path=front_path,
            back_path=back_path,
            measurements=measurements,
            output_dir=job_dir,
            allow_fallback=allow_fallback,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Image invalide : {exc}") from exc

    return {
        "status": "ok",
        "job_id": job_id,
        "files": {
            "front": front_image.filename,
            "back": back_image.filename,
        },
        "prediction": result["prediction"],
        "measurements": validated.model_dump(),
        "panels": result["panels"],
        "exports": {fmt: f"/exports/{job_id}/{fmt}" for fmt in ("svg", "pdf", "dxf")},
    }


@app.get("/exports/{job_id}/{fmt}")
def download_export(job_id: str, fmt: Literal["svg", "pdf", "dxf"]) -> FileResponse:
    """Télécharge un patron exporté (SVG, PDF ou DXF) généré par `/reconstruct`."""
    if not job_id.isalnum():
        raise HTTPException(status_code=400, detail="Identifiant de tâche invalide.")
    file_path = API_OUTPUTS_DIR / job_id / f"pattern.{fmt}"
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Fichier export introuvable.")
    media_types = {
        "svg": "image/svg+xml",
        "pdf": "application/pdf",
        "dxf": "application/dxf",
    }
    return FileResponse(path=file_path, media_type=media_types[fmt], filename=f"pattern.{fmt}")
