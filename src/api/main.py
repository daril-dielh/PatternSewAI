"""API FastAPI pour la reconstruction et personnalisation de patrons de pantalons."""

from __future__ import annotations

from typing import Annotated

from fastapi import FastAPI, File, Form, UploadFile

from src.api.schemas import HealthResponse, MeasurementsInput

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
) -> dict[str, object]:
    """Point d'entrée principal : reçoit 2 images + mensurations et retourne le résultat."""
    measurements = MeasurementsInput(
        waist_cm=waist_cm,
        hip_cm=hip_cm,
        thigh_cm=thigh_cm,
        hem_cm=hem_cm,
        outseam_cm=outseam_cm,
        inseam_cm=inseam_cm,
        crotch_depth_cm=crotch_depth_cm,
    )
    # État prototype : les entrées sont validées par Pydantic ; l'appel au pipeline
    # vision (predict_from_images) + géométrie/export sera branché ici.
    return {
        "status": "accepted",
        "files": {
            "front": front_image.filename,
            "back": back_image.filename,
        },
        "measurements": measurements.model_dump(),
        "message": "Pipeline reconstruction + export prêt à être connecté.",
    }
