"""Schémas Pydantic de validation pour l'API PatternSewAI."""

from __future__ import annotations

from pydantic import BaseModel, Field


class MeasurementsInput(BaseModel):
    """Mensurations corporelles en centimètres."""

    waist_cm: float = Field(gt=0, description="Tour de taille (cm)")
    hip_cm: float = Field(gt=0, description="Tour de bassin / hanches (cm)")
    thigh_cm: float = Field(gt=0, description="Tour de cuisse (cm)")
    hem_cm: float = Field(gt=0, description="Tour de bas de pantalon (cm)")
    outseam_cm: float = Field(gt=0, description="Longueur latérale (cm)")
    inseam_cm: float = Field(gt=0, description="Longueur d'entrejambe (cm)")
    crotch_depth_cm: float = Field(gt=0, description="Hauteur de fourche (cm)")
    ease_cm: float = Field(default=2.0, ge=0, description="Aisance (cm)")
    seam_allowance_cm: float = Field(default=1.0, ge=0, description="Marge de couture (cm)")


class HealthResponse(BaseModel):
    """Réponse de l'endpoint de santé."""

    status: str
    prototype: str
