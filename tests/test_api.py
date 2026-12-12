"""Tests de base de l'API FastAPI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.main import app


def test_health_endpoint() -> None:
    """Vérifie que la route /health répond 200 OK."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "prototype": "pants-v1"}


def test_reconstruct_endpoint_validates_inputs() -> None:
    """Vérifie que /reconstruct accepte 2 images et des mensurations valides."""
    client = TestClient(app)
    files = {
        "front_image": ("front.png", b"fake-png-front", "image/png"),
        "back_image": ("back.png", b"fake-png-back", "image/png"),
    }
    data = {
        "waist_cm": 76.0,
        "hip_cm": 98.0,
        "thigh_cm": 58.0,
        "hem_cm": 40.0,
        "outseam_cm": 102.0,
        "inseam_cm": 76.0,
        "crotch_depth_cm": 26.0,
    }
    response = client.post("/reconstruct", files=files, data=data)
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "accepted"
    assert payload["files"] == {"front": "front.png", "back": "back.png"}
    assert payload["measurements"]["waist_cm"] == 76.0
