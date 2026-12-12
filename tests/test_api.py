"""Tests de base et d'intégration de l'API FastAPI."""

from __future__ import annotations

import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from src.api.main import app


def _png_bytes() -> bytes:
    """Génère une image PNG valide minimale en mémoire pour les tests d'upload."""
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), color=(110, 120, 130)).save(buf, format="PNG")
    return buf.getvalue()


def test_health_endpoint() -> None:
    """Vérifie que la route /health répond 200 OK."""
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "prototype": "pants-v1"}


def test_reconstruct_endpoint_and_export_downloads(tmp_path: Path, monkeypatch: object) -> None:
    """Vérifie /reconstruct avec mode fallback et le téléchargement des exports SVG/PDF/DXF."""
    monkeypatch.setattr("src.api.main.API_OUTPUTS_DIR", tmp_path / "api_out")
    client = TestClient(app)

    png_data = _png_bytes()
    files = {
        "front_image": ("front.png", png_data, "image/png"),
        "back_image": ("back.png", png_data, "image/png"),
    }
    data = {
        "waist_cm": 76.0,
        "hip_cm": 98.0,
        "thigh_cm": 58.0,
        "hem_cm": 40.0,
        "outseam_cm": 102.0,
        "inseam_cm": 76.0,
        "crotch_depth_cm": 26.0,
        "allow_fallback": "true",
    }
    response = client.post("/reconstruct", files=files, data=data)
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["files"] == {"front": "front.png", "back": "back.png"}
    assert {"Lfront", "Rfront", "Lback", "Rback"}.issubset(payload["panels"].keys())

    for fmt in ("svg", "pdf", "dxf"):
        dl = client.get(payload["exports"][fmt])
        assert dl.status_code == 200
        assert len(dl.content) > 0


def test_reconstruct_rejects_invalid_image(tmp_path: Path, monkeypatch: object) -> None:
    """Vérifie qu'un fichier non-image renvoie une erreur HTTP 400."""
    monkeypatch.setattr("src.api.main.API_OUTPUTS_DIR", tmp_path / "api_out")
    client = TestClient(app)

    files = {
        "front_image": ("front.png", b"not-an-image", "image/png"),
        "back_image": ("back.png", b"not-an-image", "image/png"),
    }
    data = {
        "waist_cm": 76.0,
        "hip_cm": 98.0,
        "thigh_cm": 58.0,
        "hem_cm": 40.0,
        "outseam_cm": 102.0,
        "inseam_cm": 76.0,
        "crotch_depth_cm": 26.0,
        "allow_fallback": "true",
    }
    response = client.post("/reconstruct", files=files, data=data)
    assert response.status_code == 400
