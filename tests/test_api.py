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
