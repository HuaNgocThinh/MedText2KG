"""Tests for health check endpoint."""

from fastapi.testclient import TestClient

from medtext2kg.api.main import app

client = TestClient(app)


def test_health_returns_ok():
    """Verify GET /health returns status 200 and expected payload."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "medtext2kg",
        "demo_mode": True,
    }
    assert client.get("/openapi.json").json()["info"]["version"] == "1.0.0"
