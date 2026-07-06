"""
API tests. These run without any trained models on disk — the endpoints that
need one are tested against a mocked registry, and JWT auth gets bypassed with
FastAPI's dependency_overrides instead of minting real tokens.
"""
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))  # noqa: E402


def _make_client():
    from api.main import app
    return TestClient(app)


@pytest.fixture
def client():
    with _make_client() as c:
        yield c


@pytest.fixture
def auth_client():
    """Client that skips JWT verification entirely."""
    from api.main import app
    from api.auth import verify_token
    app.dependency_overrides[verify_token] = lambda: "test-user"
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def test_health_endpoint(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "models_loaded" in data
    assert "version" in data


def test_info_endpoint(client):
    response = client.get("/api/v1/info")
    assert response.status_code == 200
    data = response.json()
    assert "available_models" in data
    assert "class_names" in data


def test_root_redirects(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (301, 302, 307, 308)


def test_predict_requires_auth(client):
    # HTTPBearer returns 401 on newer fastapi, 403 on older — accept either
    payload = {"features": [0.1] * 10, "model_type": "rf"}
    response = client.post("/api/v1/predict", json=payload)
    assert response.status_code in (401, 403)


def test_predict_no_model_returns_404(auth_client):
    payload = {"features": [0.1] * 10, "model_type": "rf"}
    response = auth_client.post("/api/v1/predict", json=payload)
    assert response.status_code == 404


def test_predict_invalid_model_type(auth_client):
    payload = {"features": [0.1] * 10, "model_type": "invalid_model"}
    response = auth_client.post("/api/v1/predict", json=payload)
    assert response.status_code == 422


def test_batch_predict_no_model_returns_404(auth_client):
    payload = {"flows": [[0.1] * 10, [0.2] * 10], "model_type": "ann"}
    response = auth_client.post("/api/v1/predict/batch", json=payload)
    assert response.status_code == 404


def test_predict_with_mocked_rf(auth_client):
    # fake RF that always says benign with 90% confidence
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0])
    mock_model.predict_proba.return_value = np.array([[0.9, 0.1]])

    from api import model_registry
    original = model_registry.registry.rf
    model_registry.registry.rf = mock_model
    model_registry.registry.class_names = ["BENIGN", "DDoS"]

    try:
        payload = {"features": [0.1] * 10, "model_type": "rf"}
        response = auth_client.post("/api/v1/predict", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["label"] == "BENIGN"
        assert data["is_attack"] is False
        assert data["model_used"] == "rf"
    finally:
        # always restore the registry — other tests share the singleton
        model_registry.registry.rf = original


def test_batch_predict_with_mocked_rf(auth_client):
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0, 1, 1])

    from api import model_registry
    original = model_registry.registry.rf
    model_registry.registry.rf = mock_model
    model_registry.registry.class_names = ["BENIGN", "DDoS"]

    try:
        payload = {"flows": [[0.1] * 10, [0.5] * 10, [0.9] * 10], "model_type": "rf"}
        response = auth_client.post("/api/v1/predict/batch", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 3
        assert data["attack_count"] == 2
        assert abs(data["attack_rate"] - 0.6667) < 0.001
    finally:
        model_registry.registry.rf = original


def test_issue_token(client):
    response = client.post("/api/v1/auth/token", json={"username": "admin", "password": "ddos-demo-password"})
    assert response.status_code == 200
    data = response.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"


def test_invalid_credentials(client):
    response = client.post("/api/v1/auth/token", json={"username": "admin", "password": "wrong"})
    assert response.status_code == 401
