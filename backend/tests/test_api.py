from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config
from app.main import app
import app.main as main_module
from app.services.storage import create_scan_record, save_prediction


@pytest.fixture()
def client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    settings = config.settings
    settings.uploads_dir = tmp_path / "uploads"
    settings.results_dir = tmp_path / "results"
    settings.weights_dir = tmp_path / "weights"
    settings.model_weights = settings.weights_dir / "best.pth"
    settings.api_key = None
    settings.ensure_directories()

    monkeypatch.setattr(
        main_module,
        "load_model",
        lambda *args, **kwargs: ("stub-model", "cpu"),
    )

    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoints(client: TestClient):
    response = client.get("/health")
    payload = response.json()

    assert response.status_code == 200
    assert payload["model_loaded"] is True
    assert payload["ready"] is True


def test_upload_rejects_unsupported_extension(client: TestClient):
    response = client.post(
        "/upload",
        files={"file": ("notes.txt", b"not a scan", "text/plain")},
    )

    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_upload_requires_api_key_when_configured(client: TestClient):
    config.settings.api_key = "top-secret"

    unauthorized = client.post(
        "/upload",
        files={"file": ("image.png", b"fake-image", "image/png")},
    )
    assert unauthorized.status_code == 401

    authorized = client.post(
        "/upload",
        headers={config.settings.api_key_header: "top-secret"},
        files={"file": ("image.png", b"fake-image", "image/png")},
    )
    assert authorized.status_code == 422


def test_predict_requires_scan_token(client: TestClient):
    scan_id, scan_token, scan_dir = create_scan_record("example.png", ".png")
    np.save(scan_dir / "preprocessed.npy", np.zeros((224, 224), dtype=np.float32))
    save_prediction(
        scan_id,
        {
            "prediction": "Normal",
            "confidence": 0.95,
            "class_probabilities": {"Normal": 0.95, "Fibrosis": 0.05},
        },
    )

    forbidden = client.post(f"/predict?scan_id={scan_id}")
    assert forbidden.status_code == 403

    allowed = client.post(f"/predict?scan_id={scan_id}&scan_token={scan_token}")
    assert allowed.status_code == 200
    assert allowed.json()["cached"] is True


def test_predict_requires_api_key_when_configured(client: TestClient):
    config.settings.api_key = "top-secret"
    scan_id, scan_token, scan_dir = create_scan_record("example.png", ".png")
    np.save(scan_dir / "preprocessed.npy", np.zeros((224, 224), dtype=np.float32))
    save_prediction(
        scan_id,
        {
            "prediction": "Normal",
            "confidence": 0.95,
            "class_probabilities": {"Normal": 0.95, "Fibrosis": 0.05},
        },
    )

    unauthorized = client.post(f"/predict?scan_id={scan_id}&scan_token={scan_token}")
    assert unauthorized.status_code == 401

    authorized = client.post(
        f"/predict?scan_id={scan_id}&scan_token={scan_token}",
        headers={config.settings.api_key_header: "top-secret"},
    )
    assert authorized.status_code == 200
    assert authorized.json()["cached"] is True
