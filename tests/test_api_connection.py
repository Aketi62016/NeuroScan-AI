"""Connection, authentication, and image-validation tests for the NeuroScan AI FastAPI backend.

Run with:
    NEUROSCAN_API_KEY=test-key pytest tests/test_api_connection.py -v
"""
from __future__ import annotations

import base64
import io

import pytest


def _skip_if_no_fastapi():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    pytest.importorskip("PIL")
    pytest.importorskip("numpy")


def _make_jpeg_b64(rgb_tuple=(135, 135, 135), size=(128, 128), draw_circle=True) -> str:
    from PIL import Image, ImageDraw

    img = Image.new("RGB", size, (10, 10, 10))
    if draw_circle:
        draw = ImageDraw.Draw(img)
        draw.ellipse((24, 18, size[0] - 24, size[1] - 18), fill=rgb_tuple)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_health_endpoint_open():
    _skip_if_no_fastapi()
    from fastapi.testclient import TestClient
    from backend.main import app

    client = TestClient(app)
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["ok"] is True
    assert "apiKeyConfigured" in body
    assert "cnnWeightsPresent" in body


def test_protected_endpoint_rejects_missing_or_wrong_key(monkeypatch):
    _skip_if_no_fastapi()
    from fastapi.testclient import TestClient
    from backend.main import app

    monkeypatch.setenv("NEUROSCAN_API_KEY", "unit-test-secret-key-12345")
    client = TestClient(app)
    payload = {"imageBase64": _make_jpeg_b64()}

    assert client.post("/api/v1/validate", json=payload).status_code == 401
    assert client.post("/api/v1/validate", json=payload, headers={"X-API-Key": "wrong"}).status_code == 401


def test_protected_endpoint_503_when_key_unset(monkeypatch):
    _skip_if_no_fastapi()
    from fastapi.testclient import TestClient
    from backend.main import app

    monkeypatch.delenv("NEUROSCAN_API_KEY", raising=False)
    client = TestClient(app)
    res = client.post("/api/v1/validate", json={"imageBase64": _make_jpeg_b64()})
    assert res.status_code == 503


def test_validate_accepts_grayscale_mri_like_and_rejects_color_photo(monkeypatch):
    _skip_if_no_fastapi()
    from fastapi.testclient import TestClient
    from backend.main import app

    key = "unit-test-secret-key-12345"
    monkeypatch.setenv("NEUROSCAN_API_KEY", key)
    client = TestClient(app)

    ok_res = client.post(
        "/api/v1/validate",
        json={"imageBase64": _make_jpeg_b64(rgb_tuple=(135, 135, 135))},
        headers={"X-API-Key": key},
    )
    assert ok_res.status_code == 200
    assert ok_res.json()["valid"] is True

    color_res = client.post(
        "/api/v1/validate",
        json={"imageBase64": _make_jpeg_b64(rgb_tuple=(220, 120, 60))},
        headers={"X-API-Key": key},
    )
    assert color_res.status_code == 400

    corrupt_res = client.post(
        "/api/v1/validate",
        json={"imageBase64": base64.b64encode(b"not-an-image" * 30).decode("ascii")},
        headers={"X-API-Key": key},
    )
    assert corrupt_res.status_code == 400


def test_classify_reports_missing_weights_honestly(monkeypatch):
    _skip_if_no_fastapi()
    from fastapi.testclient import TestClient
    from backend import main

    key = "unit-test-secret-key-12345"
    monkeypatch.setenv("NEUROSCAN_API_KEY", key)
    client = TestClient(main.app)

    if not main.CNN_WEIGHTS_PATH.exists():
        res = client.post(
            "/api/v1/classify",
            json={"imageBase64": _make_jpeg_b64()},
            headers={"X-API-Key": key},
        )
        assert res.status_code == 503
