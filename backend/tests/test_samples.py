"""
Tests for the /api/samples endpoint catalog and sample retrieval router.
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)
SAMPLE_CHIPS_DIR = Path(__file__).resolve().parents[2] / "local_data" / "sample_chips"


def test_list_samples_returns_catalog():
    """Verify GET /api/samples returns all 9 benchmark target datasets."""
    response = client.get("/api/samples")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    assert len(data) == 9

    sample_ids = {s["id"] for s in data}
    assert "ship_1" in sample_ids
    assert "iceberg_1" in sample_ids
    assert "iceberg_2" in sample_ids

    for item in data:
        assert "id" in item
        assert "title" in item
        assert item["target_type"] in {"ship", "iceberg"}
        assert item["label"] in {0, 1}
        assert isinstance(item["inc_angle"], (int, float))
        assert isinstance(item["tcr_db"], (int, float))
        assert isinstance(item["tags"], list)


@pytest.mark.skipif(
    not (SAMPLE_CHIPS_DIR / "ship_1.npz").exists(),
    reason="Sample chip ship_1.npz not present in gitignored local_data/",
)
def test_get_sample_chip_valid_ship():
    """Verify GET /api/samples/ship_1 returns complete radar chip arrays."""
    response = client.get("/api/samples/ship_1")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == "ship_1"
    assert data["target_type"] == "ship"
    assert data["label"] == 0
    assert len(data["band_1"]) == 5625
    assert len(data["band_2"]) == 5625
    assert isinstance(data["inc_angle"], float)


@pytest.mark.skipif(
    not (SAMPLE_CHIPS_DIR / "iceberg_1.npz").exists(),
    reason="Sample chip iceberg_1.npz not present in gitignored local_data/",
)
def test_get_sample_chip_valid_iceberg():
    """Verify GET /api/samples/iceberg_1 returns complete radar chip arrays."""
    response = client.get("/api/samples/iceberg_1")
    assert response.status_code == 200
    data = response.json()
    assert data["id"] == "iceberg_1"
    assert data["target_type"] == "iceberg"
    assert data["label"] == 1
    assert len(data["band_1"]) == 5625
    assert len(data["band_2"]) == 5625


def test_get_sample_chip_nonexistent_returns_404():
    """Verify unknown sample ID returns HTTP 404."""
    response = client.get("/api/samples/nonexistent_target_999")
    assert response.status_code == 404
    assert "not found in catalog" in response.json()["detail"]


def test_get_sample_chip_missing_files_returns_404(monkeypatch):
    """Verify HTTP 404 when data files are absent on server."""
    monkeypatch.setattr(Path, "exists", lambda self: False)
    response = client.get("/api/samples/ship_1")
    assert response.status_code == 404
    assert "not found on server" in response.json()["detail"]


def test_health_and_models_expose_samples_available_flag(monkeypatch, tmp_path):
    """Verify /health and /api/models accurately report samples_available based on disk files."""
    import routers.samples as samples_module

    empty_samples = tmp_path / "empty_samples"
    empty_fallback = tmp_path / "empty_fallback"
    empty_samples.mkdir()
    empty_fallback.mkdir()
    monkeypatch.setattr(samples_module, "SAMPLES_DIR", empty_samples)
    monkeypatch.setattr(samples_module, "FALLBACK_DIR", empty_fallback)

    h_false = client.get("/health")
    m_false = client.get("/api/models")
    assert h_false.status_code == 200
    assert m_false.status_code == 200
    assert h_false.json()["samples_available"] is False
    assert m_false.json()["samples_available"] is False

    (empty_samples / "ship_1.json").write_text("{}", encoding="utf-8")
    h_true = client.get("/health")
    m_true = client.get("/api/models")
    assert h_true.status_code == 200
    assert m_true.status_code == 200
    assert h_true.json()["samples_available"] is True
    assert m_true.json()["samples_available"] is True
