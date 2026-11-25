"""
Phase 22 — Test suite for Full-Scene Ingestion & CFAR Prescreener
==================================================================

Tests:
    1. CFAR prescreener unit tests (synthetic scenes)
    2. /api/scene/ingest integration tests (FastAPI TestClient)

Synthetic scenes are generated entirely in-memory using numpy — no
disk I/O, no real Sentinel-1 data required.
"""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

# ─── Imports under test ────────────────────────────────────────────────────
from preprocessing.cfar_prescreener import (
    generate_tiles,
    cfar_prescreener,
    _linear_to_db,
    _ca_cfar_map,
)
from main import app

client = TestClient(app)

CHIP = 75  # tile size


# ─── Fixtures ──────────────────────────────────────────────────────────────

def _make_clutter_scene(rows: int = 300, cols: int = 300, seed: int = 42) -> np.ndarray:
    """Pure Rayleigh-distributed clutter (no target), linearised power."""
    rng = np.random.default_rng(seed)
    # Rayleigh ≈ magnitude of complex Gaussian; power = |z|^2
    return (rng.rayleigh(scale=0.3, size=(rows, cols)) ** 2).astype(np.float32)


def _make_scene_with_targets(
    rows: int = 300, cols: int = 300,
    target_positions: list[tuple[int, int]] | None = None,
    target_amplitude: float = 80.0,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Clutter + bright point targets injected at specified (row, col) centres."""
    rng = np.random.default_rng(seed)
    clutter = (rng.rayleigh(scale=0.3, size=(rows, cols)) ** 2).astype(np.float32)
    b1 = clutter.copy()
    b2 = clutter.copy() * 0.6

    if target_positions is None:
        target_positions = [(150, 150)]

    for (r, c) in target_positions:
        # 5×5 bright patch
        r0, r1 = max(0, r - 2), min(rows, r + 3)
        c0, c1 = max(0, c - 2), min(cols, c + 3)
        b1[r0:r1, c0:c1] += target_amplitude
        b2[r0:r1, c0:c1] += target_amplitude * 0.6

    return b1, b2


def _npz_bytes(band1: np.ndarray, band2: np.ndarray, inc_angle: float = 38.0) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, band_1=band1, band_2=band2, inc_angle=np.float32(inc_angle))
    return buf.getvalue()


def _json_bytes(band1: np.ndarray, band2: np.ndarray, inc_angle: float = 38.0) -> bytes:
    payload = {
        "band_1": band1.tolist(),
        "band_2": band2.tolist(),
        "inc_angle": inc_angle,
    }
    return json.dumps(payload).encode()


# ─── Unit Tests: cfar_prescreener module ───────────────────────────────────

class TestGenerateTiles:
    def test_basic_coverage(self):
        tiles = generate_tiles(300, 300, tile_size=75, overlap=0.5)
        assert len(tiles) > 0

    def test_no_tile_exceeds_scene(self):
        tiles = generate_tiles(300, 400, tile_size=75, overlap=0.5)
        for t in tiles:
            assert t.row + t.chip_rows <= 300
            assert t.col + t.chip_cols <= 400

    def test_zero_overlap_fewer_tiles(self):
        t_half = generate_tiles(300, 300, tile_size=75, overlap=0.5)
        t_zero = generate_tiles(300, 300, tile_size=75, overlap=0.0)
        assert len(t_zero) < len(t_half)

    def test_invalid_overlap_raises(self):
        with pytest.raises(ValueError, match="overlap"):
            generate_tiles(300, 300, tile_size=75, overlap=1.0)

    def test_single_tile_scene(self):
        tiles = generate_tiles(75, 75, tile_size=75, overlap=0.5)
        assert len(tiles) == 1


class TestLinearToDb:
    def test_positive_power(self):
        arr = np.array([[1.0, 10.0, 100.0]])
        db = _linear_to_db(arr)
        np.testing.assert_allclose(db[0], [0.0, 10.0, 20.0], atol=0.1)

    def test_zero_power_clipped(self):
        arr = np.array([[0.0]])
        db = _linear_to_db(arr)
        assert db[0, 0] == pytest.approx(-50.0, abs=1.0)


class TestCaAfarMap:
    def test_bright_target_detected(self):
        scene = np.zeros((150, 150), dtype=np.float32) + 0.01
        # Insert a single very bright pixel
        scene[75, 75] = 500.0
        power_db = _linear_to_db(scene)
        det = _ca_cfar_map(power_db, guard_size=3, train_size=8, threshold_factor=10.0)
        # The target region should be True
        assert det[75, 75]

    def test_uniform_clutter_no_detection(self):
        rng = np.random.default_rng(0)
        clutter = (rng.rayleigh(0.2, (100, 100)) ** 2).astype(np.float32)
        power_db = _linear_to_db(clutter)
        det = _ca_cfar_map(power_db, guard_size=3, train_size=8, threshold_factor=25.0)
        # With a very high threshold, almost nothing should be flagged
        assert det.sum() < 10


class TestCfarPrescreener:
    def test_detects_injected_target(self):
        b1, b2 = _make_scene_with_targets(
            rows=300, cols=300,
            target_positions=[(150, 150)],
            target_amplitude=150.0,
        )
        targets = cfar_prescreener(b1, b2, threshold_factor=10.0, min_snr_db=1.0)
        assert len(targets) >= 1
        # nearest target centre should be close to (150, 150)
        centres = [(t["center_row"], t["center_col"]) for t in targets]
        dists = [((r - 150) ** 2 + (c - 150) ** 2) ** 0.5 for r, c in centres]
        assert min(dists) < 40

    def test_returns_valid_chip_arrays(self):
        b1, b2 = _make_scene_with_targets(rows=300, cols=300)
        targets = cfar_prescreener(b1, b2, threshold_factor=10.0, min_snr_db=1.0)
        if len(targets) == 0:
            pytest.skip("No targets detected in this synthetic scene; adjust amplitude")
        for t in targets:
            assert len(t["band_1"]) == 75 * 75
            assert len(t["band_2"]) == 75 * 75

    def test_no_targets_in_pure_clutter_high_threshold(self):
        clutter = _make_clutter_scene(300, 300)
        targets = cfar_prescreener(
            clutter, clutter * 0.6,
            threshold_factor=40.0,  # very high — nothing should pass
            min_snr_db=10.0,
        )
        assert len(targets) == 0

    def test_max_targets_cap_enforced(self):
        # Inject many bright targets
        rng = np.random.default_rng(99)
        b1 = _make_clutter_scene(600, 600)
        # Inject 30 targets at random positions
        positions = [(rng.integers(100, 500), rng.integers(100, 500)) for _ in range(30)]
        for r, c in positions:
            b1[r - 2: r + 3, c - 2: c + 3] += 300.0
        b2 = b1.copy() * 0.5
        targets = cfar_prescreener(b1, b2, threshold_factor=8.0, max_targets=5)
        assert len(targets) <= 5

    def test_too_small_scene_raises(self):
        tiny = np.ones((50, 50), dtype=np.float32)
        with pytest.raises(ValueError, match="smaller than"):
            cfar_prescreener(tiny, tiny, tile_size=75)

    def test_band_shape_mismatch_raises(self):
        b1 = np.ones((300, 300), dtype=np.float32)
        b2 = np.ones((200, 300), dtype=np.float32)
        with pytest.raises(ValueError, match="shape mismatch"):
            cfar_prescreener(b1, b2)


# ─── Integration Tests: /api/scene/ingest ──────────────────────────────────

class TestSceneIngestEndpoint:

    def test_npz_upload_returns_manifest(self):
        b1, b2 = _make_scene_with_targets(300, 300, target_amplitude=150.0)
        payload = _npz_bytes(b1, b2, inc_angle=38.5)
        resp = client.post(
            "/api/scene/ingest?threshold_factor=10.0&min_snr_db=1.0",
            files={"file": ("scene.npz", payload, "application/octet-stream")},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert "scene_id" in data
        assert data["scene_rows"] == 300
        assert data["scene_cols"] == 300
        assert isinstance(data["targets"], list)

    def test_json_upload_returns_manifest(self):
        b1, b2 = _make_scene_with_targets(200, 200, target_amplitude=120.0)
        payload = _json_bytes(b1, b2, inc_angle=40.0)
        resp = client.post(
            "/api/scene/ingest?threshold_factor=10.0&min_snr_db=1.0",
            files={"file": ("scene.json", payload, "application/json")},
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data["scene_rows"] == 200

    def test_target_chips_have_correct_length(self):
        b1, b2 = _make_scene_with_targets(300, 300, target_amplitude=200.0)
        payload = _npz_bytes(b1, b2)
        resp = client.post(
            "/api/scene/ingest?threshold_factor=8.0&min_snr_db=1.0",
            files={"file": ("scene.npz", payload, "application/octet-stream")},
        )
        assert resp.status_code == 200
        for t in resp.json()["targets"]:
            assert len(t["band_1"]) == 5625
            assert len(t["band_2"]) == 5625

    def test_target_ids_are_sequential(self):
        b1, b2 = _make_scene_with_targets(300, 300, target_amplitude=200.0)
        payload = _npz_bytes(b1, b2)
        resp = client.post(
            "/api/scene/ingest?threshold_factor=8.0&min_snr_db=1.0",
            files={"file": ("scene.npz", payload, "application/octet-stream")},
        )
        assert resp.status_code == 200
        targets = resp.json()["targets"]
        if targets:
            assert targets[0]["target_id"] == "T001"

    def test_unsupported_extension_returns_400(self):
        resp = client.post(
            "/api/scene/ingest",
            files={"file": ("scene.tif", b"dummy", "image/tiff")},
        )
        assert resp.status_code == 400
        assert "extension" in resp.json()["detail"].lower()

    def test_scene_too_small_returns_422(self):
        tiny = np.ones((40, 40), dtype=np.float32)
        payload = _npz_bytes(tiny, tiny)
        resp = client.post(
            "/api/scene/ingest",
            files={"file": ("scene.npz", payload, "application/octet-stream")},
        )
        assert resp.status_code == 422

    def test_missing_band_field_returns_422(self):
        buf = io.BytesIO()
        b = np.ones((200, 200), dtype=np.float32)
        np.savez(buf, band_1=b, inc_angle=np.float32(38.0))  # missing band_2
        buf.seek(0)
        resp = client.post(
            "/api/scene/ingest",
            files={"file": ("scene.npz", buf.read(), "application/octet-stream")},
        )
        assert resp.status_code == 422
        assert "band_2" in resp.json()["detail"]

    def test_mismatched_bands_returns_422(self):
        b1 = np.ones((200, 300), dtype=np.float32)
        b2 = np.ones((200, 200), dtype=np.float32)
        payload = _npz_bytes(b1, b2)
        resp = client.post(
            "/api/scene/ingest",
            files={"file": ("scene.npz", payload, "application/octet-stream")},
        )
        assert resp.status_code == 422

    def test_invalid_overlap_parameter_returns_422(self):
        b1, b2 = _make_scene_with_targets(300, 300)
        payload = _npz_bytes(b1, b2)
        resp = client.post(
            "/api/scene/ingest?overlap=1.5",
            files={"file": ("scene.npz", payload, "application/octet-stream")},
        )
        assert resp.status_code == 422

    def test_invalid_max_targets_parameter_returns_422(self):
        b1, b2 = _make_scene_with_targets(300, 300)
        payload = _npz_bytes(b1, b2)
        resp = client.post(
            "/api/scene/ingest?max_targets=500",
            files={"file": ("scene.npz", payload, "application/octet-stream")},
        )
        assert resp.status_code == 422

    def test_pure_clutter_returns_empty_target_list(self):
        clutter = _make_clutter_scene(200, 200)
        payload = _npz_bytes(clutter, clutter * 0.5, inc_angle=35.0)
        resp = client.post(
            "/api/scene/ingest?threshold_factor=40.0&min_snr_db=15.0",
            files={"file": ("scene.npz", payload, "application/octet-stream")},
        )
        assert resp.status_code == 200
        assert resp.json()["targets"] == []
        assert resp.json()["num_detections"] == 0

    def test_manifest_contains_cfar_params(self):
        b1, b2 = _make_scene_with_targets(300, 300)
        payload = _npz_bytes(b1, b2)
        resp = client.post(
            "/api/scene/ingest?guard_size=4&train_size=10&threshold_factor=12.0",
            files={"file": ("scene.npz", payload, "application/octet-stream")},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["cfar_guard_size"] == 4
        assert data["cfar_train_size"] == 10
        assert data["cfar_threshold_factor"] == pytest.approx(12.0)


def test_safe_log_filename_sanitizes_untrusted_inputs():
    from logging_config import safe_log_filename

    assert safe_log_filename(None) == "unnamed"
    assert safe_log_filename("") == "unnamed"
    assert safe_log_filename("..") == "unnamed"
    assert safe_log_filename("../../etc/passwd\r\n[INFO] forged.npz") == "passwd___INFO__forged.npz"
    assert safe_log_filename(r"C:\fakepath\bad file name;rm.json") == "bad_file_name_rm.json"
    long_name = "a" * 100 + ".npz"
    sanitized = safe_log_filename(long_name)
    assert len(sanitized) == 64
