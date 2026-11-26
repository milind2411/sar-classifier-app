"""
Tests for the ?model=v1|v2|v3 switch, v2 fallback, and SARClassifierV2 load locking.

They replace the real classifiers and history logger with fakes (except where locking is tested),
so they need no ONNX files, model weights, or database.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import routers.predict as predict_module
from main import app

client = TestClient(app)

FAKE_V2 = {
    "probability_iceberg": 0.93,
    "predicted_class": "iceberg",
    "confidence": 0.93,
    "needs_review": False,
    "review_threshold": 0.825,
    "models": {
        "effv2s": {"probability_iceberg": 0.95, "raw_tta_probability": 0.94, "orientation_spread": 0.01},
        "small_cnn": {"probability_iceberg": 0.90, "raw_tta_probability": 0.88, "orientation_spread": 0.03},
    },
}

FAKE_V3 = {
    "probability_iceberg": 0.96,
    "predicted_class": "iceberg",
    "confidence": 0.96,
    "needs_review": False,
    "review_threshold": 0.84,
    "models": {
        "small_cnn_raw": {"probability_iceberg": 0.92, "raw_tta_probability": 0.90, "orientation_spread": 0.02},
        "convnext_tiny": {"probability_iceberg": 0.97, "raw_tta_probability": 0.96, "orientation_spread": 0.01},
        "densenet121_crop45": {"probability_iceberg": 0.94, "raw_tta_probability": 0.93, "orientation_spread": 0.02},
        "xgb_angle_free": {"probability_iceberg": 0.91, "raw_tta_probability": 0.91, "orientation_spread": 0.0},
        "v2_effv2s_lee": {"probability_iceberg": 0.95, "raw_tta_probability": 0.94, "orientation_spread": 0.01},
        "v2_small_cnn_lee": {"probability_iceberg": 0.89, "raw_tta_probability": 0.88, "orientation_spread": 0.02},
    },
}


def _chip():
    rng = np.random.default_rng(0)
    return {
        "band_1": rng.normal(-25, 3, 5625).tolist(),
        "band_2": rng.normal(-30, 3, 5625).tolist(),
        "inc_angle": 39.0,
    }


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    logged = []
    monkeypatch.setattr(predict_module, "log_prediction", lambda **kw: logged.append(kw))
    monkeypatch.setattr(predict_module.SARClassifier, "predict", lambda *a, **k: (0.10, "ship", 0.90))
    monkeypatch.setattr(predict_module.SARClassifierV2, "predict", lambda *a, **k: FAKE_V2)
    monkeypatch.setattr(predict_module.SARClassifierV3, "predict", lambda *a, **k: FAKE_V3)
    monkeypatch.setattr(predict_module.SARClassifierV3, "is_available", lambda: False)
    try:
        from limiter import limiter
        limiter.reset()
    except Exception:
        pass
    return logged


def test_explicit_v1_model(fakes):
    r = client.post("/api/predict?model=v1", json=_chip())
    assert r.status_code == 200
    body = r.json()
    assert body["predicted_class"] == "ship"
    assert body["model_version"] == "v1"
    assert body["needs_review"] is None and body["models"] is None
    assert fakes[-1]["model_used"] == "resnet50"


def test_default_falls_back_to_v2_when_v3_absent(fakes):
    r = client.post("/api/predict", json=_chip())
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "v2"
    assert fakes[-1]["model_used"] == "ensemble_v2"


def test_default_is_v3_when_v3_available(fakes, monkeypatch):
    monkeypatch.setattr(predict_module.SARClassifierV3, "is_available", lambda: True)
    r = client.post("/api/predict", json=_chip())
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "v3"
    assert len(body["models"]) == 6
    assert fakes[-1]["model_used"] == "ensemble_v3"


def test_v2_returns_review_fields_and_logs_ensemble(fakes):
    r = client.post("/api/predict?model=v2", json=_chip())
    assert r.status_code == 200
    body = r.json()
    assert body["model_version"] == "v2"
    assert body["predicted_class"] == "iceberg"
    assert body["needs_review"] is False
    assert body["review_threshold"] == pytest.approx(0.825)
    assert set(body["models"]) == {"effv2s", "small_cnn"}
    assert fakes[-1]["model_used"] == "ensemble_v2" and fakes[-1]["source"] == "predict"


def test_v2_can_flag_a_chip_for_review(monkeypatch):
    flagged = dict(FAKE_V2, probability_iceberg=0.6, confidence=0.6, needs_review=True)
    monkeypatch.setattr(predict_module.SARClassifierV2, "predict", lambda *a, **k: flagged)
    body = client.post("/api/predict?model=v2", json=_chip()).json()
    assert body["needs_review"] is True and body["confidence"] == pytest.approx(0.6)


def test_v2_missing_model_files_returns_503(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("v2_config.json not found")
    monkeypatch.setattr(predict_module.SARClassifierV2, "predict", boom)
    r = client.post("/api/predict?model=v2", json=_chip())
    assert r.status_code == 503


def test_unknown_model_value_is_rejected():
    r = client.post("/api/predict?model=v4", json=_chip())
    assert r.status_code == 422


def test_batch_v2(fakes):
    r = client.post("/api/predict/batch?model=v2", json={"chips": [_chip(), _chip()]})
    assert r.status_code == 200
    results = r.json()["results"]
    assert [x["model_version"] for x in results] == ["v2", "v2"]
    assert [h["model_used"] for h in fakes[-2:]] == ["ensemble_v2", "ensemble_v2"]
    assert all(h["source"] == "batch" for h in fakes[-2:])


def test_batch_default_resolves_v2_fallback_and_explicit_v1(fakes):
    r_def = client.post("/api/predict/batch", json={"chips": [_chip()]})
    assert r_def.status_code == 200
    assert r_def.json()["results"][0]["model_version"] == "v2"
    assert fakes[-1]["model_used"] == "ensemble_v2"

    r_v1 = client.post("/api/predict/batch?model=v1", json={"chips": [_chip()]})
    assert r_v1.status_code == 200
    assert r_v1.json()["results"][0]["model_version"] == "v1"
    assert fakes[-1]["model_used"] == "resnet50"


def test_v2_load_double_checked_locking_concurrent(monkeypatch, tmp_path):
    """Concurrent calls to SARClassifierV2.load() initialize ONNX sessions only once."""
    import json
    import inference_v2
    from inference_v2 import SARClassifierV2

    cfg_path = tmp_path / "v2_config.json"
    eff_path = tmp_path / "eff.onnx"
    cnn_path = tmp_path / "cnn.onnx"
    cfg_path.write_text(
        json.dumps({"models": {"effv2s": "eff.onnx", "small_cnn": "cnn.onnx"}}),
        encoding="utf-8",
    )
    eff_path.write_bytes(b"stub")
    cnn_path.write_bytes(b"stub")

    monkeypatch.setattr(inference_v2, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(inference_v2, "CONFIG_PATH", cfg_path)

    create_calls = 0
    count_lock = threading.Lock()

    class _FakeSession:
        def __init__(self, path, *args, **kwargs):
            nonlocal create_calls
            time.sleep(0.02)
            with count_lock:
                create_calls += 1
            self.path = Path(path).name

    monkeypatch.setattr(inference_v2.ort, "InferenceSession", _FakeSession)
    monkeypatch.setattr(SARClassifierV2, "_sessions", None)
    monkeypatch.setattr(SARClassifierV2, "_config", None)

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: SARClassifierV2.load(), range(8)))
        assert SARClassifierV2._sessions is not None
        assert len(SARClassifierV2._sessions) == 2
        assert SARClassifierV2._config is not None
        assert create_calls == 2, f"Expected 2 ONNX sessions created once, got {create_calls}"
    finally:
        SARClassifierV2._sessions = None
        SARClassifierV2._config = None
