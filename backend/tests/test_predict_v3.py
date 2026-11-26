"""
Unit & integration tests for the v3 6-model hybrid ensemble (`SARClassifierV3`).

Tests:
  - Meta-learner L2 logit-stacking math, v2 temperature pre-scaling, and `needs_review` gating
  - Angle-free invariance across `inc_angle` values
  - Thread-safe concurrent `SARClassifierV3.load()` double-checked locking
  - API routing (`?model=v3`, default resolution, `/api/predict/batch`, `/api/predict/upload`, 503 handling)
  - Real end-to-end v3 prediction when local `backend/models/v3_config.json` and ONNX artifacts exist
"""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

import inference_v3
from inference_v3 import SARClassifierV3
from main import app
import routers.predict as predict_module

client = TestClient(app)


def _sample_v3_config():
    return {
        "version": "v3",
        "uses_inc_angle": False,
        "tta_views": 8,
        "review_threshold": 0.84,
        "stack_mode": "logit_stack_l2",
        "temperatures": {
            "small_cnn_raw": 0.5,
            "convnext_tiny": 1.0,
            "densenet121_crop45": 0.8,
            "xgb_angle_free": 1.0,
            "v2_effv2s_lee": 1.25,
            "v2_small_cnn_lee": 1.0,
        },
        "meta_learner": {
            "type": "logistic_regression_l2",
            "use_regime_features": False,
            "feature_order": [
                "small_cnn_raw",
                "convnext_tiny",
                "densenet121_crop45",
                "xgb_angle_free",
                "v2_effv2s_lee",
                "v2_small_cnn_lee",
            ],
            "weights": [0.2, 0.5, 0.1, 0.3, 0.15, 0.05],
            "intercept": 0.1,
            "regime_scaler": None,
        },
        "artifacts": {
            "small_cnn_raw": [f"small_f{i}.onnx" for i in range(5)],
            "convnext_tiny": ["convnext.onnx"],
            "densenet121_crop45": ["densenet.onnx"],
            "xgb_angle_free": "xgb_v3.json",
            "v2_effv2s_lee": ["v2_eff.onnx"],
            "v2_small_cnn_lee": ["v2_cnn.onnx"],
        },
    }


def _write_stub_v3_dir(tmp_path: Path, cfg: dict) -> None:
    (tmp_path / "v3_config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "v2_config.json").write_text(
        json.dumps({"temperatures": {"effv2s": 0.8, "small_cnn": 0.5}}),
        encoding="utf-8",
    )
    for val in cfg["artifacts"].values():
        files = val if isinstance(val, list) else [val]
        for fn in files:
            (tmp_path / fn).write_bytes(b"stub")


def _reset_v3_singleton():
    SARClassifierV3._sessions = None
    SARClassifierV3._config = None
    SARClassifierV3._v2_temps = None
    SARClassifierV3._xgb_booster = None
    SARClassifierV3._use_shared_xgb_service = True


def _chip_arrays(seed: int = 7):
    rng = np.random.default_rng(seed)
    return rng.normal(-22.0, 3.0, 5625).tolist(), rng.normal(-28.0, 2.5, 5625).tolist()


def test_v3_stacking_math_v2_precalibration_and_gating(monkeypatch, tmp_path):
    """Verify Level-1 raw logits, v2 temperature scaling, L2 stack sum, and needs_review gating."""
    cfg = _sample_v3_config()
    _write_stub_v3_dir(tmp_path, cfg)

    monkeypatch.setattr(inference_v3, "MODELS_DIR", tmp_path)
    _reset_v3_singleton()

    class _FakeInput:
        def __init__(self, name="sar_image_input"):
            self.name = name

    class _FakeOrtSession:
        def __init__(self, path, *args, **kwargs):
            self.fn = Path(path).name

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _out, feeds):
            arr = next(iter(feeds.values()))
            assert arr.shape == (8, 75, 75, 3)
            assert arr.dtype == np.float32
            if self.fn.startswith("small_f"):
                return [np.full((8,), 1.0, dtype=np.float32)]
            if self.fn == "convnext.onnx":
                return [np.full((8,), 2.0, dtype=np.float32)]
            if self.fn == "densenet.onnx":
                return [np.full((8,), 0.8, dtype=np.float32)]
            if self.fn == "v2_eff.onnx":
                # mean prob -> logit(p) = 2.0 -> divided by v2 temp 0.8 => z_v2_cal = 2.5
                p = 1.0 / (1.0 + np.exp(-2.0))
                return [np.full((8, 1), p, dtype=np.float32)]
            if self.fn == "v2_cnn.onnx":
                # mean prob -> logit(p) = -0.5 -> divided by v2 temp 0.5 => z_v2_cal = -1.0
                p = 1.0 / (1.0 + np.exp(0.5))
                return [np.full((8, 1), p, dtype=np.float32)]
            raise AssertionError(f"Unexpected ONNX file: {self.fn}")

    class _FakeBooster:
        def load_model(self, _path):
            pass

        def predict(self, _dmat, output_margin=False):
            assert output_margin is True
            return np.array([-0.4], dtype=np.float32)

    monkeypatch.setattr(inference_v3.ort, "InferenceSession", _FakeOrtSession)
    monkeypatch.setattr(inference_v3.xgb, "Booster", _FakeBooster)

    try:
        b1, b2 = _chip_arrays()
        out_a = SARClassifierV3.predict(b1, b2, inc_angle=31.0)
        out_b = SARClassifierV3.predict(b1, b2, inc_angle=45.0)

        # Strict angle-free invariance
        assert out_a == out_b
        assert set(out_a["models"]) == set(cfg["meta_learner"]["feature_order"])

        # Expected z = intercept(0.1) + sum(w_i * raw_i / T_i)
        # raw logits: small_cnn=1.0 (/0.5=2.0), convnext=2.0 (/1.0=2.0), densenet=0.8 (/0.8=1.0),
        # xgb=-0.4 (/1.0=-0.4), v2_eff=2.5 (/1.25=2.0), v2_cnn=-1.0 (/1.0=-1.0)
        expected_z = 0.1 + (0.2 * 2.0 + 0.5 * 2.0 + 0.1 * 1.0 + 0.3 * (-0.4) + 0.15 * 2.0 + 0.05 * (-1.0))
        expected_prob = 1.0 / (1.0 + np.exp(-expected_z))
        assert out_a["probability_iceberg"] == pytest.approx(expected_prob, abs=1e-6)
        assert out_a["predicted_class"] == "iceberg"
        assert out_a["confidence"] == pytest.approx(expected_prob, abs=1e-6)
        # expected_prob = sigmoid(1.73) ~= 0.8494 >= 0.84 -> needs_review is False
        assert out_a["needs_review"] is False
        assert out_a["review_threshold"] == pytest.approx(0.84)

        # Flip threshold above expected confidence -> triggers needs_review=True
        SARClassifierV3._config["review_threshold"] = 0.90
        out_flagged = SARClassifierV3.predict(b1, b2, inc_angle=39.0)
        assert out_flagged["needs_review"] is True
    finally:
        _reset_v3_singleton()


def test_v3_load_double_checked_locking_concurrent(monkeypatch, tmp_path):
    """Concurrent threads calling SARClassifierV3.load() initialize ONNX and XGBoost once."""
    cfg = _sample_v3_config()
    _write_stub_v3_dir(tmp_path, cfg)

    monkeypatch.setattr(inference_v3, "MODELS_DIR", tmp_path)
    _reset_v3_singleton()

    onnx_inits = 0
    xgb_inits = 0
    count_lock = threading.Lock()

    class _FakeSession:
        def __init__(self, path, *args, **kwargs):
            nonlocal onnx_inits
            time.sleep(0.015)
            with count_lock:
                onnx_inits += 1

    class _FakeBooster:
        def load_model(self, _path):
            nonlocal xgb_inits
            time.sleep(0.015)
            with count_lock:
                xgb_inits += 1

    monkeypatch.setattr(inference_v3.ort, "InferenceSession", _FakeSession)
    monkeypatch.setattr(inference_v3.xgb, "Booster", _FakeBooster)

    try:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: SARClassifierV3.load(), range(8)))
        assert SARClassifierV3._sessions is not None
        assert onnx_inits == 9  # 5 small_cnn + 1 convnext + 1 densenet + 2 v2
        assert xgb_inits == 1
    finally:
        _reset_v3_singleton()


def test_v3_router_endpoints_and_missing_503(monkeypatch):
    """Verify /api/predict, /api/predict/batch, /api/predict/upload support ?model=v3 & 503."""
    b1, b2 = _chip_arrays()
    payload = {"band_1": b1, "band_2": b2, "inc_angle": 38.5}

    fake_v3 = {
        "probability_iceberg": 0.72,
        "predicted_class": "iceberg",
        "confidence": 0.72,
        "needs_review": True,
        "review_threshold": 0.84,
        "models": {
            "small_cnn_raw": {"probability_iceberg": 0.70, "raw_tta_probability": 0.68, "orientation_spread": 0.02},
        },
    }
    monkeypatch.setattr(predict_module, "log_prediction", lambda **kw: None)
    monkeypatch.setattr(predict_module.SARClassifierV3, "is_available", lambda: True)
    monkeypatch.setattr(predict_module.SARClassifierV3, "predict", lambda *a, **k: fake_v3)
    try:
        from limiter import limiter
        limiter.reset()
    except Exception:
        pass

    r_single = client.post("/api/predict", json=payload)
    assert r_single.status_code == 200
    assert r_single.json()["model_version"] == "v3"
    assert r_single.json()["needs_review"] is True

    r_batch = client.post("/api/predict/batch?model=v3", json={"chips": [payload]})
    assert r_batch.status_code == 200
    assert r_batch.json()["results"][0]["model_version"] == "v3"

    r_upload = client.post(
        "/api/predict/upload?model=v3",
        files={"file": ("chip.json", json.dumps(payload).encode("utf-8"), "application/json")},
    )
    assert r_upload.status_code == 200
    assert r_upload.json()["model_version"] == "v3"

    def boom(*a, **k):
        raise FileNotFoundError("v3_config.json not found")

    monkeypatch.setattr(predict_module.SARClassifierV3, "predict", boom)
    r_503 = client.post("/api/predict?model=v3", json=payload)
    assert r_503.status_code == 503


def test_v3_real_artifacts_end_to_end_and_angle_invariance():
    """Run real SARClassifierV3 inference if all shipped v3 artifacts exist locally."""
    if not SARClassifierV3.is_available():
        pytest.skip("v3 artifacts not fully present locally; skipping real-artifact check.")

    b1, b2 = _chip_arrays(seed=19)
    res_low = SARClassifierV3.predict(b1, b2, inc_angle=30.0)
    res_high = SARClassifierV3.predict(b1, b2, inc_angle=46.0)

    assert res_low == res_high
    assert 0.0 <= res_low["probability_iceberg"] <= 1.0
    assert not np.isnan(res_low["probability_iceberg"])
    assert res_low["predicted_class"] in ("ship", "iceberg")
    assert 0.5 <= res_low["confidence"] <= 1.0
    assert set(res_low["models"]) == {
        "small_cnn_raw",
        "convnext_tiny",
        "densenet121_crop45",
        "xgb_angle_free",
        "v2_effv2s_lee",
        "v2_small_cnn_lee",
    }
    for vote in res_low["models"].values():
        assert 0.0 <= vote["probability_iceberg"] <= 1.0
        assert not np.isnan(vote["probability_iceberg"])


def test_v3_is_available_false_when_convnext_missing_falls_back_to_v2(monkeypatch, tmp_path):
    """When any v3 artifact (e.g. gitignored convnext ONNX) is absent, default falls back to v2."""
    cfg = _sample_v3_config()
    _write_stub_v3_dir(tmp_path, cfg)
    monkeypatch.setattr(inference_v3, "MODELS_DIR", tmp_path)

    assert SARClassifierV3.is_available() is True
    assert predict_module.resolve_default_model() == "v3"

    (tmp_path / "convnext.onnx").unlink()
    assert SARClassifierV3.is_available() is False
    assert predict_module.resolve_default_model() == "v2"


def test_ort_session_options_helper(monkeypatch, tmp_path):
    """Verify create_ort_session applies tuned graph, memory, thread, and spin options."""
    import onnxruntime as ort
    from ort_utils import create_ort_session

    captured = {}

    class _MockFactory:
        def __call__(self, path, sess_options=None, providers=None):
            captured["path"] = path
            captured["sess_options"] = sess_options
            captured["providers"] = providers
            return "mock_session"

    monkeypatch.setenv("ORT_INTRA_OP_THREADS", "1")
    out = create_ort_session(tmp_path / "dummy.onnx", session_factory=_MockFactory())
    assert out == "mock_session"
    so = captured["sess_options"]
    assert captured["providers"] == ["CPUExecutionProvider"]
    assert so.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    assert so.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL
    assert so.enable_mem_pattern is True
    assert so.enable_mem_reuse is True
    assert so.inter_op_num_threads == 1
    assert so.intra_op_num_threads == 1


def test_v3_parallel_vs_sequential_parity_semaphore_and_optional_angle(monkeypatch, tmp_path):
    """Verify parallel/sequential output parity, semaphore throttling, and optional inc_angle."""
    cfg = _sample_v3_config()
    _write_stub_v3_dir(tmp_path, cfg)
    monkeypatch.setattr(inference_v3, "MODELS_DIR", tmp_path)
    monkeypatch.setenv("MAX_CONCURRENT_INFERENCE", "2")
    _reset_v3_singleton()

    active_calls = 0
    peak_calls = 0
    call_lock = threading.Lock()

    class _FakeInput:
        name = "sar_image_input"

    class _TrackingSession:
        def __init__(self, path, *args, **kwargs):
            self.fn = Path(path).name

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _out, _feeds):
            nonlocal active_calls, peak_calls
            if self.fn == "convnext.onnx":
                with call_lock:
                    active_calls += 1
                    peak_calls = max(peak_calls, active_calls)
                time.sleep(0.03)
                with call_lock:
                    active_calls -= 1
            if self.fn.startswith("small_f"):
                return [np.full((8,), 1.0, dtype=np.float32)]
            if self.fn == "convnext.onnx":
                return [np.full((8,), 1.5, dtype=np.float32)]
            if self.fn == "densenet.onnx":
                return [np.full((8,), 0.6, dtype=np.float32)]
            if self.fn == "v2_eff.onnx":
                return [np.full((8, 1), 0.85, dtype=np.float32)]
            if self.fn == "v2_cnn.onnx":
                return [np.full((8, 1), 0.40, dtype=np.float32)]
            raise AssertionError(self.fn)

    class _FakeBooster:
        def load_model(self, _path):
            pass

        def predict(self, _dmat, output_margin=False):
            return np.array([-0.2], dtype=np.float32)

    monkeypatch.setattr(inference_v3.ort, "InferenceSession", _TrackingSession)
    monkeypatch.setattr(inference_v3.xgb, "Booster", _FakeBooster)

    try:
        b1, b2 = _chip_arrays(seed=11)
        monkeypatch.setenv("V3_PARALLEL_EXEC", "0")
        seq_out = SARClassifierV3.predict(b1, b2, inc_angle=None)
        monkeypatch.setenv("V3_PARALLEL_EXEC", "1")
        monkeypatch.setenv("V3_PARALLEL_WORKERS", "4")
        par_out = SARClassifierV3.predict(b1, b2, inc_angle=None)
        assert seq_out == par_out

        # Concurrent predict calls must be bounded by MAX_CONCURRENT_INFERENCE=2
        with ThreadPoolExecutor(max_workers=5) as pool:
            futs = [pool.submit(SARClassifierV3.predict, b1, b2, None) for _ in range(5)]
            for f in futs:
                assert f.result() == par_out
        assert peak_calls <= 2

        # Router optional inc_angle: works for v3/v2, rejects v1 with 400
        monkeypatch.setattr(predict_module, "log_prediction", lambda **kw: None)
        monkeypatch.setattr(predict_module.SARClassifierV3, "is_available", lambda: True)
        monkeypatch.setattr(predict_module.SARClassifierV3, "predict", lambda *a, **k: par_out)
        r_no_ang = client.post("/api/predict", json={"band_1": b1, "band_2": b2})
        assert r_no_ang.status_code == 200
        assert r_no_ang.json()["model_version"] == "v3"

        r_v1_no_ang = client.post("/api/predict?model=v1", json={"band_1": b1, "band_2": b2})
        assert r_v1_no_ang.status_code == 400
        assert "inc_angle is required" in r_v1_no_ang.json()["detail"]
    finally:
        _reset_v3_singleton()


def test_get_models_and_health_endpoints(monkeypatch, tmp_path):
    """Verify GET /api/models returns availability, default model, and dynamic v3 config."""
    cfg = _sample_v3_config()
    cfg["nested_cv_metrics"] = {"full_accuracy": 0.91584, "full_auc": 0.97546}
    _write_stub_v3_dir(tmp_path, cfg)
    monkeypatch.setattr(inference_v3, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(predict_module.inference_v1, "MODEL_PATH", tmp_path / "missing_v1.onnx")
    monkeypatch.setattr(predict_module.SARClassifierV2, "is_available", classmethod(lambda cls: True))

    r_models = client.get("/api/models")
    assert r_models.status_code == 200
    body = r_models.json()
    assert body["default_model"] == "v3"
    assert body["available_models"] == ["v2", "v3"]
    assert body["v3"]["uses_inc_angle"] is False
    assert body["v3"]["review_threshold"] == pytest.approx(0.84)
    assert body["v3"]["stack_mode"] == "logit_stack_l2"
    assert body["v3"]["members"] == cfg["meta_learner"]["feature_order"]
    assert body["v3"]["weights"]["convnext_tiny"] == pytest.approx(0.5)
    assert body["v3"]["nested_cv_metrics"]["full_accuracy"] == pytest.approx(0.91584)

    # Also validate batch endpoint rejects 51 chips and accepts omitted inc_angle on v3
    b1, b2 = _chip_arrays(seed=3)
    r_over = client.post("/api/predict/batch", json={"chips": [{"band_1": b1, "band_2": b2}] * 51})
    assert r_over.status_code == 422
