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
            assert arr.shape == (1, 75, 75, 3)
            assert arr.dtype == np.float32
            if self.fn.startswith("small_f"):
                return [np.full((1,), 1.0, dtype=np.float32)]
            if self.fn == "convnext.onnx":
                return [np.full((1,), 2.0, dtype=np.float32)]
            if self.fn == "densenet.onnx":
                return [np.full((1,), 0.8, dtype=np.float32)]
            if self.fn == "v2_eff.onnx":
                # mean prob -> logit(p) = 2.0 -> divided by v2 temp 0.8 => z_v2_cal = 2.5
                p = 1.0 / (1.0 + np.exp(-2.0))
                return [np.full((1, 1), p, dtype=np.float32)]
            if self.fn == "v2_cnn.onnx":
                # mean prob -> logit(p) = -0.5 -> divided by v2 temp 0.5 => z_v2_cal = -1.0
                p = 1.0 / (1.0 + np.exp(0.5))
                return [np.full((1, 1), p, dtype=np.float32)]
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


def _sample_v3_lite_block():
    return {
        "version": "v3-lite",
        "uses_inc_angle": False,
        "tta_views": 8,
        "review_threshold": 0.87,
        "stack_mode": "logit_stack_l2",
        "nested_cv_metrics": {"full_accuracy": 0.91833, "full_auc": 0.97637},
        "temperatures": {
            "small_cnn_raw": 0.5,
            "convnext_tiny": 1.0,
            "densenet121_crop45": 0.8,
            "xgb_angle_free": 1.0,
        },
        "meta_learner": {
            "type": "logistic_regression_l2",
            "use_regime_features": False,
            "feature_order": [
                "small_cnn_raw",
                "convnext_tiny",
                "densenet121_crop45",
                "xgb_angle_free",
            ],
            "weights": [0.2, 0.5, 0.1, 0.3],
            "intercept": 0.1,
        },
        "conformal": {
            "method": "mondrian_split_conformal",
            "alpha_iceberg": 0.02,
            "alpha_ship": 0.05,
            "q_iceberg": 0.89,
            "q_ship": 0.72,
        },
    }


def test_v3_lite_skips_v2_sessions_and_upgrades_cleanly(monkeypatch, tmp_path):
    """v3-lite loads only 4 native models, ignores missing v2 ONNX, and upgrades incrementally."""
    cfg = _sample_v3_config()
    cfg["v3_lite"] = _sample_v3_lite_block()
    _write_stub_v3_dir(tmp_path, cfg)
    # Remove v2 ONNX files so full v3 is unavailable while v3-lite stays available
    (tmp_path / "v2_eff.onnx").unlink()
    (tmp_path / "v2_cnn.onnx").unlink()

    monkeypatch.setattr(inference_v3, "MODELS_DIR", tmp_path)
    monkeypatch.setattr(predict_module.inference_v1, "MODEL_PATH", tmp_path / "missing_v1.onnx")
    monkeypatch.setattr(predict_module.SARClassifierV2, "is_available", classmethod(lambda cls: False))
    _reset_v3_singleton()

    loaded_paths = []

    class _FakeInput:
        name = "sar_image_input"

    class _FakeOutput:
        def __init__(self, name):
            self.name = name

    class _CountingSession:
        def __init__(self, path, *args, **kwargs):
            self.fn = Path(path).name
            loaded_paths.append(self.fn)

        def get_inputs(self):
            return [_FakeInput()]

        def get_outputs(self):
            return [_FakeOutput("logit")]

        def run(self, out_names, _feeds):
            assert out_names == ["logit"]
            if self.fn.startswith("small_f"):
                return [np.full((8,), 1.0, dtype=np.float32)]
            if self.fn == "convnext.onnx":
                return [np.full((8,), 2.0, dtype=np.float32)]
            if self.fn == "densenet.onnx":
                return [np.full((8,), 0.8, dtype=np.float32)]
            if self.fn in ("v2_eff.onnx", "v2_cnn.onnx"):
                return [np.full((8, 1), 0.75, dtype=np.float32)]
            raise AssertionError(self.fn)

    class _FakeBooster:
        def load_model(self, _path):
            pass

        def predict(self, _dmat, output_margin=False):
            return np.array([-0.4], dtype=np.float32)

    monkeypatch.setattr(inference_v3.ort, "InferenceSession", _CountingSession)
    monkeypatch.setattr(inference_v3.xgb, "Booster", _FakeBooster)

    try:
        assert SARClassifierV3.is_available() is False
        assert SARClassifierV3.is_available_lite() is True
        assert predict_module.resolve_default_model() == "v3-lite"

        r_models = client.get("/api/models")
        assert r_models.status_code == 200
        m_body = r_models.json()
        assert m_body["default_model"] == "v3-lite"
        assert m_body["available_models"] == ["v3-lite"]
        assert set(m_body["v3_lite"]["members"]) == {
            "small_cnn_raw",
            "convnext_tiny",
            "densenet121_crop45",
            "xgb_angle_free",
        }

        b1, b2 = _chip_arrays(seed=21)
        out_lite = SARClassifierV3.predict_lite(b1, b2, inc_angle=40.0)
        assert len(loaded_paths) == 7  # 5 small_cnn + 1 convnext + 1 densenet (no v2!)
        assert set(out_lite["models"]) == {
            "small_cnn_raw",
            "convnext_tiny",
            "densenet121_crop45",
            "xgb_angle_free",
        }

        # z = 0.1 + 0.2*(1/0.5) + 0.5*(2/1.0) + 0.1*(0.8/0.8) + 0.3*(-0.4/1.0) = 1.48
        expected_z = 0.1 + 0.2 * 2.0 + 0.5 * 2.0 + 0.1 * 1.0 + 0.3 * (-0.4)
        expected_p = 1.0 / (1.0 + np.exp(-expected_z))
        assert out_lite["probability_iceberg"] == pytest.approx(expected_p, abs=1e-6)
        assert out_lite["conformal"]["prediction_set"] == ["Iceberg"]
        assert out_lite["conformal"]["is_ambiguous"] is False

        # Restore v2 files and upgrade to full v3; only the 2 missing v2 sessions should load
        (tmp_path / "v2_eff.onnx").write_bytes(b"stub")
        (tmp_path / "v2_cnn.onnx").write_bytes(b"stub")
        SARClassifierV3.load(lite=False)
        assert len(loaded_paths) == 9  # +2 v2 sessions, never reloaded the 7 native ones
    finally:
        _reset_v3_singleton()


def test_v3_lite_router_endpoints(monkeypatch):
    """Verify ?model=v3-lite routes work across /predict, /predict/batch, and /predict/upload."""
    b1, b2 = _chip_arrays(seed=22)
    payload = {"band_1": b1, "band_2": b2}
    fake_lite = {
        "probability_iceberg": 0.55,
        "predicted_class": "iceberg",
        "confidence": 0.55,
        "needs_review": True,
        "review_threshold": 0.87,
        "models": {
            "convnext_tiny": {"probability_iceberg": 0.58, "raw_tta_probability": 0.57, "orientation_spread": 0.03},
        },
        "conformal": {
            "prediction_set": ["Ship", "Iceberg"],
            "alpha_iceberg": 0.02,
            "alpha_ship": 0.05,
            "is_ambiguous": True,
            "q_iceberg": 0.893,
            "q_ship": 0.725,
        },
    }
    monkeypatch.setattr(predict_module, "log_prediction", lambda **kw: None)
    monkeypatch.setattr(predict_module.SARClassifierV3, "predict_lite", lambda *a, **k: fake_lite)

    r_single = client.post("/api/predict?model=v3-lite", json=payload)
    assert r_single.status_code == 200
    assert r_single.json()["model_version"] == "v3-lite"
    assert r_single.json()["conformal"]["prediction_set"] == ["Ship", "Iceberg"]
    assert r_single.json()["conformal"]["is_ambiguous"] is True

    r_batch = client.post("/api/predict/batch?model=v3-lite", json={"chips": [payload]})
    assert r_batch.status_code == 200
    assert r_batch.json()["results"][0]["model_version"] == "v3-lite"

    r_upload = client.post(
        "/api/predict/upload?model=v3-lite",
        files={"file": ("chip.json", json.dumps(payload).encode("utf-8"), "application/json")},
    )
    assert r_upload.status_code == 200
    assert r_upload.json()["model_version"] == "v3-lite"


def test_mondrian_conformal_sets_and_calibration():
    """Verify Mondrian finite-sample quantile calibration and singleton vs ambiguous prediction sets."""
    from conformal import compute_conformal_prediction_set, fit_mondrian_conformal

    rng = np.random.default_rng(42)
    y_true = np.array([1] * 200 + [0] * 200)
    probs = np.concatenate([rng.uniform(0.65, 0.99, 200), rng.uniform(0.01, 0.35, 200)])

    cal = fit_mondrian_conformal(probs, y_true, alpha_iceberg=0.02, alpha_ship=0.05)
    assert cal["empirical_coverage"]["iceberg"] >= 0.98
    assert cal["empirical_coverage"]["ship"] >= 0.95

    # Singleton iceberg
    c_ice = compute_conformal_prediction_set(0.95, q_iceberg=0.89, q_ship=0.72)
    assert c_ice["prediction_set"] == ["Iceberg"]
    assert c_ice["is_ambiguous"] is False

    # Singleton ship
    c_ship = compute_conformal_prediction_set(0.05, q_iceberg=0.89, q_ship=0.72)
    assert c_ship["prediction_set"] == ["Ship"]
    assert c_ship["is_ambiguous"] is False

    # Ambiguous overlap {Ship, Iceberg}
    c_amb = compute_conformal_prediction_set(0.55, q_iceberg=0.89, q_ship=0.72)
    assert c_amb["prediction_set"] == ["Ship", "Iceberg"]
    assert c_amb["is_ambiguous"] is True


def test_treeshap_additive_identity_and_eigencam_bounds(monkeypatch):
    """Verify TreeSHAP additivity (sum(contribs) == margin), Eigen-CAM 75x75 [0, 1] bounds, and /explain-v3."""
    from explain_v3 import ExplainV3Service, compute_eigencam_from_spatial
    from preprocessing.feature_extraction import get_feature_names

    b1, b2 = _chip_arrays(seed=33)
    n_feats = len(get_feature_names())

    # 1. TreeSHAP additive check against deterministic mock booster
    raw_contribs = np.linspace(-0.08, 0.12, n_feats + 1, dtype=np.float32)

    class _MockShapBooster:
        def predict(self, _dmat, pred_contribs=False, output_margin=False):
            if pred_contribs:
                return raw_contribs.reshape(1, -1)
            if output_margin:
                return np.array([float(raw_contribs.sum())], dtype=np.float32)
            return np.array([0.5], dtype=np.float32)

    monkeypatch.setattr(inference_v3.SARClassifierV3, "_xgb_booster", _MockShapBooster())
    shap_out = ExplainV3Service.compute_shap_xgb(b1, b2)
    assert shap_out["base_bias"] == pytest.approx(float(raw_contribs[-1]), abs=1e-5)
    assert shap_out["raw_margin"] == pytest.approx(float(raw_contribs.sum()), abs=1e-4)
    assert len(shap_out["top_positive"]) <= 8
    assert len(shap_out["top_negative"]) <= 8
    assert all(item["shap_value"] > 0 for item in shap_out["top_positive"])
    assert all(item["shap_value"] < 0 for item in shap_out["top_negative"])

    # 2. Eigen-CAM SVD math + [0, 1] normalization + PNG overlay
    spatial = np.random.default_rng(5).normal(0.5, 1.0, (768, 4, 4)).astype(np.float32)
    cam = compute_eigencam_from_spatial(spatial)
    assert cam.shape == (75, 75)
    assert float(cam.min()) >= 0.0
    assert float(cam.max()) <= 1.0

    class _FakeInput:
        name = "sar_image_input"

    class _FakeOutput:
        def __init__(self, name):
            self.name = name

    class _FakeCamSess:
        def get_inputs(self):
            return [_FakeInput()]

        def get_outputs(self):
            return [_FakeOutput("logit"), _FakeOutput("/core/backbone/stages/stages.3/blocks/blocks.2/Add_output_0")]

        def run(self, out_names, feeds):
            arr = next(iter(feeds.values()))
            assert arr.shape == (1, 75, 75, 3)
            assert len(out_names) == 2
            return [np.array([1.25], dtype=np.float32), spatial[None, ...]]

    monkeypatch.setattr(inference_v3.SARClassifierV3, "_sessions", {"convnext_tiny": [_FakeCamSess()]})
    monkeypatch.setattr(inference_v3.SARClassifierV3, "predict", lambda *a, **k: {
        "probability_iceberg": 0.88,
        "predicted_class": "iceberg",
        "confidence": 0.88,
        "needs_review": False,
        "review_threshold": 0.84,
        "models": {"convnext_tiny": {"probability_iceberg": 0.88, "raw_tta_probability": 0.86, "orientation_spread": 0.02}},
    })
    monkeypatch.setattr(predict_module, "log_prediction", lambda **kw: None)

    r_exp = client.post("/api/predict/explain-v3", json={"band_1": b1, "band_2": b2})
    assert r_exp.status_code == 200
    eb = r_exp.json()
    hm = np.asarray(eb["eigencam"]["heatmap"])
    assert hm.shape == (75, 75)
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
    assert eb["eigencam"]["overlay_png_base64"].startswith("data:image/png;base64,")
    assert eb["eigencam"]["active_focus_pct"] == pytest.approx(float(np.mean(hm >= 0.5) * 100.0), abs=0.05)
    assert eb["eigencam"]["mean_activation_pct"] == pytest.approx(float(np.mean(hm) * 100.0), abs=0.05)

    r_comb = client.post("/api/predict?model=v3&include_explain=true", json={"band_1": b1, "band_2": b2})
    assert r_comb.status_code == 200
    assert r_comb.json()["explain_v3"]["tree_shap"]["raw_margin"] == pytest.approx(float(raw_contribs.sum()), abs=1e-4)
    _reset_v3_singleton()


def test_real_treeshap_and_eigencam_and_v3_lite_end_to_end():
    """Verify real shipped XGBoost TreeSHAP additivity, ConvNeXt Eigen-CAM, and v3-lite conformal output."""
    if not SARClassifierV3.is_available_lite():
        pytest.skip("v3-lite artifacts not fully present locally; skipping real-artifact check.")
    import xgboost as xgb
    from explain_v3 import ExplainV3Service, _get_xgb_booster
    from preprocessing.feature_extraction import extract_features_dict

    _reset_v3_singleton()
    b1, b2 = _chip_arrays(seed=27)

    lite_out = SARClassifierV3.predict_lite(b1, b2, inc_angle=None)
    assert 0.0 <= lite_out["probability_iceberg"] <= 1.0
    assert set(lite_out["models"]) == {"small_cnn_raw", "convnext_tiny", "densenet121_crop45", "xgb_angle_free"}
    assert "conformal" in lite_out
    assert lite_out["conformal"]["prediction_set"] in (["Ship"], ["Iceberg"], ["Ship", "Iceberg"], [])

    explain = ExplainV3Service.explain(b1, b2)
    booster = _get_xgb_booster()
    feats = extract_features_dict(b1, b2)
    dmat = xgb.DMatrix(
        np.array(list(feats.values()), dtype=np.float32).reshape(1, -1),
        feature_names=[f"f{i}" for i in range(len(feats))],
    )
    direct_margin = float(booster.predict(dmat, output_margin=True)[0])
    assert explain["tree_shap"]["raw_margin"] == pytest.approx(direct_margin, abs=1e-4)

    hm = np.asarray(explain["eigencam"]["heatmap"])
    assert hm.shape == (75, 75)
    assert np.isfinite(hm).all()
    assert float(hm.min()) >= 0.0 and float(hm.max()) <= 1.0
    assert float(hm.max()) == pytest.approx(1.0, abs=1e-5)
    assert 0.0 < explain["eigencam"]["active_focus_pct"] <= 100.0
    assert 0.0 < explain["eigencam"]["mean_activation_pct"] <= 100.0


def test_eigencam_signed_negative_mean_polarity_and_stats():
    """Verify signed negative-mean ConvNeXt tensors do not flip to zero and yield accurate stats."""
    from explain_v3 import compute_eigencam_from_spatial

    rng = np.random.default_rng(101)
    # Build signed (768, 4, 4) tensor where mat.mean(axis=0) < 0 everywhere, yet center [1:3, 1:3] has high RMS energy
    spatial = rng.normal(-0.2, 0.05, (768, 4, 4)).astype(np.float32)
    # Anti-correlated channel signs on center so signed mean remains negative (~-0.15) while RMS energy spikes
    spatial[:384, 1:3, 1:3] = 5.0
    spatial[384:, 1:3, 1:3] = -5.3
    assert np.all(spatial.mean(axis=0) < 0.0)

    cam = compute_eigencam_from_spatial(spatial, target_size=75)
    assert cam.shape == (75, 75)
    assert float(cam.max()) == pytest.approx(1.0, abs=1e-5)
    assert float(cam[37, 37]) > 0.75
    assert float(cam[0, 0]) == pytest.approx(0.0, abs=1e-5)
    assert float(np.mean(cam >= 0.5)) > 0.10
    assert float(np.mean(cam)) > 0.10


def test_missing_tensorflow_graceful_prewarm_and_503_recommends_explain_v3(caplog, monkeypatch):
    """When TensorFlow is absent (slim production container), _prewarm_gradcam logs INFO and /gradcam returns 503."""
    import logging
    import sys
    from gradcam import GradCamService
    from main import _prewarm_gradcam

    monkeypatch.setitem(sys.modules, "tensorflow", None)
    monkeypatch.setattr(GradCamService, "_model", None)
    monkeypatch.setattr(GradCamService, "_tf", None)

    with caplog.at_level(logging.INFO):
        _prewarm_gradcam()

    info_msgs = [rec.message for rec in caplog.records if rec.levelno == logging.INFO]
    error_msgs = [rec.message for rec in caplog.records if rec.levelno >= logging.ERROR]
    assert any("TensorFlow runtime not installed" in m for m in info_msgs)
    assert not any("Grad-CAM" in m for m in error_msgs)

    b1, b2 = _chip_arrays(seed=39)
    r_gc = client.post("/api/predict/gradcam", json={"band_1": b1, "band_2": b2, "inc_angle": 38.0})
    assert r_gc.status_code == 503
    assert "/api/predict/explain-v3" in r_gc.json()["detail"]

    prod_req = (Path(__file__).resolve().parents[1] / "requirements-prod.txt").read_text(encoding="utf-8")
    for banned in ("tensorflow", "matplotlib", "pytest", "httpx"):
        assert banned not in prod_req.lower()


def test_hitl_migration_review_patch_and_csv_export(monkeypatch, tmp_path):
    """Verify safe ALTER TABLE migration, PATCH /api/history/{id}/review, and CSV audit export."""
    import csv
    import io
    import sqlite3
    import history

    legacy_db = tmp_path / "legacy_predictions.db"
    with sqlite3.connect(legacy_db) as conn:
        conn.execute(
            """
            CREATE TABLE predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                predicted_class TEXT NOT NULL,
                probability_iceberg REAL NOT NULL,
                confidence REAL NOT NULL,
                inc_angle REAL,
                model_used TEXT NOT NULL,
                source TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            INSERT INTO predictions (timestamp, predicted_class, probability_iceberg, confidence, inc_angle, model_used, source)
            VALUES ('2026-11-27T00:00:00Z', 'ship', 0.35, 0.65, NULL, 'ensemble_v3_lite', 'predict')
            """
        )
        conn.commit()

    old_db = history.get_db_path()
    monkeypatch.setenv("PREDICTIONS_DB_PATH", str(legacy_db))
    try:
        history.set_db_path(legacy_db)
        rows = history.get_history(limit=10)
        assert len(rows) == 1
        assert rows[0]["analyst_label"] is None

        monkeypatch.setenv("HISTORY_ENABLED", "true")
        r_rev = client.patch(
            f"/api/history/{rows[0]['id']}/review",
            json={"analyst_label": "Iceberg", "analyst_notes": "=cmd_check confirmed multi-keel"},
        )
        assert r_rev.status_code == 200
        body = r_rev.json()
        assert body["analyst_label"] == "Iceberg"
        assert body["reviewed_at"] is not None

        r_404 = client.patch("/api/history/999999/review", json={"analyst_label": "Ship"})
        assert r_404.status_code == 404

        r_csv = client.get("/api/history/export?format=csv")
        assert r_csv.status_code == 200
        assert "text/csv" in r_csv.headers["content-type"]
        parsed = list(csv.DictReader(io.StringIO(r_csv.text)))
        assert len(parsed) == 1
        assert parsed[0]["analyst_label"] == "Iceberg"
        assert parsed[0]["ground_truth_binary"] == "1"
        assert parsed[0]["is_override"] == "true"
        assert parsed[0]["analyst_notes"].startswith("'=cmd_check")
    finally:
        history.set_db_path(old_db)


def test_v3_tta_microbatch_sizes_and_gc_collect(monkeypatch, tmp_path):
    """Verify V3_TTA_BATCH_SIZE=1/4/8 parity and explicit gc.collect() cleanup after v3 inference."""
    cfg = _sample_v3_config()
    _write_stub_v3_dir(tmp_path, cfg)
    monkeypatch.setattr(inference_v3, "MODELS_DIR", tmp_path)
    _reset_v3_singleton()

    seen_shapes = []
    gc_calls = []

    class _FakeInput:
        name = "sar_image_input"

    class _BatchTrackingSession:
        def __init__(self, path, *args, **kwargs):
            self.fn = Path(path).name

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _out, feeds):
            arr = next(iter(feeds.values()))
            seen_shapes.append((self.fn, arr.shape))
            bs = int(arr.shape[0])
            # View-mean sensitive output (depends on pixel mean across each slice) to prove micro-batch parity
            per_view_mean = arr.mean(axis=(1, 2, 3)).astype(np.float32)
            if self.fn in ("v2_eff.onnx", "v2_cnn.onnx"):
                probs = 1.0 / (1.0 + np.exp(-np.clip(per_view_mean * 0.05, -4.0, 4.0)))
                return [probs.reshape(bs, 1)]
            return [(per_view_mean * 0.05).reshape(bs)]

    class _FakeBooster:
        def load_model(self, _path):
            pass

        def predict(self, _dmat, output_margin=False):
            return np.array([-0.25], dtype=np.float32)

    monkeypatch.setattr(inference_v3.ort, "InferenceSession", _BatchTrackingSession)
    monkeypatch.setattr(inference_v3.xgb, "Booster", _FakeBooster)
    monkeypatch.setattr(inference_v3.gc, "collect", lambda: gc_calls.append(1) or 0)

    try:
        b1, b2 = _chip_arrays(seed=41)
        monkeypatch.setenv("V3_PARALLEL_EXEC", "0")

        # Default batch size 1 -> 8 single-view micro-batches per session
        monkeypatch.delenv("V3_TTA_BATCH_SIZE", raising=False)
        out_bs1 = SARClassifierV3.predict(b1, b2)
        convnext_shapes_bs1 = [s for fn, s in seen_shapes if fn == "convnext.onnx"]
        assert convnext_shapes_bs1 == [(1, 75, 75, 3)] * 8
        assert len(gc_calls) >= 1

        # Batch size 4 -> 2 micro-batches of 4 with identical numerical outputs
        seen_shapes.clear()
        monkeypatch.setenv("V3_TTA_BATCH_SIZE", "4")
        out_bs4 = SARClassifierV3.predict(b1, b2)
        assert [s for fn, s in seen_shapes if fn == "convnext.onnx"] == [(4, 75, 75, 3)] * 2

        # Batch size 8 -> 1 batch of 8 with identical numerical outputs
        seen_shapes.clear()
        monkeypatch.setenv("V3_TTA_BATCH_SIZE", "8")
        out_bs8 = SARClassifierV3.predict(b1, b2)
        assert [s for fn, s in seen_shapes if fn == "convnext.onnx"] == [(8, 75, 75, 3)]

        assert out_bs1["probability_iceberg"] == pytest.approx(out_bs8["probability_iceberg"], abs=1e-6)
        assert out_bs4["probability_iceberg"] == pytest.approx(out_bs8["probability_iceberg"], abs=1e-6)
        assert out_bs1["models"]["convnext_tiny"] == pytest.approx(out_bs8["models"]["convnext_tiny"], abs=1e-6)
    finally:
        _reset_v3_singleton()


def test_low_memory_ort_options_and_release_memory_malloc_trim(monkeypatch, tmp_path):
    """Verify LOW_MEMORY_MODE=1 disables ORT CPU arenas/mem_pattern and release_memory invokes malloc_trim(0)."""
    import ort_utils

    captured = {}

    class _MockFactory:
        def __call__(self, path, sess_options=None, providers=None):
            captured["sess_options"] = sess_options
            return "low_mem_sess"

    monkeypatch.setenv("LOW_MEMORY_MODE", "1")
    out = ort_utils.create_ort_session(tmp_path / "dummy.onnx", session_factory=_MockFactory())
    assert out == "low_mem_sess"
    so = captured["sess_options"]
    assert so.enable_cpu_mem_arena is False
    assert so.enable_mem_pattern is False

    gc_calls = []
    trim_args = []

    class _FakeLibC:
        def malloc_trim(self, pad):
            trim_args.append(pad)
            return 1

    monkeypatch.setattr(ort_utils.gc, "collect", lambda: gc_calls.append(1) or 0)
    monkeypatch.setattr(ort_utils.sys, "platform", "linux")
    monkeypatch.setattr(ort_utils.ctypes, "CDLL", lambda name: _FakeLibC())

    ort_utils.release_memory()
    assert len(gc_calls) == 1
    assert trim_args == [0]


def test_low_memory_unload_sessions_and_startup_prewarm(monkeypatch):
    """Verify unload_sessions() clears v1/v2/v3/explain_v3 caches and LOW_MEMORY_MODE=1 prewarms only v3-lite."""
    import main
    import ort_utils
    from explain_v3 import ExplainV3Service
    from inference import SARClassifier
    from inference_v2 import SARClassifierV2

    release_calls = []
    monkeypatch.setattr(ort_utils, "release_memory", lambda: release_calls.append("ort"))
    monkeypatch.setattr("inference.release_memory", lambda: release_calls.append("v1"))
    monkeypatch.setattr("inference_v2.release_memory", lambda: release_calls.append("v2"))
    monkeypatch.setattr("inference_v3.release_memory", lambda: release_calls.append("v3"))
    monkeypatch.setattr("explain_v3.release_memory", lambda: release_calls.append("explain"))

    SARClassifier._session = object()
    SARClassifierV2._sessions = {"effv2s": object()}
    SARClassifierV3._sessions = {"convnext_tiny": [object()]}

    SARClassifier.unload_sessions()
    assert SARClassifier._session is None
    SARClassifierV2.unload_sessions()
    assert SARClassifierV2._sessions is None
    SARClassifierV3.unload_sessions()
    assert SARClassifierV3._sessions is None

    SARClassifierV3._sessions = {"convnext_tiny": [object()]}
    ExplainV3Service.unload_sessions()
    assert SARClassifierV3._sessions is None
    assert "explain" in release_calls and "v1" in release_calls and "v2" in release_calls and "v3" in release_calls

    prewarm_events = []
    monkeypatch.setenv("LOW_MEMORY_MODE", "1")
    monkeypatch.setattr(main.SARClassifierV3, "load", lambda lite=False: prewarm_events.append(("v3", lite)))
    monkeypatch.setattr(main, "_prewarm_v2", lambda: prewarm_events.append(("v2", False)))
    monkeypatch.setattr(main, "_prewarm_v3", lambda: prewarm_events.append(("v3_full", False)))
    monkeypatch.setattr(main, "_prewarm_gradcam", lambda: prewarm_events.append(("gradcam", False)))
    monkeypatch.setattr(main, "release_memory", lambda: prewarm_events.append(("release", True)))

    main._prewarm_models()
    assert prewarm_events == [("v3", True), ("release", True)]


def test_low_memory_angle_sweep_and_compare_swap_sequential(monkeypatch, tmp_path):
    """Verify /angle-sweep and /compare swap sessions cleanly, run sequentially at batch_size=1, and return 200 OK."""
    import inference
    from inference import SARClassifier
    from inference_v2 import SARClassifierV2
    from xgb_inference import XGBoostBaselineClassifier

    dummy_onnx = tmp_path / "sar_classifier.onnx"
    dummy_onnx.write_bytes(b"stub")
    monkeypatch.setenv("LOW_MEMORY_MODE", "1")
    monkeypatch.setattr(inference, "MODEL_PATH", dummy_onnx)
    monkeypatch.setattr(predict_module, "log_prediction", lambda **kw: None)

    events = []
    seen_shapes = []

    class _FakeResNetSess:
        def run(self, _out, feeds):
            img = feeds["sar_image_input"]
            ang = feeds["inc_angle_input"]
            seen_shapes.append((tuple(img.shape), tuple(ang.shape)))
            events.append("v1_run")
            assert img.shape == (1, 75, 75, 3)
            assert ang.shape == (1, 1)
            return [np.array([[0.32]], dtype=np.float32)]

    monkeypatch.setattr(inference.ort, "InferenceSession", lambda *a, **k: _FakeResNetSess())

    orig_v3_unload = SARClassifierV3.unload_sessions
    orig_v2_unload = SARClassifierV2.unload_sessions
    orig_v1_unload = SARClassifier.unload_sessions

    def _track_v3_unload():
        events.append("unload_v3")
        orig_v3_unload()

    def _track_v2_unload():
        events.append("unload_v2")
        orig_v2_unload()

    def _track_v1_unload():
        events.append("unload_v1")
        orig_v1_unload()

    monkeypatch.setattr(SARClassifierV3, "unload_sessions", _track_v3_unload)
    monkeypatch.setattr(SARClassifierV2, "unload_sessions", _track_v2_unload)
    monkeypatch.setattr(SARClassifier, "unload_sessions", _track_v1_unload)

    SARClassifier._session = None
    SARClassifierV3._sessions = {"convnext_tiny": [object()]}
    SARClassifierV2._sessions = {"effv2s": object()}

    try:
        b1, b2 = _chip_arrays(seed=51)

        # 1. Angle sweep with 15 angles -> swapped out v3/v2, capped <= 11 sequential batch_size=1 steps, unloaded v1
        resp_sweep = client.post(
            "/api/predict/angle-sweep",
            json={"band_1": b1, "band_2": b2, "angles": list(range(20, 50, 2))},
        )
        assert resp_sweep.status_code == 200
        pts = resp_sweep.json()["points"]
        assert len(pts) == 11
        assert len(seen_shapes) == 11
        assert all(s == ((1, 75, 75, 3), (1, 1)) for s in seen_shapes)
        assert SARClassifierV3._sessions is None
        assert SARClassifierV2._sessions is None
        assert SARClassifier._session is None
        assert events[:2] == ["unload_v3", "unload_v2"]
        assert events[-1] == "unload_v1"

        # 2. Compare models -> swapped out v3/v2, ran v1 ResNet50, unloaded v1 BEFORE XGBoost ran
        events.clear()
        seen_shapes.clear()
        SARClassifierV3._sessions = {"convnext_tiny": [object()]}
        SARClassifierV2._sessions = {"effv2s": object()}

        def _fake_xgb_predict(b1_in, b2_in, inc_angle=None):
            events.append("xgb_run")
            assert SARClassifier._session is None, "v1 ResNet50 must be unloaded before XGBoost runs"
            return 0.72, "iceberg", 0.72, 4.2, {"glcm_hh_contrast_d1": 1.2, "diff_skew": 0.1}

        monkeypatch.setattr(XGBoostBaselineClassifier, "predict", _fake_xgb_predict)
        monkeypatch.setattr(XGBoostBaselineClassifier, "get_top_feature_names", lambda limit=7: ["glcm_hh_contrast_d1"])

        resp_cmp = client.post(
            "/api/predict/compare",
            json={"band_1": b1, "band_2": b2, "inc_angle": 39.5},
        )
        assert resp_cmp.status_code == 200
        body = resp_cmp.json()
        assert body["resnet"]["predicted_class"] == "ship"
        assert body["xgboost"]["predicted_class"] == "iceberg"
        assert events == ["unload_v3", "unload_v2", "v1_run", "unload_v1", "xgb_run"]
        assert SARClassifier._session is None
    finally:
        SARClassifier._session = None
        SARClassifierV2._sessions = None
        _reset_v3_singleton()


def test_low_memory_real_onnx_v3_lite_sweep_and_compare_cycle(monkeypatch, synthetic_chip):
    """End-to-end check with real local ONNX models under LOW_MEMORY_MODE=1."""
    import inference
    import xgb_inference
    from inference import SARClassifier

    if not (
        SARClassifierV3.is_available_lite()
        and inference.MODEL_PATH.exists()
        and xgb_inference.MODEL_PATH.exists()
    ):
        pytest.skip("Full local ONNX/XGBoost artifacts not present; skipping real low-memory cycle.")

    monkeypatch.setenv("LOW_MEMORY_MODE", "1")
    monkeypatch.setenv("V3_TTA_BATCH_SIZE", "1")
    monkeypatch.setenv("V3_PARALLEL_EXEC", "0")
    SARClassifier._session = None
    _reset_v3_singleton()

    try:
        b1, b2, ang = synthetic_chip["band_1"], synthetic_chip["band_2"], synthetic_chip["inc_angle"]

        r_lite = client.post("/api/predict?model=v3-lite", json={"band_1": b1, "band_2": b2})
        assert r_lite.status_code == 200
        assert SARClassifierV3._sessions is not None

        r_sweep = client.post("/api/predict/angle-sweep", json={"band_1": b1, "band_2": b2})
        assert r_sweep.status_code == 200
        assert len(r_sweep.json()["points"]) == 9
        assert SARClassifierV3._sessions is None
        assert SARClassifier._session is None

        r_cmp = client.post("/api/predict/compare", json={"band_1": b1, "band_2": b2, "inc_angle": ang})
        assert r_cmp.status_code == 200
        assert SARClassifier._session is None

        r_lite2 = client.post("/api/predict?model=v3-lite", json={"band_1": b1, "band_2": b2})
        assert r_lite2.status_code == 200
        assert r_lite2.json()["predicted_class"] == r_lite.json()["predicted_class"]
    finally:
        SARClassifier._session = None
        _reset_v3_singleton()


def test_v3_lite_tta_views_reduces_onnx_calls_without_changing_v3(monkeypatch, tmp_path):
    """Verify V3_LITE_TTA_VIEWS clamps to [1, 8], cuts v3-lite ONNX calls, and keeps full v3 at 8 views."""
    import ort_utils

    cfg = _sample_v3_config()
    cfg["v3_lite"] = _sample_v3_lite_block()
    _write_stub_v3_dir(tmp_path, cfg)
    monkeypatch.setattr(inference_v3, "MODELS_DIR", tmp_path)
    _reset_v3_singleton()

    calls = []

    class _FakeInput:
        name = "sar_image_input"

    class _CallTrackingSession:
        def __init__(self, path, *args, **kwargs):
            self.fn = Path(path).name

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _out, feeds):
            arr = next(iter(feeds.values()))
            calls.append((self.fn, tuple(arr.shape)))
            bs = int(arr.shape[0])
            if self.fn in ("v2_eff.onnx", "v2_cnn.onnx"):
                return [np.full((bs, 1), 0.72, dtype=np.float32)]
            return [np.full((bs,), 0.85, dtype=np.float32)]

    class _FakeBooster:
        def load_model(self, _path):
            pass

        def predict(self, _dmat, output_margin=False):
            return np.array([-0.25], dtype=np.float32)

    monkeypatch.setattr(inference_v3.ort, "InferenceSession", _CallTrackingSession)
    monkeypatch.setattr(inference_v3.xgb, "Booster", _FakeBooster)

    try:
        # Check env clamping & defaults
        monkeypatch.setenv("LOW_MEMORY_MODE", "0")
        monkeypatch.delenv("V3_LITE_TTA_VIEWS", raising=False)
        assert ort_utils.get_v3_lite_tta_views() == 8

        monkeypatch.setenv("LOW_MEMORY_MODE", "1")
        assert ort_utils.get_v3_lite_tta_views() == 2

        monkeypatch.setenv("V3_LITE_TTA_VIEWS", "0")
        assert ort_utils.get_v3_lite_tta_views() == 1

        monkeypatch.setenv("V3_LITE_TTA_VIEWS", "99")
        assert ort_utils.get_v3_lite_tta_views() == 8

        monkeypatch.setenv("V3_PARALLEL_EXEC", "0")
        monkeypatch.setenv("V3_TTA_BATCH_SIZE", "1")
        b1, b2 = _chip_arrays(seed=61)

        # V3_LITE_TTA_VIEWS=2 -> 2 views per v3-lite session, 0 v2 calls
        monkeypatch.setenv("V3_LITE_TTA_VIEWS", "2")
        SARClassifierV3.predict_lite(b1, b2)
        assert sum(1 for fn, _ in calls if fn == "convnext.onnx") == 2
        assert sum(1 for fn, _ in calls if fn == "densenet.onnx") == 2
        assert sum(1 for fn, _ in calls if fn.startswith("small_f")) == 10
        assert sum(1 for fn, _ in calls if fn.startswith("v2_")) == 0
        assert all(shape == (1, 75, 75, 3) for _, shape in calls)

        # V3_LITE_TTA_VIEWS=1 -> 1 view per v3-lite session (single identity view)
        calls.clear()
        monkeypatch.setenv("V3_LITE_TTA_VIEWS", "1")
        SARClassifierV3.predict_lite(b1, b2)
        assert sum(1 for fn, _ in calls if fn == "convnext.onnx") == 1
        assert sum(1 for fn, _ in calls if fn == "densenet.onnx") == 1
        assert sum(1 for fn, _ in calls if fn.startswith("small_f")) == 5
        assert sum(1 for fn, _ in calls if fn.startswith("v2_")) == 0

        # Full v3 MUST still execute full 8-view TTA across all 6 models even with V3_LITE_TTA_VIEWS=1
        calls.clear()
        SARClassifierV3.predict(b1, b2, variant="v3")
        assert sum(1 for fn, _ in calls if fn == "convnext.onnx") == 8
        assert sum(1 for fn, _ in calls if fn == "densenet.onnx") == 8
        assert sum(1 for fn, _ in calls if fn.startswith("small_f")) == 40
        assert sum(1 for fn, _ in calls if fn == "v2_eff.onnx") == 8
        assert sum(1 for fn, _ in calls if fn == "v2_cnn.onnx") == 8
    finally:
        _reset_v3_singleton()


def test_inference_cache_hits_lru_and_testing_guard(monkeypatch):
    """Verify bounded LRU inference cache hits across 4 endpoints, TESTING=1 bypass, and SQLite logging."""
    from inference_cache import (
        BoundedInferenceCache,
        clear_inference_cache,
        compute_inference_cache_key,
        get_inference_cache_stats,
    )
    from explain_v3 import ExplainV3Service
    from inference import SARClassifier
    from xgb_inference import XGBoostBaselineClassifier

    b1, b2 = _chip_arrays(seed=73)
    clear_inference_cache()

    # 1. LRU eviction & key isolation on standalone cache instance
    monkeypatch.setenv("TESTING", "0")
    lru = BoundedInferenceCache(maxsize=3)
    lru.set("k1", {"v": 1})
    lru.set("k2", {"v": 2})
    lru.set("k3", {"v": 3})
    assert lru.get("k1") == {"v": 1}  # promote k1
    lru.set("k4", {"v": 4})  # evicts k2
    assert lru.get("k2") is None
    assert lru.get("k1") == {"v": 1}
    assert lru.get("k3") == {"v": 3}
    assert lru.get("k4") == {"v": 4}

    key_a = compute_inference_cache_key("/api/predict", "v3-lite", 38.12341, b1, b2)
    key_a_rounded = compute_inference_cache_key("/api/predict", "v3-lite", 38.12344, b1, b2)
    key_b_angle = compute_inference_cache_key("/api/predict", "v3-lite", 38.5000, b1, b2)
    b1_diff = list(b1)
    b1_diff[0] += 0.01
    key_b_pixels = compute_inference_cache_key("/api/predict", "v3-lite", 38.12341, b1_diff, b2)
    assert key_a == key_a_rounded
    assert key_a != key_b_angle
    assert key_a != key_b_pixels

    counts = {"predict": 0, "explain": 0, "sweep": 0, "resnet": 0, "xgb": 0, "log": 0}
    fake_lite = {
        "probability_iceberg": 0.94,
        "predicted_class": "iceberg",
        "confidence": 0.94,
        "needs_review": False,
        "review_threshold": 0.87,
        "models": {
            "convnext_tiny": {"probability_iceberg": 0.94, "raw_tta_probability": 0.93, "orientation_spread": 0.01},
        },
        "conformal": {
            "prediction_set": ["Iceberg"],
            "alpha_iceberg": 0.02,
            "alpha_ship": 0.05,
            "is_ambiguous": False,
            "q_iceberg": 0.893,
            "q_ship": 0.725,
        },
    }
    fake_explain = {
        "tree_shap": {
            "base_bias": 0.0,
            "raw_margin": 1.2,
            "shap_probability": 0.7685,
            "top_positive": [],
            "top_negative": [],
            "top_features": [],
            "latency_ms": 2.1,
        },
        "eigencam": {
            "heatmap": [[0.5] * 75 for _ in range(75)],
            "overlay_png_base64": "data:image/png;base64,stub",
            "layer_used": "stage3",
            "convnext_raw_logit": 1.5,
            "spatial_shape": [1, 768, 4, 4],
            "latency_ms": 8.4,
        },
        "latency_ms": 10.5,
    }

    def _fake_predict_lite(*_a, **_k):
        counts["predict"] += 1
        return fake_lite

    def _fake_explain(*_a, **_k):
        counts["explain"] += 1
        return fake_explain

    def _fake_sweep(*_a, **_k):
        counts["sweep"] += 1
        return [{"angle": 30.0, "probability_iceberg": 0.25}, {"angle": 46.0, "probability_iceberg": 0.65}]

    def _fake_resnet(*_a, **_k):
        counts["resnet"] += 1
        return 0.22, "ship", 0.78

    def _fake_xgb(*_a, **_k):
        counts["xgb"] += 1
        return 0.18, "ship", 0.82, 3.0, {"glcm_hh_contrast_d1": 1.0, "diff_skew": 0.1}

    def _fake_log(**_kw):
        counts["log"] += 1
        return 500 + counts["log"]

    monkeypatch.setattr(predict_module.SARClassifierV3, "predict_lite", _fake_predict_lite)
    monkeypatch.setattr(ExplainV3Service, "explain", classmethod(lambda cls, *a, **k: _fake_explain()))
    monkeypatch.setattr(SARClassifier, "angle_sweep", classmethod(lambda cls, *a, **k: _fake_sweep()))
    monkeypatch.setattr(SARClassifier, "predict", classmethod(lambda cls, *a, **k: _fake_resnet()))
    monkeypatch.setattr(XGBoostBaselineClassifier, "predict", classmethod(lambda cls, *a, **k: _fake_xgb()))
    monkeypatch.setattr(XGBoostBaselineClassifier, "get_top_feature_names", classmethod(lambda cls, limit=7: ["glcm_hh_contrast_d1"]))
    monkeypatch.setattr(predict_module, "log_prediction", _fake_log)

    try:
        # 2. Under TESTING=1 (pytest default), cache is bypassed
        monkeypatch.setenv("TESTING", "1")
        r1_t = client.post("/api/predict?model=v3-lite", json={"band_1": b1, "band_2": b2, "inc_angle": 38.0})
        r2_t = client.post("/api/predict?model=v3-lite", json={"band_1": b1, "band_2": b2, "inc_angle": 38.0})
        assert r1_t.status_code == 200 and r2_t.status_code == 200
        assert counts["predict"] == 2

        # 3. With TESTING=0, repeat requests hit cache cleanly while SQLite prediction_id still increments
        clear_inference_cache()
        counts["predict"] = 0
        counts["log"] = 0
        monkeypatch.setenv("TESTING", "0")

        r1 = client.post("/api/predict?model=v3-lite", json={"band_1": b1, "band_2": b2, "inc_angle": 38.0})
        r2 = client.post("/api/predict?model=v3-lite", json={"band_1": b1, "band_2": b2, "inc_angle": 38.0})
        assert r1.status_code == 200 and r2.status_code == 200
        assert counts["predict"] == 1
        assert counts["log"] == 2
        assert r1.json()["prediction_id"] == 501
        assert r2.json()["prediction_id"] == 502
        assert r2.json()["probability_iceberg"] == pytest.approx(0.94)

        re1 = client.post("/api/predict/explain-v3?model=v3-lite", json={"band_1": b1, "band_2": b2})
        re2 = client.post("/api/predict/explain-v3?model=v3-lite", json={"band_1": b1, "band_2": b2})
        assert re1.status_code == 200 and re2.status_code == 200
        assert counts["explain"] == 1

        rs1 = client.post("/api/predict/angle-sweep", json={"band_1": b1, "band_2": b2})
        rs2 = client.post("/api/predict/angle-sweep", json={"band_1": b1, "band_2": b2})
        assert rs1.status_code == 200 and rs2.status_code == 200
        assert counts["sweep"] == 1

        rc1 = client.post("/api/predict/compare", json={"band_1": b1, "band_2": b2, "inc_angle": 39.5})
        rc2 = client.post("/api/predict/compare", json={"band_1": b1, "band_2": b2, "inc_angle": 39.5})
        assert rc1.status_code == 200 and rc2.status_code == 200
        assert counts["resnet"] == 1 and counts["xgb"] == 1

        stats = get_inference_cache_stats()
        assert stats["size"] == 4
        assert stats["hits"] >= 4
    finally:
        clear_inference_cache()




