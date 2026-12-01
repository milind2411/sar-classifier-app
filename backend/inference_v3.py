"""
ONNX + GBDT Level-2 logit-stacking inference for the v3 angle-free SAR ensemble.

Level-1 models (strictly invariant to inc_angle):
  1. small_cnn_raw (5-fold ONNX bag): raw [HH, HV, 0.5*(HH+HV)] + 8-view D4 TTA -> mean logit
  2. convnext_tiny: raw [HH, HV, 0.5*(HH+HV)] + 8-view D4 TTA -> mean logit
  3. densenet121_crop45: hybrid [HH, HV, log1p((10^(HH/10)+10^(HV/10))*100)] + 8-view D4 TTA -> mean logit
  4. xgb_angle_free: 58 angle-free GLCM/clutter/radiometry/morphology features -> raw XGBoost margin
  5. v2_effv2s_lee: 7x7 Lee + 8-view TTA via shipped v2 ONNX -> _logit(mean_prob) / v2_temp
  6. v2_small_cnn_lee: 7x7 Lee + 8-view TTA via shipped v2 ONNX -> _logit(mean_prob) / v2_temp

Level-2 stacking (`stack_mode == "logit_stack_l2"`):
  cal_logit_i = raw_logit_i / v3_temperatures[name_i]
  z = intercept + sum(weight_i * cal_logit_i)
  prob_iceberg = sigmoid(z), needs_review = confidence < review_threshold
"""

from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
from pathlib import Path
import threading
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort
import xgboost as xgb

import inference_v2
from conformal import compute_conformal_prediction_set
from inference_v2 import CLIP, SARClassifierV2, _logit, _sigmoid
from ort_utils import (
    create_ort_session,
    get_tta_batch_size,
    get_v3_lite_tta_views,
    is_low_memory_mode,
    release_memory,
    run_session_microbatched,
)
from preprocessing.feature_extraction import extract_features_dict
from preprocessing.preprocessing_v2 import CHIP_SIZE, process_chip_v2, tta_views
import xgb_inference
from xgb_inference import XGBoostBaselineClassifier

MODELS_DIR = Path(__file__).parent / "models"
V3_CONFIG_FILENAME = "v3_config.json"
DEFAULT_V2_TEMPERATURES = {"effv2s": 0.8143, "small_cnn": 0.8317}
LITE_ARTIFACT_KEYS = ("small_cnn_raw", "convnext_tiny", "densenet121_crop45", "xgb_angle_free")
V2_ARTIFACT_KEYS = ("v2_effv2s_lee", "v2_small_cnn_lee")

_EXECUTOR_LOCK = threading.Lock()
_EXECUTOR: Optional[ThreadPoolExecutor] = None
_EXECUTOR_WORKERS: Optional[int] = None

_SEMAPHORE_LOCK = threading.Lock()
_SEMAPHORE_LIMIT = max(1, int(os.getenv("MAX_CONCURRENT_INFERENCE", "2")))
_INFERENCE_SEMAPHORE = threading.BoundedSemaphore(_SEMAPHORE_LIMIT)


def _get_parallel_executor() -> ThreadPoolExecutor:
    """Return a reusable ThreadPoolExecutor sized by V3_PARALLEL_WORKERS (default 4)."""
    global _EXECUTOR, _EXECUTOR_WORKERS
    workers = max(1, int(os.getenv("V3_PARALLEL_WORKERS", "4")))
    if _EXECUTOR is None or _EXECUTOR_WORKERS != workers:
        with _EXECUTOR_LOCK:
            if _EXECUTOR is None or _EXECUTOR_WORKERS != workers:
                _EXECUTOR = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="sar-v3")
                _EXECUTOR_WORKERS = workers
    return _EXECUTOR


def _get_inference_semaphore() -> threading.BoundedSemaphore:
    """Return module-level bounded semaphore limiting concurrent v3 inferences."""
    global _INFERENCE_SEMAPHORE, _SEMAPHORE_LIMIT
    limit = max(1, int(os.getenv("MAX_CONCURRENT_INFERENCE", "2")))
    if limit != _SEMAPHORE_LIMIT:
        with _SEMAPHORE_LOCK:
            if limit != _SEMAPHORE_LIMIT:
                _INFERENCE_SEMAPHORE = threading.BoundedSemaphore(limit)
                _SEMAPHORE_LIMIT = limit
    return _INFERENCE_SEMAPHORE


def _slice_tta_views(composite: np.ndarray, max_views: int) -> np.ndarray:
    """Return up to max_views contiguous NHWC D4 TTA views from canonical 8-view ordering."""
    all_views = tta_views(composite)
    if max_views >= len(all_views):
        return all_views
    return np.ascontiguousarray(all_views[:max_views], dtype=np.float32)


def build_raw_mean_composite(raw_band_1, raw_band_2) -> np.ndarray:
    """Return (75, 75, 3) float32 unfiltered dB composite: [HH, HV, 0.5*(HH+HV)]."""
    hh = np.asarray(raw_band_1, dtype=np.float32).reshape(CHIP_SIZE, CHIP_SIZE)
    hv = np.asarray(raw_band_2, dtype=np.float32).reshape(CHIP_SIZE, CHIP_SIZE)
    return np.stack([hh, hv, 0.5 * (hh + hv)], axis=-1).astype(np.float32)


def build_hybrid_power_composite(raw_band_1, raw_band_2) -> np.ndarray:
    """Return (75, 75, 3) float32 composite: [HH_dB, HV_dB, log1p((10^(HH/10)+10^(HV/10))*100)]."""
    hh = np.asarray(raw_band_1, dtype=np.float32).reshape(CHIP_SIZE, CHIP_SIZE)
    hv = np.asarray(raw_band_2, dtype=np.float32).reshape(CHIP_SIZE, CHIP_SIZE)
    p_sum = (
        np.power(10.0, np.clip(hh, -60.0, 60.0) / 10.0, dtype=np.float32)
        + np.power(10.0, np.clip(hv, -60.0, 60.0) / 10.0, dtype=np.float32)
    )
    hybrid = np.log1p(p_sum * np.float32(100.0))
    return np.stack([hh, hv, hybrid], axis=-1).astype(np.float32)


class SARClassifierV3:
    _sessions: Optional[Dict[str, List[ort.InferenceSession]]] = None
    _config: Optional[dict] = None
    _v2_temps: Optional[Dict[str, float]] = None
    _xgb_booster: Optional[xgb.Booster] = None
    _use_shared_xgb_service: bool = True
    _lock = threading.Lock()

    @classmethod
    def _config_path(cls) -> Path:
        return MODELS_DIR / V3_CONFIG_FILENAME

    @classmethod
    def _is_loaded_for(cls, lite: bool) -> bool:
        sessions = cls._sessions
        if sessions is None or cls._config is None:
            return False
        if not all(k in sessions for k in ("small_cnn_raw", "convnext_tiny", "densenet121_crop45")):
            return False
        if lite:
            return True
        return "v2_effv2s_lee" in sessions and "v2_small_cnn_lee" in sessions

    @classmethod
    def is_available(cls) -> bool:
        """Return True only when v3_config.json and every configured Level-1 artifact exist."""
        cfg_path = cls._config_path()
        if not cfg_path.exists():
            return False
        try:
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
            artifacts = config["artifacts"]
            for value in artifacts.values():
                filenames = value if isinstance(value, list) else [value]
                for fn in filenames:
                    if not (MODELS_DIR / fn).exists():
                        return False
            return True
        except Exception:
            return False

    @classmethod
    def is_available_lite(cls) -> bool:
        """Return True when v3_config.json defines v3_lite and all 4 native artifacts exist."""
        cfg_path = cls._config_path()
        if not cfg_path.exists():
            return False
        try:
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(config.get("v3_lite"), dict):
                return False
            artifacts = config["artifacts"]
            for key in LITE_ARTIFACT_KEYS:
                value = artifacts[key]
                filenames = value if isinstance(value, list) else [value]
                for fn in filenames:
                    if not (MODELS_DIR / fn).exists():
                        return False
            return True
        except Exception:
            return False

    @classmethod
    def _extract_meta_block(cls, section: dict, loaded: bool) -> dict:
        meta = section.get("meta_learner", {})
        members = list(meta.get("feature_order", []))
        raw_weights = list(meta.get("weights", []))
        weights = {name: float(w) for name, w in zip(members, raw_weights)}
        return {
            "loaded": loaded,
            "uses_inc_angle": bool(section.get("uses_inc_angle", False)),
            "review_threshold": float(section["review_threshold"]) if "review_threshold" in section else None,
            "stack_mode": section.get("stack_mode"),
            "members": members,
            "weights": weights,
            "nested_cv_metrics": section.get("nested_cv_metrics"),
            "conformal": section.get("conformal"),
        }

    @classmethod
    def get_metadata(cls) -> dict:
        """Read v3 configuration metadata from v3_config.json with safe defaults when absent."""
        loaded = cls._is_loaded_for(lite=False)
        cfg_path = cls._config_path()
        if not cfg_path.exists():
            return cls._extract_meta_block({}, loaded=loaded)
        try:
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
            return cls._extract_meta_block(config, loaded=loaded)
        except Exception:
            return cls._extract_meta_block({}, loaded=loaded)

    @classmethod
    def get_lite_metadata(cls) -> Optional[dict]:
        """Read v3_lite configuration metadata from v3_config.json when present."""
        loaded = cls._is_loaded_for(lite=True)
        cfg_path = cls._config_path()
        if not cfg_path.exists():
            return None
        try:
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
            lite_cfg = config.get("v3_lite")
            if not isinstance(lite_cfg, dict):
                return None
            return cls._extract_meta_block(lite_cfg, loaded=loaded)
        except Exception:
            return None

    @classmethod
    def load(cls, lite: bool = False) -> None:
        """Thread-safe lazy initialization with double-checked locking (lite=True skips v2 ONNX sessions)."""
        if cls._is_loaded_for(lite=lite):
            return

        with cls._lock:
            if cls._is_loaded_for(lite=lite):
                return

            cfg_path = cls._config_path()
            if not cfg_path.exists():
                raise FileNotFoundError(
                    f"{cfg_path} not found. Place trained v3 artifacts in backend/models/."
                )
            config = json.loads(cfg_path.read_text(encoding="utf-8"))
            if config.get("meta_learner", {}).get("use_regime_features"):
                raise ValueError("Regime features are not supported by v3 inference.")

            artifacts = config["artifacts"]
            required_keys = LITE_ARTIFACT_KEYS if lite else tuple(artifacts.keys())
            for key in required_keys:
                if key not in artifacts:
                    raise FileNotFoundError(f"Missing artifact key '{key}' in {cfg_path.name}")
                value = artifacts[key]
                filenames = value if isinstance(value, list) else [value]
                for fn in filenames:
                    if not (MODELS_DIR / fn).exists():
                        raise FileNotFoundError(f"v3 artifact not found at {MODELS_DIR / fn}")

            sessions: Dict[str, List[ort.InferenceSession]] = dict(cls._sessions or {})
            v2_temps = dict(cls._v2_temps or DEFAULT_V2_TEMPERATURES)

            if not lite and (
                "v2_effv2s_lee" not in sessions or "v2_small_cnn_lee" not in sessions
            ):
                # Reuse v2 sessions when serving from the shared backend/models directory to avoid
                # duplicating ~83 MB of v2 ONNX weights in memory.
                shared_models_dir = (
                    MODELS_DIR.resolve() == inference_v2.MODELS_DIR.resolve()
                    and inference_v2.CONFIG_PATH.parent.resolve() == MODELS_DIR.resolve()
                )
                loaded_v2_from_shared = False
                if shared_models_dir and (MODELS_DIR / "v2_config.json").exists():
                    SARClassifierV2.load()
                    v2_cfg_models = SARClassifierV2._config.get("models", {})
                    if (
                        artifacts["v2_effv2s_lee"] == [v2_cfg_models.get("effv2s")]
                        and artifacts["v2_small_cnn_lee"] == [v2_cfg_models.get("small_cnn")]
                    ):
                        v2_temps.update(SARClassifierV2._config.get("temperatures", {}))
                        sessions["v2_effv2s_lee"] = [SARClassifierV2._sessions["effv2s"]]
                        sessions["v2_small_cnn_lee"] = [SARClassifierV2._sessions["small_cnn"]]
                        loaded_v2_from_shared = True
                if not loaded_v2_from_shared:
                    v2_cfg_path = MODELS_DIR / "v2_config.json"
                    if v2_cfg_path.exists():
                        v2_temps.update(
                            json.loads(v2_cfg_path.read_text(encoding="utf-8")).get("temperatures", {})
                        )
                    for v2_key in V2_ARTIFACT_KEYS:
                        v2_files = artifacts[v2_key]
                        sessions[v2_key] = [
                            create_ort_session(MODELS_DIR / fn, session_factory=ort.InferenceSession)
                            for fn in (v2_files if isinstance(v2_files, list) else [v2_files])
                        ]

            for key in ("small_cnn_raw", "convnext_tiny", "densenet121_crop45"):
                if key not in sessions:
                    files = artifacts[key]
                    sessions[key] = [
                        create_ort_session(MODELS_DIR / fn, session_factory=ort.InferenceSession)
                        for fn in (files if isinstance(files, list) else [files])
                    ]

            xgb_file = artifacts["xgb_angle_free"]
            use_shared_xgb = (
                MODELS_DIR.resolve() == xgb_inference.MODEL_PATH.parent.resolve()
                and xgb_file == xgb_inference.MODEL_PATH.name
            )
            local_booster = cls._xgb_booster
            if cls._sessions is None:
                if use_shared_xgb:
                    XGBoostBaselineClassifier.get_booster()
                    local_booster = None
                else:
                    local_booster = xgb.Booster()
                    local_booster.load_model(str(MODELS_DIR / xgb_file))

            # Publish metadata/boosters before _sessions so lock-free fast-path readers see consistent state
            cls._config = config
            cls._v2_temps = v2_temps
            cls._use_shared_xgb_service = use_shared_xgb
            cls._xgb_booster = local_booster
            cls._sessions = sessions

    @classmethod
    def unload_sessions(cls) -> None:
        """Drop cached v3 ONNX Runtime sessions and trim freed C++/Python memory."""
        with cls._lock:
            if cls._sessions is not None:
                for sess_list in cls._sessions.values():
                    if isinstance(sess_list, list):
                        sess_list.clear()
                cls._sessions.clear()
                cls._sessions = None
            cls._v2_temps = None
            cls._config = None
            cls._xgb_booster = None
        release_memory()

    @classmethod
    def _run_logit_onnx_group(
        cls, sessions: List[ort.InferenceSession], views_nhwc: np.ndarray
    ) -> tuple[float, float]:
        """Run 8-view NHWC TTA through 1+ ONNX logit sessions in micro-batches; return (mean_logit, view_prob_std)."""
        batch_size = get_tta_batch_size()
        fold_logits = []
        all_view_probs = []
        for sess in sessions:
            input_name = sess.get_inputs()[0].name
            outputs_meta = sess.get_outputs() if hasattr(sess, "get_outputs") else None
            output_names = [outputs_meta[0].name] if outputs_meta else None
            view_logits = run_session_microbatched(
                sess,
                input_name,
                views_nhwc,
                output_names=output_names,
                batch_size=batch_size,
            )
            fold_logits.append(float(view_logits.mean()))
            all_view_probs.append(_sigmoid(view_logits))
        return float(np.mean(fold_logits)), float(np.concatenate(all_view_probs).std())

    @classmethod
    def _run_v2_prob_onnx(
        cls, session: ort.InferenceSession, lee7_views: np.ndarray, v2_temp: float
    ) -> tuple[float, float]:
        """Run 8-view Lee7 TTA through a v2 probability ONNX session in micro-batches; return (z_v2_cal, view_prob_std)."""
        input_name = session.get_inputs()[0].name
        probs = run_session_microbatched(
            session,
            input_name,
            lee7_views,
            output_names=None,
            batch_size=get_tta_batch_size(),
        )
        p_tta = float(np.clip(probs.mean(), CLIP, 1.0 - CLIP))
        z_cal = float(_logit(p_tta) / float(v2_temp))
        return z_cal, float(probs.std())

    @classmethod
    def _predict_xgb_margin(cls, band_1: List[float], band_2: List[float]) -> float:
        if cls._use_shared_xgb_service:
            return XGBoostBaselineClassifier.predict_margin(band_1, band_2)
        feats_dict = extract_features_dict(band_1, band_2)
        vec = np.array(list(feats_dict.values()), dtype=np.float32).reshape(1, -1)
        dmat = xgb.DMatrix(vec, feature_names=[f"f{i}" for i in range(len(feats_dict))])
        return float(cls._xgb_booster.predict(dmat, output_margin=True)[0])

    @classmethod
    def predict_lite(
        cls,
        band_1: List[float],
        band_2: List[float],
        inc_angle: Optional[float] = None,
    ) -> dict:
        """Classify a single chip with the 4-model native v3-lite stack (`inc_angle` is ignored)."""
        return cls.predict(band_1, band_2, inc_angle=inc_angle, variant="v3-lite")

    @classmethod
    def predict(
        cls,
        band_1: List[float],
        band_2: List[float],
        inc_angle: Optional[float] = None,
        variant: str = "v3",
    ) -> dict:
        """Classify a single chip with v3 (6-model) or v3-lite (4-model native); `inc_angle` is ignored."""
        _ = inc_angle
        is_lite = variant in ("v3-lite", "v3_lite", "lite")
        if is_lite and is_low_memory_mode():
            dropped_v2 = False
            with cls._lock:
                if cls._sessions is not None:
                    for v2_key in V2_ARTIFACT_KEYS:
                        if v2_key in cls._sessions:
                            cls._sessions.pop(v2_key, None)
                            dropped_v2 = True
            SARClassifierV2.unload_sessions()
            if dropped_v2:
                release_memory()
        cls.load(lite=is_lite)
        cfg = cls._config
        sessions = cls._sessions
        v2_temps = cls._v2_temps

        if is_lite:
            variant_cfg = cfg.get("v3_lite")
            if not isinstance(variant_cfg, dict):
                raise FileNotFoundError("v3_lite configuration block missing from v3_config.json.")
        else:
            variant_cfg = cfg

        parallel_enabled = os.getenv("V3_PARALLEL_EXEC", "1").strip().lower() not in (
            "0",
            "false",
            "no",
            "off",
        )
        tta_limit = get_v3_lite_tta_views() if is_lite else 8

        with _get_inference_semaphore():
            raw_views = None
            hybrid_views = None
            lee7_views = None
            try:
                if parallel_enabled:
                    raw_views = _slice_tta_views(build_raw_mean_composite(band_1, band_2), tta_limit)
                    hybrid_views = _slice_tta_views(build_hybrid_power_composite(band_1, band_2), tta_limit)
                    lee7_views = None if is_lite else process_chip_v2(band_1, band_2)

                    executor = _get_parallel_executor()
                    futures = {
                        "small_cnn_raw": executor.submit(
                            cls._run_logit_onnx_group, sessions["small_cnn_raw"], raw_views
                        ),
                        "convnext_tiny": executor.submit(
                            cls._run_logit_onnx_group, sessions["convnext_tiny"], raw_views
                        ),
                        "densenet121_crop45": executor.submit(
                            cls._run_logit_onnx_group, sessions["densenet121_crop45"], hybrid_views
                        ),
                        "xgb_angle_free": executor.submit(
                            lambda: (cls._predict_xgb_margin(band_1, band_2), 0.0)
                        ),
                    }
                    if not is_lite:
                        futures["v2_effv2s_lee"] = executor.submit(
                            cls._run_v2_prob_onnx,
                            sessions["v2_effv2s_lee"][0],
                            lee7_views,
                            v2_temps.get("effv2s", 0.8143),
                        )
                        futures["v2_small_cnn_lee"] = executor.submit(
                            cls._run_v2_prob_onnx,
                            sessions["v2_small_cnn_lee"][0],
                            lee7_views,
                            v2_temps.get("small_cnn", 0.8317),
                        )
                    level1_raw: Dict[str, tuple[float, float]] = {
                        name: fut.result() for name, fut in futures.items()
                    }
                else:
                    raw_views = _slice_tta_views(build_raw_mean_composite(band_1, band_2), tta_limit)
                    level1_raw = {
                        "small_cnn_raw": cls._run_logit_onnx_group(sessions["small_cnn_raw"], raw_views),
                        "convnext_tiny": cls._run_logit_onnx_group(sessions["convnext_tiny"], raw_views),
                    }
                    del raw_views
                    raw_views = None

                    hybrid_views = _slice_tta_views(build_hybrid_power_composite(band_1, band_2), tta_limit)
                    level1_raw["densenet121_crop45"] = cls._run_logit_onnx_group(
                        sessions["densenet121_crop45"], hybrid_views
                    )
                    del hybrid_views
                    hybrid_views = None

                    level1_raw["xgb_angle_free"] = (cls._predict_xgb_margin(band_1, band_2), 0.0)
                    if not is_lite:
                        lee7_views = process_chip_v2(band_1, band_2)
                        level1_raw["v2_effv2s_lee"] = cls._run_v2_prob_onnx(
                            sessions["v2_effv2s_lee"][0], lee7_views, v2_temps.get("effv2s", 0.8143)
                        )
                        level1_raw["v2_small_cnn_lee"] = cls._run_v2_prob_onnx(
                            sessions["v2_small_cnn_lee"][0], lee7_views, v2_temps.get("small_cnn", 0.8317)
                        )
                        del lee7_views
                        lee7_views = None
            finally:
                raw_views = None
                hybrid_views = None
                lee7_views = None
                release_memory()

        meta = variant_cfg["meta_learner"]
        temperatures = variant_cfg["temperatures"]
        feature_order = meta["feature_order"]
        weights = meta["weights"]

        per_model = {}
        z_stack = float(meta["intercept"])
        for name, weight in zip(feature_order, weights):
            raw_logit, spread = level1_raw[name]
            cal_logit = raw_logit / float(temperatures[name])
            p_raw = float(np.clip(_sigmoid(raw_logit), CLIP, 1.0 - CLIP))
            p_cal = float(np.clip(_sigmoid(cal_logit), CLIP, 1.0 - CLIP))
            per_model[name] = {
                "probability_iceberg": p_cal,
                "raw_tta_probability": p_raw,
                "orientation_spread": spread,
            }
            z_stack += float(weight) * cal_logit

        prob = float(np.clip(_sigmoid(z_stack), CLIP, 1.0 - CLIP))
        predicted_class = "iceberg" if prob >= 0.5 else "ship"
        confidence = max(prob, 1.0 - prob)
        review_threshold = float(variant_cfg["review_threshold"])

        result: dict = {
            "probability_iceberg": prob,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "needs_review": bool(confidence < review_threshold),
            "review_threshold": review_threshold,
            "models": per_model,
        }
        conformal_cfg = variant_cfg.get("conformal")
        if (
            isinstance(conformal_cfg, dict)
            and "q_iceberg" in conformal_cfg
            and "q_ship" in conformal_cfg
        ):
            result["conformal"] = compute_conformal_prediction_set(
                prob_iceberg=prob,
                q_iceberg=float(conformal_cfg["q_iceberg"]),
                q_ship=float(conformal_cfg["q_ship"]),
                alpha_iceberg=float(conformal_cfg.get("alpha_iceberg", 0.02)),
                alpha_ship=float(conformal_cfg.get("alpha_ship", 0.05)),
            )
        return result
