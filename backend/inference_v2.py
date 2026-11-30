"""
ONNX inference for the v2 ensemble (EfficientNetV2-S + small CNN, image-only).

Mirrors the cross-validated procedure exactly, in this order:
  1. 8 orientation views per chip (test-time augmentation), one batched ONNX call per model;
  2. average the 8 probabilities per model;
  3. apply that model's temperature:  p_cal = sigmoid(logit(p) / T);
  4. average the models on the LOGIT scale and convert back to a probability;
  5. confidence = max(p, 1 - p); the chip is flagged for human review when confidence < threshold.

Files expected in backend/models/ (written by train_final.py):
  sar_effv2s_v2.onnx, sar_small_cnn_v2.onnx, v2_config.json

What the numbers mean: the review threshold in v2_config.json came from cross-validation on the
Statoil/C-CORE chips. It describes accuracy on the chips this system accepts, NOT overall accuracy.
The incidence angle is ignored by v2 (the models are image-only); the v1 angle sweep does not apply.
"""

import gc
import json
from pathlib import Path
import threading
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort

from ort_utils import create_ort_session, get_tta_batch_size, release_memory, run_session_microbatched
from preprocessing.preprocessing_v2 import process_chip_v2

MODELS_DIR = Path(__file__).parent / "models"
CONFIG_PATH = MODELS_DIR / "v2_config.json"
CLIP = 1e-6   # same clipping as the cross-validation analysis


def _logit(p):
    p = np.clip(p, CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


class SARClassifierV2:
    _sessions: Optional[Dict[str, ort.InferenceSession]] = None
    _config: Optional[dict] = None
    _lock = threading.Lock()

    @classmethod
    def is_available(cls) -> bool:
        """Return True only when v2_config.json and its ONNX model files exist."""
        if not CONFIG_PATH.exists():
            return False
        try:
            config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            return all((MODELS_DIR / filename).exists() for filename in config["models"].values())
        except Exception:
            return False

    @classmethod
    def load(cls) -> None:
        # 1. Fast path: return existing sessions without acquiring lock
        if cls._sessions is None:
            # 2. Acquire lock to prevent concurrent initialization races
            with cls._lock:
                # 3. Double-check inside lock
                if cls._sessions is None:
                    if not CONFIG_PATH.exists():
                        raise FileNotFoundError(
                            f"{CONFIG_PATH} not found. Run train_final.py and copy its outputs to backend/models/."
                        )
                    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                    sessions = {}
                    for name, filename in config["models"].items():
                        path = MODELS_DIR / filename
                        if not path.exists():
                            raise FileNotFoundError(f"ONNX model not found at {path}")
                        sessions[name] = create_ort_session(path, session_factory=ort.InferenceSession)
                    # Publish _config before _sessions so fast-path callers never read None _config
                    cls._config = config
                    cls._sessions = sessions

    @classmethod
    def unload_sessions(cls) -> None:
        """Drop cached v2 ONNX Runtime sessions and return freed memory to the OS."""
        with cls._lock:
            if cls._sessions is not None:
                cls._sessions.clear()
                cls._sessions = None
            cls._config = None
        release_memory()

    @classmethod
    def predict(cls, band_1: List[float], band_2: List[float], inc_angle: Optional[float] = None) -> dict:
        """inc_angle is accepted for API compatibility and ignored."""
        cls.load()
        views = process_chip_v2(band_1, band_2)                       # (8, 75, 75, 3)
        batch_size = get_tta_batch_size()
        per_model, logits = {}, []
        try:
            for name, session in cls._sessions.items():
                input_name = session.get_inputs()[0].name                   # robust to converter naming
                probs = run_session_microbatched(
                    session, input_name, views, output_names=None, batch_size=batch_size
                )                                                           # (8,)
                p_tta = float(np.clip(probs.mean(), CLIP, 1 - CLIP))
                p_cal = float(_sigmoid(_logit(p_tta) / cls._config["temperatures"][name]))
                per_model[name] = {
                    "probability_iceberg": p_cal,
                    "raw_tta_probability": p_tta,
                    "orientation_spread": float(probs.std()),         # experimental, not validated as an uncertainty signal
                }
                logits.append(float(_logit(p_cal)))
        finally:
            views = None
            gc.collect()
        prob = float(np.clip(_sigmoid(np.mean(logits)), CLIP, 1 - CLIP))
        predicted_class = "iceberg" if prob >= 0.5 else "ship"
        confidence = max(prob, 1.0 - prob)
        return {
            "probability_iceberg": prob,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "needs_review": bool(confidence < cls._config["review_threshold"]),
            "review_threshold": cls._config["review_threshold"],
            "models": per_model,
        }
