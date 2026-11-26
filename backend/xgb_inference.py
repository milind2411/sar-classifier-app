"""
XGBoost inference service for classical SAR classification (angle-free v3 GBDT).

Loads backend/models/xgb_baseline_v3.json once as a thread-safe singleton.
Extracts 58 strictly angle-free GLCM, clutter, radiometry, and morphology features
and supports both probability/class prediction (/api/predict/compare) and raw margin
logits (predict_margin for v3 Level-1 stacking).
"""

import json
from pathlib import Path
import threading
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import xgboost as xgb

from inference import classify
from logging_config import get_logger
from preprocessing.feature_extraction import extract_features_dict, get_feature_names

MODEL_PATH = Path(__file__).parent / "models" / "xgb_baseline_v3.json"
METADATA_PATH = Path(__file__).parent / "models" / "xgb_metadata_v3.json"
EPSILON = 1e-7

logger = get_logger("xgb_inference")


class XGBoostBaselineClassifier:
    _booster: Optional[xgb.Booster] = None
    _feature_names: Optional[List[str]] = None
    _top_features: Optional[List[str]] = None
    _lock = threading.Lock()

    @classmethod
    def get_booster(cls) -> xgb.Booster:
        # 1. Fast path: return existing booster without acquiring lock
        if cls._booster is None:
            # 2. Acquire lock to serialize initialization
            with cls._lock:
                # 3. Double-check inside lock
                if cls._booster is None:
                    if not MODEL_PATH.exists():
                        raise FileNotFoundError(
                            f"XGBoost v3 model not found at {MODEL_PATH}. "
                            "Make sure xgb_baseline_v3.json exists in backend/models/."
                        )
                    logger.info("Loading XGBoost baseline model from %s...", MODEL_PATH.name)
                    booster = xgb.Booster()
                    booster.load_model(str(MODEL_PATH))

                    feat_names = get_feature_names()
                    top_features = None
                    if METADATA_PATH.exists():
                        meta = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
                        meta_names = meta.get("feature_names")
                        if meta_names and list(meta_names) != feat_names:
                            raise ValueError(
                                f"XGBoost feature schema mismatch against {METADATA_PATH.name}"
                            )
                        top_imp = meta.get("top_15_feature_importances")
                        if isinstance(top_imp, dict):
                            top_features = list(top_imp.keys())

                    cls._feature_names = feat_names
                    cls._top_features = top_features
                    cls._booster = booster
                    logger.info(
                        "XGBoost baseline model loaded successfully with %d angle-free features.",
                        len(cls._feature_names),
                    )
        return cls._booster

    @classmethod
    def get_top_feature_names(cls, limit: int = 7) -> List[str]:
        """Return top-gain feature names from xgb_metadata_v3.json for comparison UI."""
        cls.get_booster()
        if cls._top_features:
            return cls._top_features[:limit]
        return (cls._feature_names or get_feature_names())[:limit]

    @classmethod
    def _build_dmatrix(cls, band_1: List[float], band_2: List[float]) -> Tuple[xgb.DMatrix, Dict[str, float]]:
        feats_dict = extract_features_dict(band_1, band_2)
        feat_vector = np.array(list(feats_dict.values()), dtype=np.float32).reshape(1, -1)
        dmatrix = xgb.DMatrix(feat_vector, feature_names=[f"f{i}" for i in range(len(feats_dict))])
        return dmatrix, feats_dict

    @classmethod
    def predict_margin(cls, band_1: List[float], band_2: List[float]) -> float:
        """Return raw unbounded XGBoost margin logit for Level-1 v3 ensemble stacking."""
        booster = cls.get_booster()
        dmatrix, _ = cls._build_dmatrix(band_1, band_2)
        return float(booster.predict(dmatrix, output_margin=True)[0])

    @classmethod
    def predict(
        cls,
        band_1: List[float],
        band_2: List[float],
        inc_angle: Optional[float] = None,
    ) -> Tuple[float, str, float, float, Dict[str, float]]:
        """
        Classify a SAR chip with the angle-free 58-feature XGBoost model.
        `inc_angle` is ignored for zero-leakage invariance.
        """
        _ = inc_angle
        booster = cls.get_booster()
        t0 = time.perf_counter()

        dmatrix, feats_dict = cls._build_dmatrix(band_1, band_2)
        raw_prob = float(booster.predict(dmatrix)[0])
        prob = float(np.clip(raw_prob, EPSILON, 1.0 - EPSILON))
        latency_ms = (time.perf_counter() - t0) * 1000.0

        predicted_class, confidence = classify(prob)
        return prob, predicted_class, confidence, latency_ms, feats_dict


# Alias for consistent architectural naming
XGBoostService = XGBoostBaselineClassifier
