"""
Native TensorFlow-free explainability for v3 and v3-lite SAR classifications.

Combines two fast, angle-free explainability methods with zero TensorFlow/Matplotlib overhead:
  1. TreeSHAP (`xgb_angle_free`): Exact per-feature Shapley contributions via XGBoost
     `pred_contribs=True` on the 58 physical GLCM/clutter/radiometry/morphology features (<5 ms).
  2. ONNX Eigen-CAM (`convnext_tiny`): Rank-1 SVD of the pre-GAP (768, 4, 4) spatial feature map
     bilinearly upsampled to 75x75 + pure-Python RGBA PNG overlay.
"""

import base64
import struct
import time
from typing import Any, Dict, List
import zlib

import numpy as np
from scipy.ndimage import zoom
import xgboost as xgb

import inference as inference_v1
from inference_v2 import _sigmoid
import inference_v3
from inference_v3 import SARClassifierV3, build_raw_mean_composite
from ort_utils import get_model_swap_lock, is_low_memory_mode, release_memory
from preprocessing.feature_extraction import extract_features_dict
from preprocessing.preprocessing_v2 import CHIP_SIZE
from xgb_inference import XGBoostBaselineClassifier

EIGENCAM_DEFAULT_LAYER = "/core/backbone/stages/stages.3/blocks/blocks.2/Add_output_0"
_PNG_SIG = b"\x89PNG\r\n\x1a\n"

# Piecewise-linear warm thermal RGBA LUT anchors: (stop, R, G, B, A)
_HEATMAP_STOPS = np.array(
    [
        [0.00, 12, 24, 68, 0],
        [0.20, 22, 86, 168, 70],
        [0.45, 220, 95, 32, 135],
        [0.72, 248, 178, 28, 185],
        [1.00, 255, 246, 176, 220],
    ],
    dtype=np.float64,
)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack("!I", len(data)) + chunk_type + data + struct.pack("!I", crc)


def encode_heatmap_overlay_png(heatmap_75: np.ndarray) -> str:
    """Encode a [0, 1] (75, 75) heatmap into a transparent-background base64 RGBA PNG data URI."""
    norm = np.clip(np.asarray(heatmap_75, dtype=np.float64), 0.0, 1.0)
    flat = norm.ravel()
    stops = _HEATMAP_STOPS[:, 0]
    rgba = np.empty((flat.size, 4), dtype=np.uint8)
    for ch in range(4):
        rgba[:, ch] = np.clip(
            np.rint(np.interp(flat, stops, _HEATMAP_STOPS[:, ch + 1])), 0, 255
        ).astype(np.uint8)

    h, w = norm.shape
    rgba_img = rgba.reshape(h, w, 4)
    scanlines = b"".join(b"\x00" + rgba_img[row].tobytes() for row in range(h))

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 6, 0, 0, 0)
    idat = zlib.compress(scanlines, level=6)
    png_bytes = (
        _PNG_SIG
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def _get_xgb_booster() -> xgb.Booster:
    """Return loaded v3 XGBoost booster, preferring any test/custom booster attached to SARClassifierV3."""
    if SARClassifierV3._xgb_booster is not None:
        return SARClassifierV3._xgb_booster
    return XGBoostBaselineClassifier.get_booster()


def compute_eigencam_from_spatial(spatial_chw: np.ndarray, target_size: int = CHIP_SIZE) -> np.ndarray:
    """Compute sign-aligned centered rank-1 SVD Eigen-CAM from a (C, H, W) tensor and upsample to target_size."""
    acts = np.asarray(spatial_chw, dtype=np.float64)
    if acts.ndim != 3:
        raise ValueError(f"Expected 3D spatial activation (C, H, W), got shape {acts.shape}")
    channels, h, w = acts.shape
    mat = acts.reshape(channels, h * w)

    if not np.any(mat):
        return np.zeros((target_size, target_size), dtype=np.float32)

    # Center per-channel spatial mean (standard Eigen-CAM PCA) so DC offsets don't saturate background cells.
    # For signed residual backbones like ConvNeXt, align eigenvector sign using L2 activation energy rather than signed mean.
    l2_energy = (mat ** 2).mean(axis=0)
    centered = mat - mat.mean(axis=1, keepdims=True)
    if np.any(centered):
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        proj = s[0] * vt[0, :]
        energy_ref = l2_energy - l2_energy.mean()
    else:
        u, s, vt = np.linalg.svd(mat, full_matrices=False)
        proj = s[0] * vt[0, :]
        energy_ref = l2_energy

    score = float(np.dot(proj, energy_ref))
    if abs(score) <= 1e-12:
        score = float(np.dot(proj, mat.mean(axis=0)))
    if score < 0.0 or (abs(score) <= 1e-12 and float(u[:, 0].sum()) < 0.0):
        proj = -proj

    cam_hw = np.maximum(proj.reshape(h, w), 0.0)
    peak = float(cam_hw.max())
    if peak > 1e-12:
        cam_hw = cam_hw / peak
    else:
        cam_hw = np.zeros((h, w), dtype=np.float64)

    if (h, w) != (target_size, target_size):
        upsampled = zoom(cam_hw, (target_size / h, target_size / w), order=1, mode="nearest")
    else:
        upsampled = cam_hw

    return np.clip(upsampled, 0.0, 1.0).astype(np.float32)


class ExplainV3Service:
    """Stateless orchestrator for TF-free v3 explainability (TreeSHAP + ConvNeXt Eigen-CAM)."""

    @classmethod
    def unload_sessions(cls) -> None:
        """Release cached ONNX sessions used by v3 explainability and trim freed heap memory."""
        SARClassifierV3.unload_sessions()
        release_memory()

    @classmethod
    def compute_shap_xgb(cls, band_1: List[float], band_2: List[float], top_k: int = 8) -> Dict[str, Any]:
        """Compute exact TreeSHAP feature contributions for the angle-free XGBoost branch."""
        t0 = time.perf_counter()
        booster = _get_xgb_booster()
        feats_dict = extract_features_dict(band_1, band_2)
        feat_names = list(feats_dict.keys())
        feat_vals = np.array([feats_dict[name] for name in feat_names], dtype=np.float32)
        dmatrix = xgb.DMatrix(
            feat_vals.reshape(1, -1),
            feature_names=[f"f{i}" for i in range(len(feat_names))],
        )

        contribs = np.asarray(booster.predict(dmatrix, pred_contribs=True), dtype=np.float64).reshape(-1)
        n_feats = len(feat_names)
        if contribs.size != n_feats + 1:
            raise ValueError(f"Expected {n_feats + 1} pred_contribs values, got {contribs.size}")

        shap_vals = contribs[:n_feats]
        base_bias = float(contribs[n_feats])
        raw_margin = float(base_bias + float(np.sum(shap_vals)))
        shap_prob = float(_sigmoid(raw_margin))

        records = [
            {
                "feature": name,
                "value": float(feat_vals[idx]),
                "shap_value": float(shap_vals[idx]),
            }
            for idx, name in enumerate(feat_names)
        ]

        top_positive = sorted(
            (r for r in records if r["shap_value"] > 0.0),
            key=lambda r: r["shap_value"],
            reverse=True,
        )[:top_k]
        top_negative = sorted(
            (r for r in records if r["shap_value"] < 0.0),
            key=lambda r: r["shap_value"],
        )[:top_k]
        top_features = sorted(records, key=lambda r: abs(r["shap_value"]), reverse=True)[:top_k]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "base_bias": base_bias,
            "raw_margin": raw_margin,
            "shap_probability": shap_prob,
            "top_positive": top_positive,
            "top_negative": top_negative,
            "top_features": top_features,
            "latency_ms": latency_ms,
        }

    @classmethod
    def compute_eigencam_convnext(cls, band_1: List[float], band_2: List[float]) -> Dict[str, Any]:
        """Extract ConvNeXt pre-GAP spatial activations via ONNX and return 75x75 Eigen-CAM + PNG overlay."""
        t0 = time.perf_counter()
        with get_model_swap_lock():
            if is_low_memory_mode():
                inference_v1.SARClassifier.unload_sessions()
            if SARClassifierV3._sessions is None:
                SARClassifierV3.load(lite=True)

            convnext_sessions = (SARClassifierV3._sessions or {}).get("convnext_tiny") or []
            if not convnext_sessions:
                raise FileNotFoundError("ConvNeXt v3 session is not loaded")
            sess = convnext_sessions[0]

            input_name = sess.get_inputs()[0].name
            outputs_meta = sess.get_outputs() if hasattr(sess, "get_outputs") else []
            if len(outputs_meta) < 2:
                raise RuntimeError(
                    "ConvNeXt ONNX model does not expose a spatial CAM output node; "
                    "run backend/scripts/add_convnext_cam_output.py."
                )

            output_names = [outputs_meta[0].name, outputs_meta[1].name]
            layer_used = outputs_meta[1].name
            single_view_nhwc = np.expand_dims(build_raw_mean_composite(band_1, band_2), axis=0)

            with inference_v3._get_inference_semaphore():
                raw_logit, spatial_tensor = sess.run(output_names, {input_name: single_view_nhwc})

        spatial_arr = np.asarray(spatial_tensor, dtype=np.float64)
        if is_low_memory_mode():
            release_memory()
        if spatial_arr.ndim != 4:
            raise ValueError(f"Expected 4D spatial tensor (1, C, H, W), got shape {spatial_arr.shape}")

        heatmap_75 = compute_eigencam_from_spatial(spatial_arr[0], target_size=CHIP_SIZE)
        overlay_png_base64 = encode_heatmap_overlay_png(heatmap_75)
        active_focus_pct = round(float(np.mean(heatmap_75 >= 0.5) * 100.0), 2)
        mean_activation_pct = round(float(np.mean(heatmap_75) * 100.0), 2)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "heatmap": heatmap_75.tolist(),
            "overlay_png_base64": overlay_png_base64,
            "layer_used": layer_used,
            "convnext_raw_logit": float(np.asarray(raw_logit, dtype=np.float64).reshape(-1)[0]),
            "spatial_shape": [int(d) for d in spatial_arr.shape],
            "active_focus_pct": active_focus_pct,
            "mean_activation_pct": mean_activation_pct,
            "latency_ms": latency_ms,
        }

    @classmethod
    def explain(cls, band_1: List[float], band_2: List[float]) -> Dict[str, Any]:
        """Compute joint TreeSHAP (XGBoost) + Eigen-CAM (ConvNeXt) explainability payload."""
        t0 = time.perf_counter()
        tree_shap = cls.compute_shap_xgb(band_1, band_2)
        eigencam = cls.compute_eigencam_convnext(band_1, band_2)
        total_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "tree_shap": tree_shap,
            "eigencam": eigencam,
            "latency_ms": total_latency_ms,
        }
