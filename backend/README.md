# SAR Vessel/Iceberg Classifier — Backend

FastAPI backend serving Sentinel-1 SAR ship vs. iceberg classification across three selectable pipelines via ONNX Runtime and XGBoost:
- **v3 (Default when artifacts present)**: Angle-free 6-model hybrid ensemble (`small_cnn_raw` 5-fold bag, `convnext_tiny`, `densenet121_crop45`, 58-feature angle-free `xgb_angle_free`, and `v2` `effv2s` / `small_cnn`) combined with L2 logistic stacking and `0.84` selective review gating.
- **v2**: Image-only `EfficientNetV2-S` + `Small CNN` with `7x7` Lee filtering, 8-view D4 TTA, and `0.825` selective review gating.
- **v1**: Legacy dual-branch `ResNet50` fusion model (image + incidence angle) powering Grad-CAM and angle-sweep diagnostics.

## Setup

```bash
cd backend
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Before running: place your artifacts

- `models/v3_config.json`, `models/xgb_baseline_v3.json`, `models/sar_densenet121_crop45_v3.onnx`, `models/sar_small_cnn_raw_v3_fold0..4.onnx` — v3 artifacts (plus `models/sar_convnext_tiny_v3.onnx`, 106 MB, kept local-only in `.gitignore`; when absent, `resolve_default_model()` falls back to `v2`)
- `models/v2_config.json`, `models/sar_effv2s_v2.onnx`, `models/sar_small_cnn_v2.onnx` — v2 ensemble artifacts
- `models/sar_classifier.onnx` — exported ResNet50 v1 ONNX model
- `local_data/sample_chips/*.npz` (optional) — your local sample chips for validation (kept outside git)

In compliance with Kaggle competition rules, competition data chips are not redistributed with this repository. You can generate custom chips from your local dataset using `tools/make_chip.py`.

## Run the API

```bash
uvicorn main:app --reload --port 8000
```

Visit `http://localhost:8000/docs` for interactive Swagger docs, where you can
test `/api/predict` directly in the browser before wiring up the frontend.

## Run tests

```bash
pytest tests -v
```

Tests will `skip` (not fail) if optional local-only artifacts (`best_resnet_fusion.keras`, `sar_convnext_tiny_v3.onnx`, or `local_data/sample_chips/`) aren't in place.

## API Endpoints

### `POST /api/predict?model=v1|v2|v3`
Classify a single chip (defaults to `v3` when v3 artifacts are present, else `v2`).

Request body:
```json
{
  "band_1": [/* 5625 floats, raw HH band */],
  "band_2": [/* 5625 floats, raw HV band */],
  "inc_angle": 40.2
}
```

Response (`v3`):
```json
{
  "probability_iceberg": 0.0082,
  "predicted_class": "ship",
  "confidence": 0.9918,
  "model_version": "v3",
  "needs_review": false,
  "review_threshold": 0.84,
  "models": {
    "small_cnn_raw": { "probability_iceberg": 0.02, "raw_tta_probability": 0.01, "orientation_spread": 0.01 },
    "convnext_tiny": { "probability_iceberg": 0.01, "raw_tta_probability": 0.01, "orientation_spread": 0.01 }
  }
}
```

### `POST /api/predict/angle-sweep`
Re-run inference across a range of incidence angles on the same chip (image
content fixed), powering the angle-sensitivity chart. `angles` is optional
and defaults to 30-46 degrees in steps of 2.

Request body:
```json
{
  "band_1": [/* 5625 floats */],
  "band_2": [/* 5625 floats */],
  "angles": [30, 34, 38, 42, 46]
}
```

### `POST /api/predict/gradcam`
Explainability heatmap showing which spatial regions most influenced the prediction. Class-aware gradient backpropagation targets the `conv3_block4_3_conv` layer ($10\times10$ spatial grid), producing vibrant heatmaps for both ships and icebergs.

Background pre-warming runs asynchronously during server startup (`main.py` lifespan via `loop.run_in_executor()`), eliminating first-call latency penalties while keeping server startup fast and non-blocking. Rate-limited to 10 requests/minute per client IP.

Request body: same shape as `/api/predict`.

Response:
```json
{
  "heatmap": [[0.02, 0.05, ...], ...],  // 75x75 grid, values in [0, 1]
  "layer_used": "conv3_block4_3_conv"
}
```

### `POST /api/predict/compare`
Multi-model evaluation benchmarking ResNet50 (v1) against the angle-free classical ML baseline (58 Haralick GLCM textures, clutter moments, and raw-dB morphology features + XGBoost classifier `xgb_baseline_v3.json`). Rate-limited to 10 requests/minute.

Response:
```json
{
  "resnet": { "probability_iceberg": 0.012, "predicted_class": "ship", "confidence": 0.988, "latency_ms": 38.2 },
  "xgboost": { "probability_iceberg": 0.045, "predicted_class": "ship", "confidence": 0.955, "latency_ms": 14.1 },
  "consensus": { "agreement": true, "lead_model": "resnet50", "confidence_delta": 0.033, "status_text": "High Confidence Agreement" },
  "radar_telemetry": { "target_to_clutter_ratio_db": 12.4, "enl_filtered": 8.7, "speckle_reduction_pct": 36.2 },
  "texture_highlights": { "glcm_contrast": 0.42, "glcm_homogeneity": 0.88, "skewness": 2.1, "kurtosis": 7.4 }
}
```

### `POST /api/predict/upload?model=v1|v2|v3`
Direct binary `.npz` or JSON chip file ingestion (enforces a strict 2MB ceiling, returns HTTP 413 on oversized payloads, and rejects object deserialization to eliminate RCE risks).

### `POST /api/predict/batch?model=v1|v2|v3`
Batch inference processing up to 50 chips per call with atomic index-level error reporting. Rate-limited to 5 requests/minute.

### `GET /api/history`
Retrieves recent prediction audit records persisted in SQLite (`predictions.db`), ordered newest-first and capped at 200 records.

## Architecture Notes

- `preprocessing/sar_preprocessing.py` is the **single source of truth** for `5x5` Lee filtering (`v1` & XGBoost GLCM channels), and `preprocessing/preprocessing_v2.py` owns `7x7` Lee filtering & 8-view D4 TTA (`v2` & `v3`). Do not duplicate preprocessing logic elsewhere.
- `inference.py`, `inference_v2.py`, and `inference_v3.py` provide thread-safe ONNX singleton inference across `v1`, `v2`, and `v3`.
- `xgb_inference.py` provides singleton inference (and `predict_margin()` logits for `v3` stacking) using the 58-feature classical baseline (`backend/models/xgb_baseline_v3.json`).
- `gradcam.py` loads TensorFlow & `best_resnet_fusion.keras` in background (`compile=False`) on startup for `v1` class-aware attention maps.
- `preprocessing/radar_telemetry.py` calculates Target-to-Clutter Ratio (TCR in dB) and clutter-annulus Equivalent Number of Looks (ENL) to quantify physical radar quality.
- Rate limiting via `slowapi` protects gradient and feature extraction endpoints against denial-of-service.
