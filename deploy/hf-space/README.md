---
title: SAR Vessel Iceberg Classifier Backend
emoji: 🛰️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Angle-free v3/v2 ensembles & ResNet50 SAR ATR backend via FastAPI and ONNX Runtime
---

# SAR Vessel/Iceberg Classifier API — Hugging Face Space

Production container deployment for the SAR Automated Target Recognition (ATR) backend.
Runs FastAPI with `v3` (6-model angle-free hybrid stack), `v2` (`EfficientNetV2-S` + `Small CNN`), `v1` ResNet50, 58-feature XGBoost baseline, CA-CFAR full-scene prescreening, and optional `v1` Grad-CAM explainability.

- **Port**: 7860 (matches `app_port: 7860` in Space front matter)
- **Container User**: Non-root UID 1000 (`user`)
- **Model Checkpoints**: Tracked via Git LFS (`*.onnx`, `*.keras`)
- **Reverse Proxy**: Uvicorn configured with proxy headers for client rate limiting

For setup and deployment steps, see `DEPLOY.md`.
