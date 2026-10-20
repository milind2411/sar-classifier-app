---
title: SAR Vessel Iceberg Classifier Backend
emoji: 🛰️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Dual-branch SAR ATR classifier backend served via FastAPI & ONNX Runtime
---

# SAR Vessel/Iceberg Classifier API — Hugging Face Space

Production container deployment for the SAR Automated Target Recognition (ATR) backend.
Runs FastAPI with ONNX Runtime, XGBoost baseline, and Grad-CAM explainability.

- **Port**: 7860 (matches `app_port: 7860` in Space front matter)
- **Container User**: Non-root UID 1000 (`user`)
- **Model Checkpoints**: Tracked via Git LFS (`*.onnx`, `*.keras`)
- **Reverse Proxy**: Uvicorn configured with proxy headers for client rate limiting

For setup and deployment steps, see `DEPLOY.md`.
