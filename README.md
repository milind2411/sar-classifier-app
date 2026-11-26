# SAR-Vision: Sentinel-1 Automated Target Recognition

[![CI](https://github.com/milind2411/sar-classifier-app/actions/workflows/ci.yml/badge.svg)](https://github.com/milind2411/sar-classifier-app/actions/workflows/ci.yml)

Automated Target Recognition (ATR) system classifying Synthetic Aperture Radar (SAR) satellite imagery into vessel (ship) or iceberg contacts. Defaulting to the angle-free **v3** 6-model hybrid ensemble (ConvNeXt-Tiny, DenseNet-121, 5-fold Small CNN Raw, 58-feature XGBoost, and v2 EfficientNetV2-S / Small CNN stacked with L2 logistic calibration and `0.84` selective review gating), alongside selectable **v2** (`0.825` review gate) and legacy **v1** ResNet50 + Grad-CAM diagnostics on Sentinel-1 C-band dual-polarization (HH/HV) imagery.

## System Components

- **Backend (`/backend`)**: FastAPI inference service with ONNX Runtime (`v1`, `v2`, `v3`), 58-feature angle-free XGBoost (`xgb_baseline_v3.json`), CA-CFAR full-scene prescreening engine, and optional TensorFlow/Keras Grad-CAM spatial explainability (`v1`).
- **Frontend (`/frontend`)**: React SPA with model selector (`v1` / `v2` / `v3`), false-color radar composite visualization, per-model ensemble vote breakdown, interactive target measurement ruler, split-curtain wipe comparison, batch processing, wide-area full-scene ATR surveillance, and telemetry audit analytics.
- **Training & Evaluation (`/scripts`)**: Reproducible PyTorch Colab pipeline (`scripts/train_v3_colab.py` / `.ipynb`) and v2 OOF error audit (`scripts/audit_v2_oof_errors.py`). Note: `backend/models/sar_convnext_tiny_v3.onnx` (`106 MB`) exceeds GitHub's 100 MB file limit and is excluded in `.gitignore` (kept local-only; when absent, `/api/predict` automatically falls back to `v2`).

## CI Workflow

Continuous Integration runs on every push and pull request via [`.github/workflows/ci.yml`](.github/workflows/ci.yml):
- **Backend Job**: Python 3.11 on `ubuntu-latest`, pinned dependencies from `backend/requirements.lock`, automated pytest suite with CI-safe model skip guards.
- **Frontend Job**: Node LTS on `ubuntu-latest`, `npm ci`, and clean production bundle validation (`npm run build`).

## Quickstart

### Option A: Docker Compose (Recommended Production Stack)
```bash
cp .env.example .env
docker compose up --build
```
Access the application at `http://localhost`.

### Option B: Local Development

#### Backend
```bash
cd backend
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.lock
uvicorn main:app --reload --port 8000
```

#### Frontend
```bash
cd frontend
npm install
npm run dev
```

## Data Notice & Non-Redistribution Policy

- **Non-Commercial Portfolio Use**: This project, its source code, and trained model weights are provided strictly for educational and portfolio demonstration purposes.
- **Kaggle Dataset**: Models were trained on the [Statoil/C-CORE Iceberg Classifier Challenge](https://www.kaggle.com/c/statoil-iceberg-classifier-challenge) benchmark dataset (European Space Agency Sentinel-1 dual-polarization C-band SAR).
- **No Redistribution**: In compliance with Kaggle competition rules prohibiting data redistribution to non-participants, **no competition imagery, chips, or derived visual extracts are stored, redistributed, or bundled** within this repository, Docker images, or live deployments. Users can process their own data by extracting chips using `tools/make_chip.py`.
- **License**: Any open-source license applying to this repository covers the original software code only and does not extend to the underlying competition data or satellite imagery products.
