# SAR-Vision: Sentinel-1 Automated Target Recognition

[![CI](https://github.com/milind2411/sar-classifier-app/actions/workflows/ci.yml/badge.svg)](https://github.com/milind2411/sar-classifier-app/actions/workflows/ci.yml)

Automated Target Recognition (ATR) system classifying Synthetic Aperture Radar (SAR) satellite imagery into vessel (ship) or iceberg contacts. Live CPU serving defaults to the angle-free **v3** 6-model hybrid ensemble (ConvNeXt-Tiny, DenseNet-121, 5-fold Small CNN Raw, 58-feature XGBoost, and v2 EfficientNetV2-S / Small CNN stacked with L2 logistic calibration and `0.84` selective review gating) alongside **v3-lite** (the faster 4-model native ONNX stack, `0.87` review gate), selectable **v2** (`0.825` review gate), and legacy **v1** ResNet50 + Grad-CAM diagnostics on Sentinel-1 C-band dual-polarization (HH/HV) imagery.

## System Components

- **Backend (`/backend`)**: FastAPI inference service with lightweight CPU ONNX Runtime (`v1`, `v2`, `v3-lite`, `v3`), 58-feature angle-free XGBoost (`xgb_baseline_v3.json`), Mondrian conformal prediction sets, TensorFlow-free `v3` ONNX Eigen-CAM + TreeSHAP explainability, CA-CFAR full-scene GeoTIFF prescreening, and optional TensorFlow/Keras Grad-CAM (`v1`). Production serving intentionally avoids PyTorch and foundation-model weights to keep Render deployment lean.
- **Frontend (`/frontend`)**: React SPA with model selector (`v3` / `v3-lite` / `v2` / `v1`), false-color radar composite visualization, per-model ensemble vote breakdown, Mondrian conformal triage & HITL review export, `v3` Eigen-CAM + TreeSHAP panel, interactive measurement ruler, split-curtain comparison, batch processing, wide-area full-scene ATR surveillance, and Analytics nested-CV benchmarks.
- **Training & Evaluation (`/scripts`)**: Reproducible PyTorch Colab pipelines (`scripts/train_v3_colab.py`, `scripts/train_v4_sar_fm_colab.py`) and v2 OOF error audit (`scripts/audit_v2_oof_errors.py`). (`sar_convnext_tiny_v3.onnx` uses FP16 weight storage at `53.2 MB` so the live `v3`/`v3-lite` ONNX tiers ship directly in git under GitHub's 100 MB limit; if omitted locally, `/api/predict` falls back to `v2`.)

## Verified Nested-CV & `v4` SAR Foundation Model Benchmarks

Evaluated via strictly angle-free 5-fold `fold_coarse` nested cross-validation on Statoil/C-CORE (`N = 1,604`), reproduced with `scripts/train_v4_sar_fm_colab.py --backbone croma`. Live Render serving keeps `v3` and `v3-lite` on ONNX Runtime; `v4 (CROMA)` is documented strictly as an offline GPU-tier research benchmark.

| Model / Configuration | Runtime Tier | Accuracy | LogLoss | ROC-AUC | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Hybrid 6-Model Stack (`v3`)** | Live ONNX (Default) | `91.58%` | `0.20245` | `0.97546` | 4 native models + 2 `v2` Lee CNNs; `0.84` review gate |
| **`v3-lite` Baseline (4 Native Models)** | Live ONNX | `91.83%` | `0.19976` | `0.97637` | 4 native models (skipping `v2` Lee); `0.87` review gate |
| **CROMA Stage A (Frozen Linear Probe)** | Offline GPU Benchmark | `85.16%` | `0.34854` | `0.93043` | Frozen Sentinel-1 SSL embeddings + L2 logistic probe |
| **CROMA Stage B (Rank-8 LoRA + 8-view D4 TTA)** | Offline GPU Benchmark | `89.59%` | `0.34209` | `0.96052` | Rank-8 LoRA adapters + partial last-block fine-tuning |
| **`v4` Stack (`v3-lite` + CROMA, GPU benchmark)** | Offline GPU Benchmark | **`92.14%`** | **`0.18899`** | **`0.97833`** | Mean CROMA meta-weight `0.3906`; **Delta LogLoss `-0.01077`** (clears `< 0.1998` target) |

**Key takeaway:** Sentinel-1 self-supervised pretraining (CROMA) adds orthogonal error diversity to the supervised `v3-lite` ensemble despite lower standalone accuracy (`89.59%` vs. `91.83%`), reducing nested-CV LogLoss by `-0.01077` (`0.19976` → `0.18899`) with per-fold temperature scaling correcting Fold-3 overconfidence before meta-stacking. Live Render inference keeps `v3` and `v3-lite` on CPU ONNX Runtime without PyTorch or CROMA weights.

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
