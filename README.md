<div align="center">

# SAR Vision

**Ship vs. iceberg classification for Sentinel-1 radar imagery, with calibrated uncertainty and built-in explainability.**

Angle-free ONNX ensemble · Mondrian conformal prediction sets · Eigen-CAM + TreeSHAP · batch screening

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://sar-classifier-app.vercel.app)
[![API Health](https://img.shields.io/badge/API_Health-Render-46E3B7?style=for-the-badge&logo=render&logoColor=000000)](https://sar-classifier-app.onrender.com/health)
[![CI](https://img.shields.io/github/actions/workflow/status/milind2411/sar-classifier-app/ci.yml?branch=master&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/milind2411/sar-classifier-app/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Tests-154_passed-22C55E?style=for-the-badge&logo=pytest&logoColor=white)](backend/tests)

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](backend/requirements.lock)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](backend/main.py)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?style=flat-square&logo=onnx&logoColor=white)](backend/ort_utils.py)
[![XGBoost](https://img.shields.io/badge/XGBoost-58_features-EC4899?style=flat-square)](backend/xgb_inference.py)
[![React 18](https://img.shields.io/badge/React_18-20232A?style=flat-square&logo=react&logoColor=61DAFB)](frontend/src/App.jsx)
[![Vite](https://img.shields.io/badge/Vite-646CFF?style=flat-square&logo=vite&logoColor=white)](frontend/vite.config.js)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-0F172A?style=flat-square&logo=tailwindcss&logoColor=38BDF8)](frontend/tailwind.config.js)

[**Live demo**](https://sar-classifier-app.vercel.app) ·
[Results](#results) ·
[Architecture](#architecture) ·
[Explainability](#explainability-and-uncertainty) ·
[Getting started](#getting-started) ·
[Reproduce the evaluation](#reproducing-the-evaluation) ·
[Limitations](#limitations)

<!-- Add a screenshot of the workspace here, saved as docs/screenshots/workstation.png:
<img src="docs/screenshots/workstation.png" alt="SAR Vision workspace" width="85%" />
-->

</div>

---

## Overview

SAR Vision is a full-stack machine learning application that classifies dual-polarization (HH/HV) Sentinel-1 radar chips as **ship** or **iceberg**. It is built around three ideas:

- **No shortcut features.** Production models never see the incidence angle, because on this dataset the angle correlates with the label for reasons unrelated to the target.
- **Uncertainty is a first-class output.** Every prediction comes with a conformal prediction set, and ambiguous contacts are flagged for human review instead of being silently accepted.
- **Every prediction is explainable.** Spatial attribution (Eigen-CAM) and feature attribution (TreeSHAP) are served from the same API, with no TensorFlow in production.

The whole stack runs on free tiers (Vercel + Render, 512 MB RAM, no GPU).

| | |
| :--- | :--- |
| **Best live model** | `v3-lite`: **91.83%** accuracy, **0.976** ROC-AUC, 0.200 log loss (angle-grouped 5-fold nested CV) |
| **Uncertainty** | Class-conditional conformal sets, **96.57%** empirical coverage, 86.47% singleton rate |
| **Serving** | ONNX Runtime on CPU, 6-model ensemble inside a 512 MB container |
| **Dataset** | Statoil/C-CORE Iceberg Classifier Challenge, N = 1,604 labelled chips |

---

## Why this project

- **Incidence-angle leakage.** On Statoil/C-CORE, acquisition geometry correlates with the target class across satellite passes. The legacy `v1` ResNet50 model, which uses the angle, can flip its prediction when `inc_angle` changes from 30° to 46° on identical pixels. The `v2`, `v3-lite` and `v3` serving stacks drop the angle entirely and are evaluated with strictly angle-grouped cross-validation.
- **Backscatter ambiguity.** C-band SAR (5.405 GHz) sees through cloud and polar darkness, but glacial volume scattering can overlap with the corner-reflector return of a metal hull. Raw dB thresholds are not enough, so the models combine CNN features with radar texture and radiometry descriptors.
- **Asymmetric risk.** Missing an iceberg costs more than escalating a borderline ship. Class-conditional conformal prediction (`alpha_iceberg = 0.02`, `alpha_ship = 0.05`) and selective confidence gates (`0.87` for `v3-lite`, `0.84` for `v3`) send uncertain contacts to an analyst.

---

## Results

### Headline benchmarks

Angle-grouped 5-fold `fold_coarse` nested cross-validation on Statoil/C-CORE (N = 1,604). There is no independent external test set. Reproduce with [`scripts/train_v4_sar_fm_colab.py`](scripts/train_v4_sar_fm_colab.py) and [`backend/models/v3_config.json`](backend/models/v3_config.json).

| Model | Status | Accuracy | Log loss | ROC-AUC | Review gate |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`v3-lite`** (UI default) | Live, ONNX | **91.83%** | **0.19976** | **0.97637** | 0.87 (97.29% selective accuracy at 82.92% coverage) |
| **`v3`** (full 6-model hybrid) | Live, ONNX | 91.58% | 0.20245 | 0.97546 | 0.84 (96.81% at 83.92% coverage) |
| XGBoost baseline | Live | 88.16% | 0.28274 | 0.95098 | Used in `/compare` and TreeSHAP |
| `v4` (`v3-lite` + CROMA) | Offline GPU benchmark | 92.14% | 0.18899 | 0.97833 | Research only |

<details>
<summary><strong>Full model table (including legacy and research models)</strong></summary>

| Model / tier | Runtime | Accuracy | Log loss | ROC-AUC | Review gate | Angle-free | Conformal |
| :--- | :--- | :---: | :---: | :---: | :--- | :---: | :---: |
| `v3-lite` (4 native models) | Live ONNX | 91.83% | 0.19976 | 0.97637 | 0.87 | Yes | Yes (`q_ice=0.893`, `q_ship=0.725`) |
| `v3` (6-model hybrid) | Live ONNX | 91.58% | 0.20245 | 0.97546 | 0.84 | Yes | Yes (`q_ice=0.893`, `q_ship=0.717`) |
| `v2` (Lee ensemble: EffV2-S + small CNN) | Live ONNX | n/a | n/a | n/a | 0.825 (targets 97% accepted accuracy) | Yes | Gate only |
| XGBoost baseline (`xgb_baseline_v3`) | Live | 88.16% | 0.28274 | 0.95098 | L1 stack + TreeSHAP | Yes | No |
| `v1` (legacy ResNet50 + angle MLP) | Live, diagnostics only | n/a | n/a | n/a | 0.50 cutoff | **No** | No |
| CROMA Stage A (frozen linear probe) | Offline GPU | 85.16% | 0.34854 | 0.93043 | n/a | Yes | No |
| CROMA Stage B (rank-8 LoRA, 8x TTA) | Offline GPU | 89.59% | 0.34209 | 0.96052 | n/a | Yes | No |
| `v4` (`v3-lite` + CROMA) | Offline GPU | 92.14% | 0.18899 | 0.97833 | CROMA weight 0.3906 | Yes | No |

*Provenance note:* summary scalars for `v1` are not reported because the original fold evaluation logs were lost in a notebook reset. `v1` is kept for `/compare`, `/angle-sweep` and optional Grad-CAM diagnostics. `v2` records per-model temperatures (`0.8143` / `0.8317`) and a `0.825` review gate in [`v2_config.json`](backend/models/v2_config.json) without full out-of-fold scalars.

</details>

### Independent leakage-free check (tabular models)

As a separate sanity check, [`evaluate_cv.py`](evaluate_cv.py) re-trains the tabular models from scratch in every fold on the same 1,604 chips. All imputers, scalers, image statistics and augmentation are fit on the training split only. Early stopping, ensemble weights and the decision threshold use an inner validation split, and the outer test fold is touched once.

Mean ± standard deviation over 5 stratified folds:

| Model | Accuracy | ROC-AUC | Log loss |
| :--- | :---: | :---: | :---: |
| MLP, angle-free | 87.03% ± 2.51 | 0.9505 ± 0.0178 | 0.2923 ± 0.0552 |
| XGBoost, angle-free | 87.66% ± 2.27 | 0.9506 ± 0.0151 | 0.2833 ± 0.0425 |
| CatBoost, angle-free | 87.59% ± 2.50 | 0.9552 ± 0.0146 | 0.2723 ± 0.0413 |
| **Ensemble, angle-free** | **88.03% ± 2.28** | **0.9561 ± 0.0147** | **0.2698 ± 0.0422** |
| Ensemble, with `inc_angle` | 89.84% ± 2.51 | 0.9649 ± 0.0113 | 0.2394 ± 0.0424 |

Removing the incidence angle costs roughly 2 accuracy points, so the angle-free models are not relying mainly on that feature. The angle-free XGBoost result (87.7%) is consistent with the 88.2% reported for the served baseline above. Results are saved in `local_data/cv_eval_tabular_*_5fold.json` when you run the script yourself.

---

## Architecture

```mermaid
flowchart LR
    B["Browser SPA\nReact 18 + Vite · 89.3 kB entry\n48-entry LRU cache"] -->|Same-origin HTTPS| V["Vercel edge proxy\n/api/* and /health rewrites\nOWASP headers"]
    V -->|HTTPS rewrite| R["Render FastAPI container\nONNX Runtime + XGBoost\n512 MB RAM · LOW_MEMORY_MODE=1"]
    R <-->|32-entry SHA-256 LRU| C["Inference cache\n(disabled when TESTING=1)"]
    R -->|Audit log + HITL| D[("SQLite predictions.db\nsanitized CSV export")]
    U["UptimeRobot\n5-min GET /health"] -->|Keyword monitor| R
```

- **Deployment.** The React frontend is served from [`sar-classifier-app.vercel.app`](https://sar-classifier-app.vercel.app) and proxies `/api/*` and `/health` through Vercel's edge ([`frontend/vercel.json`](frontend/vercel.json)) to a slim FastAPI container on Render ([`backend/Dockerfile`](backend/Dockerfile)).
- **Same-origin by design.** Proxying through Vercel avoids CORS preflights and keeps privacy shields (for example Brave Shields) from blocking cross-site API calls.
- **No competition data in the repo.** When no local chips are available, the frontend falls back to deterministic synthetic radar chips ([`syntheticChips.js`](frontend/src/data/syntheticChips.js)), clearly badged `Simulated demo`.

> **Note on cold starts:** the Render free tier spins down after inactivity. The first request after idle time can take about 50 seconds while the container wakes. If the demo hangs, open the [health endpoint](https://sar-classifier-app.onrender.com/health) first and retry.

---

## Explainability and uncertainty

- **Spatial attribution (Eigen-CAM).** `POST /api/predict/explain-v3` extracts a rank-1 SVD Eigen-CAM directly from ConvNeXt-Tiny's pre-pooling `(768, 4, 4)` ONNX activation map and upsamples it to 75×75 as a transparent RGBA overlay.
- **Feature attribution (TreeSHAP).** Exact log-odds contributions (`pred_contribs=True`) over 58 physical descriptors: 24 Lee-filtered GLCM Haralick features, 24 clutter moments and 10 raw-dB morphology/radiometry features.
- **No TensorFlow in production.** Both methods run on ONNX Runtime and XGBoost only ([`backend/explain_v3.py`](backend/explain_v3.py)). Legacy Grad-CAM for `v1` is available in full local installs and returns a structured HTTP `503` on slim deployments.
- **Mondrian conformal prediction.** Quantiles are calibrated separately per class in [`backend/conformal.py`](backend/conformal.py) and produce prediction sets of `{Ship}`, `{Iceberg}`, `{Ship, Iceberg}` or `{}`. On nested CV, `v3-lite` reaches 98.14% iceberg and 95.18% ship coverage (96.57% overall) with an average set size of 1.135.

<table>
  <tr>
    <th width="50%">Surface vessel preset (simulated)</th>
    <th width="50%">Glacial iceberg preset (simulated)</th>
  </tr>
  <tr>
    <td>
      <img src="docs/screenshots/explain-v3-ship.png" alt="Eigen-CAM and TreeSHAP explanation for a simulated vessel chip" width="100%" />
    </td>
    <td>
      <img src="docs/screenshots/explain-v3-iceberg.png" alt="Eigen-CAM and TreeSHAP explanation for a simulated iceberg chip" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center"><sub>ConvNeXt logit <code>-3.258</code> · TreeSHAP margin <code>-4.348</code></sub></td>
    <td align="center"><sub>ConvNeXt logit <code>+1.826</code> · TreeSHAP margin <code>+2.703</code></sub></td>
  </tr>
</table>

---

## Features

| Area | What it does |
| :--- | :--- |
| **Angle-free model stack** | ConvNeXt-Tiny (FP16-stored, 53.2 MB), DenseNet-121 on a 45×45 crop, a 5-fold small-CNN bag and a 58-feature XGBoost, stacked with L2 logistic calibration. |
| **SAR telemetry** | [`radar_telemetry.py`](backend/preprocessing/radar_telemetry.py) computes target-to-clutter ratio, equivalent number of looks, Lee speckle suppression, cross-pol delta (HH − HV) and dynamic range. The viewer supports 1×–10× zoom, a calibrated 10 m/px ruler and split A/B comparison. |
| **Batch screening and analytics** | Up to 50 chips per request, a risk–coverage explorer across 0.50–0.95 operating points, analyst confirm/override (`PATCH /api/history/{id}/review`) and formula-injection-safe CSV export. |
| **Scene detection** | CA-CFAR target detector for `.npz`, `.json` and GeoTIFF rasters. |
| **Analyst workflow** | `Ctrl+K` / `⌘K` command palette, history drawer and a printable assessment report. |

---

## Production engineering

Serving a 6-model workload inside Render's free 0.1 vCPU / 512 MB sandbox without out-of-memory restarts required:

1. **ONNX memory control.** [`ort_utils.py`](backend/ort_utils.py) disables ONNX Runtime's arena and memory-pattern retention, pins thread counts and runs sequential micro-batches. `V3_LITE_TTA_VIEWS=1` evaluates `v3-lite` on a single view (8× fewer forward passes, 4×–5.5× lower local latency) while the full `v3` keeps all 8 views.
2. **Safe session swapping.** A process-wide lock in [`routers/predict.py`](backend/routers/predict.py) unloads resident models before loading the legacy `v1` model, then calls `gc.collect()` and `malloc_trim(0)` so memory returns to the OS.
3. **Two-tier LRU caching.** A 48-entry frontend cache ([`api.js`](frontend/src/api.js)) makes preset revisits instant. A 32-entry SHA-256-keyed backend cache ([`inference_cache.py`](backend/inference_cache.py)) skips repeat inference while still writing audit records.
4. **Edge rewrites and security headers.** [`vercel.json`](frontend/vercel.json) sets same-origin routing, `X-Frame-Options: DENY`, `nosniff`, `Referrer-Policy`, `Permissions-Policy` and immutable asset caching, with self-hosted fonts and no third-party trackers.
5. **Small frontend bundle.** Route-level `React.lazy()` and Rollup `manualChunks` keep Recharts (444.6 kB) off the landing path, so the entry bundle is **89.29 kB** (27.62 kB gzip).

---

## API reference

Interactive OpenAPI docs are served at `/docs` when running the backend locally.

<details>
<summary><strong>All endpoints</strong></summary>

| Method and path | Limits / guard | Description |
| :--- | :--- | :--- |
| `GET /health`, `/api/health` | Open | Service health, default model and loaded-model flags |
| `GET /api/models` | Open | Available models (`v1`, `v2`, `v3`, `v3-lite`) and metadata |
| `POST /api/predict` | `?model=v3-lite\|v3\|v2\|v1`, `&include_explain=false` | Single-chip prediction with telemetry, conformal set, optional explanation and audit ID |
| `POST /api/predict/explain-v3` | `?model=v3-lite\|v3` | ConvNeXt Eigen-CAM (75×75 heatmap + PNG overlay) and TreeSHAP attributions |
| `POST /api/predict/angle-sweep` | `v1` only | P(iceberg) across 30°–46° |
| `POST /api/predict/compare` | 10 req/min | `v1` vs. XGBoost baseline with consensus and GLCM features |
| `POST /api/predict/batch` | 5 req/min, max 50 chips | Batch classification with per-chip telemetry and audit logging |
| `POST /api/predict/upload` | 2 MB ceiling | `.json` or safe `.npz` upload (`allow_pickle=False`) |
| `POST /api/predict/gradcam` | 10 req/min | Legacy Keras Grad-CAM; HTTP 503 on slim builds |
| `POST /api/scene/detect` | 50 MB backend, 4 MB Vercel guard | CA-CFAR detection on `.npz`, `.json` or GeoTIFF |
| `GET /api/samples`, `/api/samples/{id}` | 404 when chips absent | Local-only chip catalog |
| `GET /api/history`, `PATCH .../review`, `GET .../export` | `HISTORY_ENABLED` | Paginated audit log, analyst override and sanitized CSV export |

</details>

---

## Getting started

### Option A: Docker Compose (full stack)

```bash
cp .env.example .env
docker compose up --build
```

Open `http://localhost`. Nginx serves the React app and proxies `/api/*` and `/health` to the backend.

### Option B: Backend container only

```bash
docker build -f backend/Dockerfile -t sar-vision-backend ./backend
docker run -p 8000:8000 -e ALLOWED_ORIGINS="http://localhost:5173" sar-vision-backend
```

### Option C: Local development

**Backend** (Python 3.11+):

```bash
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.lock
uvicorn main:app --app-dir backend --reload --port 8000
```

**Frontend** (Node LTS):

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api` and `/health` to `http://127.0.0.1:8000`.

### Tests and production build

```bash
# Backend tests (isolated SQLite DB, cache bypassed)
TESTING=1 pytest -q backend/tests
# Windows PowerShell: $env:TESTING="1"; .\.venv\Scripts\python.exe -m pytest -q backend/tests

# Evaluation pipeline tests
pytest -q tests/test_evaluate_cv.py

# Frontend production build
npm --prefix frontend run build
```

<details>
<summary><strong>Environment variables</strong></summary>

| Variable | Local default | Slim prod (`Dockerfile`) | Purpose |
| :--- | :---: | :---: | :--- |
| `LOW_MEMORY_MODE` | `0` | `1` | Disables ONNX arenas, enables session swapping and `malloc_trim(0)` |
| `V3_LITE_TTA_VIEWS` | `8` (`2` if low-memory) | `1` | D4 test-time-augmentation views for `v3-lite` (`v3` always uses 8) |
| `V3_TTA_BATCH_SIZE` | `1` | `1` | Micro-batch size for ONNX TTA calls |
| `MAX_CONCURRENT_INFERENCE` | `2` | `1` | Limits simultaneous heavy inferences |
| `HISTORY_ENABLED` | `true` | configurable | Toggles SQLite audit storage and `/api/history` |
| `V3_PARALLEL_EXEC` | `1` | `0` | Runs `v3` first-level branches in parallel or sequentially |
| `ORT_INTRA_OP_THREADS` | `2` | `1` | ONNX Runtime CPU thread cap |
| `ALLOWED_ORIGINS` | `localhost:5173,3000` | explicit domain(s) | Comma-separated CORS allow-list |

</details>

---

## Reproducing the evaluation

The competition data is **not included** in this repository. Download `train.json` from the [Kaggle competition page](https://www.kaggle.com/c/statoil-iceberg-classifier-challenge) and place it at `local_data/train.json` (this folder is git-ignored).

```bash
# Leakage-free 5-fold CV for the tabular models (about 2 minutes on CPU)
python evaluate_cv.py --models mlp,xgb,catboost --output local_data/cv_eval_tabular_5fold.json

# Same protocol without the incidence angle
python evaluate_cv.py --models mlp,xgb,catboost --angle-free --output local_data/cv_eval_tabular_angle_free_5fold.json
```

To include the fine-tuned ResNet50 (best run on a GPU), use [`evaluate_cv_colab.ipynb`](evaluate_cv_colab.ipynb) on Google Colab. It writes a checkpoint after every fold and can resume after a disconnect (`--save-each-fold --resume`).

---

## Project structure

```text
backend/            FastAPI app, ONNX/XGBoost inference, conformal + explainability, models
frontend/           React 18 + Vite + Tailwind SPA, Vercel config
deploy/hf-space/    Hugging Face Space deployment files
scripts/            Training and data utilities
tools/              Offline helpers (for example make_chip.py)
tests/              Evaluation pipeline tests
docs/               Documentation and screenshots
evaluate_cv.py      Leakage-free cross-validation script
evaluate_cv_colab.ipynb   Colab runner with per-fold checkpointing
```

---

## Limitations

- **Small dataset.** All numbers come from 1,604 labelled chips with cross-validation and no external test set, so treat them as indicative, not as operational performance.
- **Not for operational use.** This is a portfolio and research project. It has not been validated on other regions, seasons or sensors.
- **Public demo uses simulated chips.** Real competition imagery is not redistributed, so the hosted demo shows synthetic chips unless you add your own data locally.
- **Free-tier hosting.** Cold starts of about 50 seconds are expected after idle periods.

---

## Data attribution and license

- **Dataset.** Models and benchmarks use the [Statoil/C-CORE Iceberg Classifier Challenge](https://www.kaggle.com/c/statoil-iceberg-classifier-challenge) dual-polarization Sentinel-1 C-band dataset. In line with the competition rules, no competition imagery or derived pixel extracts are stored in git, Docker images or public deployments. [`tools/make_chip.py`](tools/make_chip.py) converts locally owned data offline.
- **Scope.** Licensing applies only to the original application code and does not extend to third-party satellite imagery.

---

## Author

**Milind Gaur** · B.Tech Computer Science, IILM University
[GitHub](https://github.com/milind2411) · [LinkedIn](https://www.linkedin.com/in/milind-gaur-a78102291)
