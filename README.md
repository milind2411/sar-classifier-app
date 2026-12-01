<div align="center">

# SAR Vision

**Sentinel-1 Dual-Polarization SAR Ship vs. Iceberg Classifier** — *Angle-free ONNX ensemble, Mondrian conformal uncertainty sets, Eigen-CAM + TreeSHAP explainability, and CFAR full-scene ATR.*

[![Live Demo](https://img.shields.io/badge/Live_Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://sar-classifier-app.vercel.app)
[![Backend Health](https://img.shields.io/badge/API_Health-Render-46E3B7?style=for-the-badge&logo=render&logoColor=000000)](https://sar-classifier-app.onrender.com/health)
[![CI](https://img.shields.io/github/actions/workflow/status/milind2411/sar-classifier-app/ci.yml?branch=master&style=for-the-badge&logo=githubactions&logoColor=white&label=CI)](https://github.com/milind2411/sar-classifier-app/actions/workflows/ci.yml)
[![Tests](https://img.shields.io/badge/Tests-154_passed-22C55E?style=for-the-badge&logo=pytest&logoColor=white)](backend/tests)

[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)](backend/main.py)
[![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-005CED?style=flat-square&logo=onnx&logoColor=white)](backend/ort_utils.py)
[![XGBoost](https://img.shields.io/badge/XGBoost-58_Features-EC4899?style=flat-square)](backend/xgb_inference.py)
[![React 18](https://img.shields.io/badge/React_18-20232A?style=flat-square&logo=react&logoColor=61DAFB)](frontend/src/App.jsx)
[![Vite](https://img.shields.io/badge/Vite-646CFF?style=flat-square&logo=vite&logoColor=white)](frontend/vite.config.js)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind_CSS-0F172A?style=flat-square&logo=tailwindcss&logoColor=38BDF8)](frontend/tailwind.config.js)

**[Live App](https://sar-classifier-app.vercel.app) · [Architecture](#architecture) · [Model Benchmarks](#model-benchmarks) · [Explainability & Conformal](#explainability-and-conformal-triage) · [Production Engineering](#production-engineering) · [Quickstart](#quickstart)**

<!-- Screenshot: capture dark-mode /app workspace showing SAR chip, Mondrian conformal set, and Eigen-CAM + TreeSHAP panel and save to docs/screenshots/workstation.png -->

</div>

---

## Why This Exists

- **Eliminating Orbit / Incidence-Angle Leakage:** On the Statoil/C-CORE Sentinel-1 dataset (`N = 1,604`), acquisition geometry correlates spuriously with target class across passes; naïve angle-fusion models (`v1` ResNet50) can flip classifications when `inc_angle` shifts from `30°` to `46°` on identical radar pixels, whereas the `v2`, `v3-lite`, and `v3` serving stacks drop `inc_angle` completely and are evaluated under strictly angle-grouped 5-fold `fold_coarse` nested cross-validation.
- **Overcoming Optical Blindness & Backscatter Ambiguity:** Polar shipping corridors are obscured by persistent cloud decks and months of winter darkness. Spaceborne C-band SAR (`5.405 GHz`) penetrates weather 24/7, but glacial volumetric scattering often overlaps metallic vessel corner-reflector amplitude—requiring calibrated multi-architecture ensembles paired with radar texture and radiometry telemetry rather than raw dB thresholds.
- **Asymmetric Maritime Safety Risk:** Missing an iceberg carries a far higher operational penalty than escalating a borderline ship return. Class-conditional Mondrian conformal prediction (`alpha_iceberg = 0.02`, `alpha_ship = 0.05`) and selective confidence gates (`0.87` for `v3-lite`, `0.84` for `v3`) surface ambiguous contacts (`{Ship, Iceberg}`) for analyst adjudication rather than silent auto-acceptance.
- **Multi-CNN Serving on a $0 / 512 MB RAM Tier:** Deployed full-stack with zero paid GPUs—combining FP16-weight ONNX compression (`ConvNeXt-Tiny` shrunk to `53.2 MB`), dynamic session swapping with `malloc_trim(0)`, single-view `v3-lite` low-memory inference, and two-tier bounded LRU caching inside Render's free container ceiling.

---

## Architecture

```mermaid
flowchart LR
    B["Browser SPA\nReact 18 + Vite · 89.3 kB entry\n48-entry LRU Cache · Self-hosted Fonts"] -->|Same-origin HTTPS| V["Vercel Edge Proxy\nfrontend/vercel.json (/api/*, /health)\nOWASP Headers + 1yr Asset Cache"]
    V -->|HTTPS Rewrite| R["Render FastAPI Container\nONNX Runtime + XGBoost (512 MB / 0.1 vCPU)\nLOW_MEMORY_MODE=1 · Swap + malloc_trim(0)"]
    R <-->|32-entry SHA-256 LRU| C["Pure Inference Cache\nDisabled when TESTING=1"]
    R -->|Audit Log & HITL| D[("SQLite predictions.db\nSanitized CSV Export")]
    U["UptimeRobot\n5-min GET /health Check"] -->|Keyword Monitor| R
```

- **Deployment Topology:** The frontend lives at [`sar-classifier-app.vercel.app`](https://sar-classifier-app.vercel.app) and proxies `/api/*` and `/health` over Vercel's edge network ([`frontend/vercel.json`](frontend/vercel.json)) directly to the slim FastAPI container on Render ([`backend/Dockerfile`](backend/Dockerfile)).
- **Kaggle Data Non-Redistribution:** No proprietary Sentinel-1 competition pixel arrays are committed to git, shipped in Docker images, or served publicly. When [`samples_available`](backend/routers/samples.py) is `false`, [`frontend/src/api.js`](frontend/src/api.js) short-circuits cleanly to deterministic client-side physics-inspired synthetic radar chips ([`syntheticChips.js`](frontend/src/data/syntheticChips.js)), clearly badged as `Simulated demo` in the workspace.

---

## Model Benchmarks

Evaluated via strictly incidence-angle-grouped 5-fold `fold_coarse` nested cross-validation on Statoil/C-CORE (`N = 1,604`, no independent held-out external test set), reproduced via [`scripts/train_v4_sar_fm_colab.py`](scripts/train_v4_sar_fm_colab.py) and [`backend/models/v3_config.json`](backend/models/v3_config.json). PyTorch and Sentinel-1 Foundation Model (`CROMA`) weights are **offline GPU research benchmarks only** and are excluded from production CPU serving.

| Model / Tier | Runtime Status | Accuracy | LogLoss | ROC-AUC | Review Gate | Angle-Free | Conformal Sets |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v3-lite` (UI Default, 4 Native)** | **Live ONNX** | **`91.83%`** | **`0.19976`** | **`0.97637`** | `0.87` (`97.29%` sel. @ `82.92%` cov.) | Yes | Yes (`q_ice=0.893`, `q_ship=0.725`) |
| **`v3` (Full 6-Model Hybrid)** | **Live ONNX** | `91.58%` | `0.20245` | `0.97546` | `0.84` (`96.81%` sel. @ `83.92%` cov.) | Yes | Yes (`q_ice=0.893`, `q_ship=0.717`) |
| **`v2` (Lee Ensemble: EffV2-S + Small CNN)** | **Live ONNX** | `—` | `—` | `—` | `0.825` (median CV gate targeting `97%`) | Yes | Gate only |
| **XGBoost Baseline (`xgb_baseline_v3`)** | **Live XGBoost** | `88.16%` | `0.28274` | `0.95098` | L1 Stack + `/compare` + TreeSHAP | Yes | No |
| **`v1` (Legacy ResNet50 + Angle MLP)** | **Live ONNX (Diag.)** | `—` | `—` | `—` | Direct `0.50` cutoff | **No** (`uses θ`) | No |
| **CROMA Stage A (Frozen Linear Probe)** | Offline GPU Benchmark | `85.16%` | `0.34854` | `0.93043` | `—` | Yes | No |
| **CROMA Stage B (Rank-8 LoRA + 8× TTA)** | Offline GPU Benchmark | `89.59%` | `0.34209` | `0.96052` | `—` | Yes | No |
| **`v4` (`v3-lite` + CROMA, GPU Benchmark)** | Offline GPU Benchmark | **`92.14%`** | **`0.18899`** (`-0.01077`) | **`0.97833`** | Mean CROMA weight `0.3906` | Yes | No |

> **Provenance note (`v1` & `v2`):** Standalone 5-fold CV summary scalars are marked `—` for `v1` (original Kaggle fold evaluation logs were lost in a notebook reset; retained specifically for `/compare`, `/angle-sweep`, and local optional Grad-CAM diagnostics) and `v2` ([`v2_config.json`](backend/models/v2_config.json) records per-model temperatures `0.8143` / `0.8317` and the `0.825` review gate targeting `97%` accepted accuracy without full OOF scalars).

---

## Explainability and Conformal Triage

- **TensorFlow-Free Spatial & Tabular XAI (`POST /api/predict/explain-v3`):** Combines **rank-1 SVD Eigen-CAM** extracted directly from ConvNeXt-Tiny's pre-GAP `(768, 4, 4)` ONNX activation map (upsampled bilinearly to `75×75` with an encoded transparent RGBA PNG overlay) and exact **TreeSHAP** (`pred_contribs=True`) log-odds feature attributions across 58 physical descriptors. Zero TensorFlow or Matplotlib dependencies in the production container ([`backend/explain_v3.py`](backend/explain_v3.py)).
- **Class-Conditional Mondrian Conformal Prediction:** Uses split conformal quantiles calibrated separately by class (`alpha_iceberg = 0.02`, `alpha_ship = 0.05`) in [`backend/conformal.py`](backend/conformal.py) to emit mathematically grounded prediction sets (`{Ship}`, `{Iceberg}`, `{Ship, Iceberg}`, or `{}`). On nested CV, `v3-lite` achieves `98.14%` iceberg / `95.18%` ship (`96.57%` overall) empirical coverage with `86.47%` singleton rate (`1.135` avg set size).
- **Optional Legacy Grad-CAM:** Full local/TensorFlow installs can inspect ResNet50 `v1` gradients at `conv3_block4_3_conv` (`10×10` grid, chosen over the coarse `3×3` final conv block). Slim production deploys gracefully omit TensorFlow and return a structured HTTP `503` directing callers to Eigen-CAM + TreeSHAP.

<table>
  <tr>
    <th width="50%">Surface Vessel Preset (Simulated SAR Demo)</th>
    <th width="50%">Glacial Iceberg Preset (Simulated SAR Demo)</th>
  </tr>
  <tr>
    <td>
      <img src="docs/screenshots/explain-v3-ship.png" alt="Native v3 Explainability on simulated vessel chip showing ConvNeXt-Tiny Eigen-CAM stats and XGBoost TreeSHAP drivers" width="100%" />
    </td>
    <td>
      <img src="docs/screenshots/explain-v3-iceberg.png" alt="Native v3 Explainability on simulated iceberg chip showing warm Eigen-CAM overlay hotspot and XGBoost TreeSHAP drivers" width="100%" />
    </td>
  </tr>
  <tr>
    <td align="center"><sub><strong>Ship Signature:</strong> ConvNeXt logit <code>-3.258</code> · Active focus <code>36.0%</code> · Mean activation <code>40.1%</code> · TreeSHAP margin <code>-4.348</code></sub></td>
    <td align="center"><sub><strong>Iceberg Signature:</strong> ConvNeXt logit <code>+1.826</code> · Active focus <code>24.7%</code> · Mean activation <code>31.0%</code> · TreeSHAP margin <code>+2.703</code></sub></td>
  </tr>
</table>

---

## Key Capabilities

| Capability | Implementation Details |
| :--- | :--- |
| **Angle-Free Multi-CNN + GBDT Stack** | Combines **ConvNeXt-Tiny** (`raw [HH, HV, 0.5*(HH+HV)]`, FP16-stored / FP32-compute `53.2 MB`), **DenseNet-121** (`45×45 crop45` hybrid linear-power composite), a **5-fold Small CNN Raw** ONNX bag, and **58-feature angle-free XGBoost** (24 `5×5` Lee GLCM Haralick + 24 clutter moments + 10 raw-dB morphology/radiometry descriptors) stacked with L2 logistic calibration. |
| **SAR Signal Processing & Telemetry** | [`radar_telemetry.py`](backend/preprocessing/radar_telemetry.py) evaluates clutter-annulus **Target-to-Clutter Ratio (`TCR` dB)**, filtered **Equivalent Number of Looks (`ENL`)**, Lee speckle suppression `%`, cross-pol delta (`HH − HV`), and dynamic range. Canvas viewer supports continuous zoom (`1×–10×`), `10 m/px` calibrated target measurement ruler, and split-curtain A/B overlay wipes. |
| **Wide-Scene CA-CFAR ATR (`/scene`)** | [`cfar_prescreener.py`](backend/preprocessing/cfar_prescreener.py) & [`routers/scene.py`](backend/routers/scene.py) perform 2D CA-CFAR target detection with bright-ship sidelobe suppression and GeoTIFF IFD metadata parsing on `.npz`, `.json`, and `.tif`/`.tiff` rasters (`50 MB` local/Docker limit; `4 MB` client-side guard when routed through Vercel's serverless proxy) with target triage directly into `/app`. |
| **Batch Screening (`/batch`) & Analytics (`/analytics`)** | Screens up to `50` chips per request (`POST /api/predict/batch`), renders interactive **Risk–Coverage Frontier Explorer** across `0.50–0.95` operating points (`N = 1,604` `v3` OOF curve), exposes HITL analyst confirmation/overrides (`PATCH /api/history/{id}/review`), and exports formula-injection-sanitized CSV audit logs (`GET /api/history/export`). |
| **Keyboard-First Analyst UX** | Global `Ctrl+K` / `⌘K` Command Palette for instant target/model/route switching, persistent inspection drawer (`HistoryDrawer`), printable assessment dossier (`ExecutiveReportModal`), and dynamic route page titles. |

---

## Production Engineering

Running a 6-model multi-CNN + GBDT workload reliably inside Render's free **`0.1 vCPU / 512 MB RAM`** sandbox without `502` OOM worker restarts required targeted systems work across memory management, caching, proxy routing, and bundle splitting:

1. **512 MB ONNX Arena Disabling & Single-View `v3-lite` TTA (`LOW_MEMORY_MODE=1`):**
   - [`ort_utils.py`](backend/ort_utils.py) disables ONNX Runtime's permanent arena retention (`enable_cpu_mem_arena = False`, `enable_mem_pattern = False`), pins thread counts (`ORT_INTRA_OP_THREADS=1`, `V3_PARALLEL_EXEC=0`, `MAX_CONCURRENT_INFERENCE=1`), and runs sequential `V3_TTA_BATCH_SIZE=1` micro-batches.
   - `V3_LITE_TTA_VIEWS=1` in [`backend/Dockerfile`](backend/Dockerfile) evaluates `v3-lite` on the canonical identity view (8× fewer CNN forward passes than 8-view TTA), delivering `4×–5.5×` lower local latency while maintaining `92.35%–99.34%` confidence across all 8 clear synthetic presets and preserving `Needs Analyst Review` (`0.5896`, `{Ship, Iceberg}`) on the marginal boundary target—while leaving full `v3` untouched at 8 D4 views.
2. **Thread-Safe Dynamic Session Swapping & `malloc_trim(0)`:**
   - Guarded by a process-wide reentrant lock (`_MODEL_SWAP_LOCK`), [`routers/predict.py`](backend/routers/predict.py) unloads resident `v3` / `v2` ONNX sessions before loading legacy `v1` ResNet50 for `/api/predict/angle-sweep` (sequential `batch_size=1`, capped at 11 steps in `LOW_MEMORY_MODE=1`) or `/api/predict/compare` (unloading `v1` again before running XGBoost), calling `gc.collect()` plus Linux `libc.so.6` `malloc_trim(0)` so C++ heap pages return to the OS.
3. **Two-Tier Bounded LRU Caching:**
   - **Frontend (`maxsize=48`):** In-memory `Map` cache in [`frontend/src/api.js`](frontend/src/api.js) keyed by `(endpoint, model, chipPayloadHash, inc_angle)` gives `0 ms` zero-network preset & tab revisits, while explicit **Retry** / **Refresh** actions bypass the cache (`bypassCache: true`).
   - **Backend (`maxsize=32`):** Thread-safe OrderedDict cache in [`backend/inference_cache.py`](backend/inference_cache.py) keyed by SHA-256 of `(endpoint, model, round(inc_angle, 4), band_1 bytes, band_2 bytes)` intercepts repeat public-preset inference before model locking/loading (auto-disabled under `TESTING=1`), while running SQLite `log_prediction()` afterward so audit records and `prediction_id` stay intact.
4. **Same-Origin Edge Rewrites, Security Headers & Zero External Trackers:**
   - [`frontend/vercel.json`](frontend/vercel.json) routes `/api/*` and `/health` cleanly on the same origin to eliminate CORS preflights and prevent strict privacy shields (e.g. Brave Shields) from blocking cross-site Render API calls, alongside OWASP security headers (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `Permissions-Policy`), immutable asset caching, and self-hosted `@fontsource/space-grotesk` & `@fontsource/jetbrains-mono` typography.
5. **Frontend Bundle & Code-Splitting Diet:**
   - Route-level `React.lazy()` + `<Suspense>` in [`frontend/src/App.jsx`](frontend/src/App.jsx) paired with Rollup `manualChunks` in [`frontend/vite.config.js`](frontend/vite.config.js) keeps `Recharts` (`444.60 kB` `vendor-charts`) completely off the landing critical path, trimming the entry bundle to **`89.29 kB` (`27.62 kB` gzip)**.

---

## API Reference

Interactive OpenAPI / Swagger documentation is served at `/docs` when running the backend locally.

<details>
<summary><strong>Click to expand all FastAPI endpoints</strong></summary>

| Method & Path | Rate Limit / Guard | Description |
| :--- | :--- | :--- |
| `GET /health` & `/api/health` | Open | Service health (`status: ok`), `default_model`, `v3_available`, `samples_available`, and `models_loaded` flags |
| `GET /api/models` | Open | Lists available ONNX models (`v1`, `v2`, `v3`, `v3-lite`), `default_model`, and live `v3`/`v3_lite` metadata |
| `POST /api/predict` | `?model=v3-lite, v3, v2, v1`, `&include_explain=false` | Single-chip prediction, SAR telemetry, Mondrian conformal set, optional Eigen-CAM + TreeSHAP, and SQLite audit ID |
| `POST /api/predict/explain-v3` | `?model=v3-lite, v3` | TensorFlow-free ONNX ConvNeXt Eigen-CAM (`75×75` heatmap + PNG overlay) and 58-feature XGBoost TreeSHAP |
| `POST /api/predict/angle-sweep` | `v1` ResNet50 | Evaluates P(iceberg) across `30°–46°` (`step 2°` default) with sequential low-memory swapping |
| `POST /api/predict/compare` | `10 req/min` | Runs `v1` ResNet50 vs. 58-feature XGBoost baseline sequentially, returning consensus agreement & GLCM features |
| `POST /api/predict/batch` | `5 req/min`, max `50` chips | Multi-chip batch classification with per-chip telemetry and audit logging |
| `POST /api/predict/upload` | `2 MB` ceiling | Direct `.json` or safe non-pickle `.npz` chip upload (`allow_pickle=False`) |
| `POST /api/predict/gradcam` | `10 req/min` | Optional legacy `v1` Keras Grad-CAM (`conv3_block4_3_conv`); returns HTTP `503` on TensorFlow-free slim builds |
| `POST /api/scene/detect` (`/api/scene/ingest`) | `50 MB` backend (`4 MB` Vercel guard) | Full-scene CA-CFAR target detector for `.npz`, `.json`, and GeoTIFF (`.tif` / `.tiff`) rasters |
| `GET /api/samples` & `/api/samples/{sample_id}` | `404` when chips absent | Curated target catalog and local-only chip loader (`frontend` falls back to synthetic chips on public hosts) |
| `GET /api/history`, `PATCH .../review`, `GET .../export` | `HISTORY_ENABLED` (`404` if disabled) | Paginated SQLite log (`/api/history`), HITL override (`/api/history/{id}/review`), and sanitized CSV export (`/api/history/export`) |

</details>

---

## Quickstart

### Option A: Docker Compose (Full Stack)

```bash
cp .env.example .env
docker compose up --build
```

Open `http://localhost` (Nginx serves the React SPA and proxies `/api/*` and `/health` internally to the backend container).

### Option B: Slim Production Backend Container Only

```bash
docker build -f backend/Dockerfile -t sar-vision-backend ./backend
docker run -p 8000:8000 -e ALLOWED_ORIGINS="http://localhost:5173" sar-vision-backend
```

### Option C: Local Development

**Backend (Python 3.11+):**

```bash
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.lock
uvicorn main:app --app-dir backend --reload --port 8000
```

**Frontend (Node LTS):**

```bash
cd frontend
npm install
npm run dev
```

Visit `http://localhost:5173` (Vite proxies `/api` and `/health` to `http://127.0.0.1:8000`).

### Run Test Suites & Production Build

```bash
# Backend pytest suite (isolated SQLite DB + TESTING=1 cache bypass)
TESTING=1 pytest -q backend/tests
# Windows PowerShell: $env:TESTING="1"; .\.venv\Scripts\python.exe -m pytest -q backend/tests

# Frontend production bundle check
npm --prefix frontend run build
```

### Key Environment Variables

| Variable | Local Default | Slim Prod (`Dockerfile`) | Purpose |
| :--- | :---: | :---: | :--- |
| `LOW_MEMORY_MODE` | `0` | `1` | Disables ORT arenas/mem patterns, enables `v1`/`v3`/`v2` session swapping + `malloc_trim(0)` |
| `V3_LITE_TTA_VIEWS` | `8` (`2` if low-mem) | `1` | D4 TTA views sliced (`[1, 8]`) for `v3-lite` (`v3` always uses all 8 views) |
| `V3_TTA_BATCH_SIZE` | `1` | `1` | Micro-batch size for ONNX TTA calls in [`ort_utils.py`](backend/ort_utils.py) |
| `MAX_CONCURRENT_INFERENCE` | `2` | `1` | Bounded semaphore limiting simultaneous heavy neural inferences |
| `HISTORY_ENABLED` | `true` | Configurable | Toggles SQLite audit storage & `/api/history` endpoints (`404` when `false`) |
| `V3_PARALLEL_EXEC` | `1` | `0` | Runs `v3` L1 branches concurrently (`1`) vs. strictly sequentially (`0`) |
| `ORT_INTRA_OP_THREADS` | `2` | `1` | ONNX Runtime CPU intra-op thread cap |
| `ALLOWED_ORIGINS` | `localhost:5173,3000` | Explicit domain(s) | Comma-separated CORS allow-list (`main.py`) |

---

## Data Attribution & License

- **Dataset Attribution:** Models and cross-validation benchmarks use the [Statoil/C-CORE Iceberg Classifier Challenge](https://www.kaggle.com/c/statoil-iceberg-classifier-challenge) dual-polarization Sentinel-1 C-band SAR dataset. In strict compliance with Kaggle competition rules, **no competition chip imagery or derived pixel extracts are stored or redistributed** in git, Docker builds, or public deployments (`tools/make_chip.py` converts local user-owned data offline).
- **Author & Scope:** Built by **Milind Gaur** for maritime ATR systems engineering & portfolio demonstration. Software licensing applies solely to original application code and does not extend to third-party satellite imagery products.
