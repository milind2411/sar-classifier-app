# SAR Vision (`sar-classifier-app`) — System Architecture

> **Production Automated Target Recognition (ATR) for Sentinel-1 C-Band Dual-Polarization Maritime SAR Imagery**
>
> **Document scope:** Verified directly against the live repository configuration, runtime services, ONNX model metadata, build outputs, and automated test suite. All active UI routes, model artifacts, memory-control knobs, and legacy backend-only endpoints are explicitly distinguished.

---

## 1. Executive Overview & Design Constraints

**SAR Vision** classifies `75×75` Sentinel-1 C-band dual-polarization (`HH`, `HV`, `10 m/px` nominal resolution, `5,625` floats per band) radar chips into **Surface Vessel (`ship`, label `0`)** or **Glacial Iceberg (`iceberg`, label `1`)**. Rather than shipping a single research neural network, the application pairs angle-free multi-family ensembles with calibrated uncertainty quantification, physical radar telemetry, and native attribution under strict free-tier hosting budgets.

### Core System Objectives
- **Eliminate incidence-angle orbit leakage:** Legacy single-branch/fusion models (`v1` ResNet50) consume the satellite look angle (`inc_angle`), exploiting dataset acquisition correlations rather than radar scattering physics. All production ensembles (`v2`, `v3`, `v3-lite`) and the tabular baseline ([xgb_metadata_v3.json](../backend/models/xgb_metadata_v3.json)) enforce `uses_inc_angle: false`.
- **Calibrated uncertainty & abstention:** Combine L2-regularized logit stacking and selective confidence gates (`review_threshold`) with distribution-free **Mondrian Split Conformal Prediction** ([conformal.py](../backend/conformal.py)) guaranteeing class-conditional coverage (`α_iceberg = 0.02`, `α_ship = 0.05`) and emitting `{Ship, Iceberg}` escalation sets for human-in-the-loop (HITL) triage.
- **Native Explainability without Deep Learning frameworks:** Explain the active ConvNeXt-Tiny + XGBoost (`v3` / `v3-lite`) stack using framework-free ONNX Rank-1 SVD Eigen-CAM and exact XGBoost TreeSHAP ([explain_v3.py](../backend/explain_v3.py)), avoiding Keras/TensorFlow runtime bloat.

### Engineering & Deployment Constraints

| Constraint | Runtime / Infrastructure Impact | Architectural Mitigation |
| :--- | :--- | :--- |
| **Render Free Tier (`0.1 vCPU`, `512 MB RAM`)** | Simultaneous multi-session ORT allocation or multi-thread C-heap fragmentation triggers HTTP `502` / Linux OOM kill. | `v3-lite` frontend default ([models.js](../frontend/src/data/models.js)), `LOW_MEMORY_MODE=1` ([ort_utils.py](../backend/ort_utils.py), [Dockerfile](../backend/Dockerfile)), single-view TTA (`V3_LITE_TTA_VIEWS=1`), micro-batching (`V3_TTA_BATCH_SIZE=1`), `_INFERENCE_SEMAPHORE` (`MAX_CONCURRENT_INFERENCE=1`), `_MODEL_SWAP_LOCK` + Linux `malloc_trim(0)`. |
| **No PyTorch / TensorFlow in Production** | `tensorflow-cpu` and `140.89 MB` `best_resnet_fusion.keras` exceed RAM and image budgets. | Slim image uses [requirements-prod.txt](../backend/requirements-prod.txt) (`onnxruntime`, `xgboost`, `numpy`, `scipy`, `tifffile`, `fastapi`). Legacy `/api/predict/gradcam` degrades cleanly with HTTP `503` directing callers to `/api/predict/explain-v3`. |
| **Privacy Browsers & Third-Party Blocks** | Strict shields (e.g., Brave Shields) block cross-origin `fetch`/`POST` calls between separate `vercel.app` and `onrender.com` origins. | Same-origin reverse proxy in [vercel.json](../frontend/vercel.json) rewrites `/api/:path*` and `/health` to Render so browser traffic stays first-party. |
| **Cold Starts & Ephemeral Container Disk** | Free Render dynos sleep after inactivity; local SQLite resets across redeploys unless backed by a persistent disk mount. | 5-minute external `GET /health` pings (UptimeRobot) + startup prewarm of `v3-lite` only (`_prewarm_models()` in [main.py](../backend/main.py)) + client retry/health-probe differentiation in [api.js](../frontend/src/api.js). |

---

## 2. High-Level Deployment & Cloud Topology

SAR Vision supports two deployment topologies: a split **Vercel + Render** serverless/container production deployment and a self-hosted **Docker Compose + Nginx** topology ([docker-compose.yml](../docker-compose.yml)).

```mermaid
flowchart LR
    User["User Browser (React 18 + Vite 6 SPA, 48-slot Cache)"] -->|"Same-origin HTTPS (/app, /api/*, /health)"| Vercel["Vercel Edge CDN (vercel.json OWASP Headers)"]
    Vercel -->|"Immutable /assets/* Static JS/CSS/Fonts"| BrowserAssets["Browser Asset Cache (max-age=31536000)"]
    Vercel -->|"Reverse Proxy Rewrite: /api/* & /health"| Render["Render Docker Container (0.1 vCPU / 512 MB RAM)"]
    Monitor["UptimeRobot Keepalive (5-min GET /health)"] -->|"Prevent Free-Dyno Spin-Down"| Render

    subgraph DockerRuntime["Render Container (backend/Dockerfile, python:3.11.11-slim, non-root appuser)"]
        Render --> Middleware["DynamicProxyHeadersMiddleware + SlowAPI + CORSMiddleware"]
        Middleware --> FastAPI["FastAPI + Uvicorn (inference_cache 32-LRU)"]
        FastAPI --> Inference["ONNX Runtime 1.31.0 + XGBoost 3.2.0 (v3-lite Prewarmed)"]
        FastAPI --> SQLite["SQLite (/app/data/predictions.db, Audit + HITL)"]
    end

    subgraph LocalCompose["Local / Self-Hosted Stack (docker-compose.yml)"]
        ComposeClient["Local Browser (:80)"] --> Nginx["sar-frontend (Nginx Alpine, frontend/nginx.conf)"]
        Nginx -->|"proxy_pass /api/ & /health (sar-vision-network)"| LocalAPI["sar-backend (:8000) + sar-vision-db Volume"]
    end
```

### Proxy & Edge Details
- **Vercel Same-Origin Rewrites & Security Headers ([vercel.json](../frontend/vercel.json)):**
  - Rewrites `/health` -> `https://sar-classifier-app.onrender.com/health`, `/api/:path*` -> `https://sar-classifier-app.onrender.com/api/:path*`, and SPA fallback `/(.*)` -> `/index.html`.
  - Enforces OWASP response headers across all routes (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy: geolocation=(), microphone=(), camera=()`) and immutable 1-year caching (`public, max-age=31536000, immutable`) on `/assets/(.*)`.
- **Trusted Proxy IP Extraction ([main.py](../backend/main.py), [Dockerfile](../backend/Dockerfile)):**
  - Uvicorn enables `--proxy-headers` conditionally when `FORWARDED_ALLOW_IPS` is configured.
  - `DynamicProxyHeadersMiddleware` reads `X-Forwarded-For` right-to-left, trusting hops matching `FORWARDED_ALLOW_IPS` so SlowAPI per-IP rate limiting identifies the true client IP rather than the shared Vercel proxy address (`test_proxy_aware_rate_limiting_throttles_per_forwarded_ip`).
- **Docker Compose Local Bridge ([docker-compose.yml](../docker-compose.yml), [frontend/Dockerfile](../frontend/Dockerfile), [frontend/nginx.conf](../frontend/nginx.conf)):**
  - Two-stage frontend build (`node:20-alpine` -> Nginx Alpine) exposes `${FRONTEND_PORT:-80}:80`, serves static assets with `gzip` and SPA `try_files` routing, proxies `/api/` and `/health` over `sar-vision-network` to `http://backend:8000`, and persists SQLite state in the named volume `sar-vision-db`.

---

## 3. End-to-End Request Lifecycle & Two-Tier Caching

Classification requests traverse **Tier 1 (Browser IEEE-754 Bit-Hash LRU)** -> **Vercel Proxy & Retry/OOM Probe Layer** -> **FastAPI Security/Validation Pipeline** -> **Tier 2 (Server SHA-256 `OrderedDict` LRU)** -> **Serialized Model Execution & Conformal Calibration** -> **SQLite Audit Persistence**.

```mermaid
sequenceDiagram
    autonumber
    participant UI as "React UI (ChipContext)"
    participant Cache1 as "Client Cache (api.js, 48 slots)"
    participant Net as "Vercel Edge to Render FastAPI"
    participant Limiter as "ProxyHeaders + SlowAPI + Pydantic v2"
    participant Cache2 as "Server Cache (inference_cache.py, 32 slots)"
    participant Engine as "SARClassifierV3 + Conformal"
    participant DB as "SQLite (history.py)"

    UI->>Cache1: classifyChip(band_1, band_2, model=v3-lite)
    Cache1->>Cache1: FNV bit-hash over IEEE-754 Float64Arrays
    alt Client Cache Hit
        Cache1-->>UI: Return cached verdict (FROM_CACHE_SYM)
    else Client Cache Miss
        Cache1->>Net: POST /api/predict?model=v3-lite (timeout 90s)
        Net->>Limiter: Validate trusted IP, rate limit, 5625 finite floats
        Limiter->>Cache2: SHA-256 key (unless TESTING=1)
        alt Server Cache Hit
            Cache2-->>Engine: Return deepcopy(payload) bypassing ONNX
        else Server Cache Miss
            Cache2->>Engine: Acquire _MODEL_SWAP_LOCK and _INFERENCE_SEMAPHORE
            Engine->>Engine: Run ORT micro-batches + XGBoost + L2 stack + Conformal + Telemetry
            Engine-->>Cache2: Store deepcopy(payload) in OrderedDict
        end
        Engine->>DB: log_prediction() outside cache -> new prediction_id
        DB-->>Net: Return PredictionOutput + conformal + telemetry
        alt HTTP 502 / Network Abort
            Net->>Net: Probe GET /health (4s)
            Net-->>UI: If healthy -> OOM error (advise v3-lite), else backoff retry [3s, 6s]
        else HTTP 200 OK
            Net-->>Cache1: Cache response (48-slot LRU)
            Cache1-->>UI: Update Verdict, Conformal badge, HITL controls
        end
    end
```

### Key Caching & Fault-Recovery Mechanics
1. **Default Model Asymmetric Resolution:** The UI defaults `selectedModel` to `'v3-lite'` ([models.js](../frontend/src/data/models.js)) to safeguard free-tier memory, whereas direct backend calls to `POST /api/predict` without `?model=` resolve via `resolve_default_model()` ([predict.py](../backend/routers/predict.py)) to `'v3'` if all 6 artifacts exist on disk, falling back to `'v2'` if `'v3'` is absent.
2. **Tier 1 Client Cache ([api.js](../frontend/src/api.js)):** Hashes IEEE-754 64-bit float bit representations (`Float64Array` / `Uint32Array`) of both bands with `endpoint|modelKey|includeExplain|incAngle` into a bounded `48`-entry `Map`. Cached responses carry `FROM_CACHE_SYM` so UI timers/badges can distinguish instant local replays; explicit user retries (`bypassCache: true`) bypass Tier 1.
3. **Resilient Retry & OOM Detection ([api.js](../frontend/src/api.js)):** Network requests use `REQUEST_TIMEOUT_MS = 90_000` (`180_000` for `/api/predict/batch` on `v3`/`v3-lite`) with up to `MAX_RETRIES = 2` (`[3_000, 6_000]` ms backoff).
   - **JSON HTTP `503`:** Tagged `isFeatureUnavailable = true` & `isNonRetryable = true` (e.g., `/api/predict/gradcam` without TensorFlow) and fails immediately without retries.
   - **HTTP `502` or Non-JSON `503` or Cross-Origin `TypeError`:** Triggers an immediate `isEngineHealthyNow(4000)` probe to `/health`. If `/health` returns `200 OK`, Render likely restarted the worker after a `512 MB` OOM event rather than suffering a cold boot; retries abort immediately and raise `formatOomSuggestion()` recommending `v3-lite`.
4. **Tier 2 Server Cache ([inference_cache.py](../backend/inference_cache.py)):** Thread-safe `BoundedInferenceCache` (`OrderedDict`, `DEFAULT_INFERENCE_CACHE_MAXSIZE = 32`, canonical SHA-256 key via `compute_inference_cache_key`) stores deep copies of expensive inference outputs across `/api/predict`, `/api/predict/explain-v3`, `/api/predict/angle-sweep`, and `/api/predict/compare`. Disabled automatically whenever `TESTING=1` so integration tests always exercise real model code paths.
5. **Audit Logging Outside Cache:** `log_prediction()` in [history.py](../backend/history.py) runs **after** Tier 2 lookup (`routers/predict.py`), ensuring repeated identical classifications skip ONNX/XGBoost compute while still recording distinct timestamps and sequential SQLite `prediction_id` rows (`test_inference_cache_hits_lru_and_testing_guard`).

---

## 4. ML, SAR Signal Processing & Conformal Pipeline

The inference stack deliberately isolates preprocessing pipelines per model family because `v1`, `v2`, and `v3` ONNX graphs expect incompatible amplitude scaling and spatial filtering.

```mermaid
flowchart TD
    Raw["Raw Chip Input (75x75 HH dB, 75x75 HV dB, optional inc_angle)"] --> Telemetry["radar_telemetry.py: Linear Power (25x25 Core vs Annulus): TCR, ENL, Speckle%, Dynamic Range"]

    Raw --> PathV1["v1 Legacy: sar_preprocessing.py (5x5 Lee Filter + Per-Sample Min-Max [0,1] + inc_angle)"]
    PathV1 --> ONNXV1["sar_classifier.onnx (94.57 MB ResNet50 Fusion)"]

    Raw --> PathV2["v2 Lee Stack: preprocessing_v2.py (7x7 Lee Filter, eps=1e-8, [HH, HV, HH-HV], 8-View TTA)"]
    PathV2 --> ONNXV2["sar_effv2s_v2.onnx (80.94 MB) + sar_small_cnn_v2.onnx (2.35 MB)"]

    Raw --> PathRawMean["v3 Raw Mean Stack: [HH, HV, 0.5*(HH+HV)] float32 (1 View v3-lite Prod vs 8-View TTA)"]
    PathRawMean --> ONNXV3Raw["convnext_tiny (55.77 MB) + 5x small_cnn_raw (2.35 MB ea)"]

    Raw --> PathHybrid["v3 Hybrid Power Stack: [HH, HV, log1p(100*(P_HH+P_HV))] float32"]
    PathHybrid --> ONNXV3Dense["densenet121_crop45 (28.25 MB)"]

    Raw --> PathTab["Tabular Branch: feature_extraction.py (58 Angle-Free GLCM, Morphology, Clutter & Lee-Atten Features)"]
    PathTab --> XGB["xgb_baseline_v3.json (977.7 KB XGBoost Margin)"]

    ONNXV2 -->|"Full v3 Only (6 models)"| TempScale["Logit Temperature Scaling + L2 Logistic Meta-Learner (v3_config.json)"]
    ONNXV3Raw -->|"v3 & v3-lite (4 models)"| TempScale
    ONNXV3Dense -->|"v3 & v3-lite (4 models)"| TempScale
    XGB -->|"v3 & v3-lite (4 models)"| TempScale

    TempScale -->|"Calibrated P(Iceberg)"| Gate["Selective Gate (needs_review: below 0.87 v3-lite / below 0.84 v3)"]
    TempScale -->|"Calibrated P(Iceberg)"| Conformal["Mondrian Split Conformal (conformal.py): {Ship}, {Iceberg}, or {Ship, Iceberg}"]
```

### Signal Processing & Model Family Separation
- **Telemetry ([radar_telemetry.py](../backend/preprocessing/radar_telemetry.py)):** Converts decibel values back to linear power ($10^{\text{dB}/10}$) before measuring central `25×25` target ROI vs outer clutter annulus, reporting Target-to-Clutter Ratio (`target_to_clutter_ratio_db`), Equivalent Number of Looks (`enl_filtered` vs raw), speckle reduction percentage, dynamic range, and cross-pol delta (`HH - HV`).
- **Two Deliberately Incompatible Neural Pipelines:**
  - `v1` ([sar_preprocessing.py](../backend/preprocessing/sar_preprocessing.py)): Applies a `5×5` Adaptive Lee speckle filter, per-sample `[0, 1]` min-max normalization, and normalized `inc_angle` into [inference.py](../backend/inference.py).
  - `v2` ([preprocessing_v2.py](../backend/preprocessing/preprocessing_v2.py)): Uses a `7×7` Adaptive Lee filter (`LEE_EPS = 1e-8`) with **no** per-sample normalization and **no** incidence angle, stacking `[HH_lee, HV_lee, HH_lee - HV_lee]`; dataset-level standardization and bilinear resize to `128 px` are baked directly into `sar_effv2s_v2.onnx` and `sar_small_cnn_v2.onnx`.
- **58 Angle-Free Tabular Features ([feature_extraction.py](../backend/preprocessing/feature_extraction.py)):** Computes Grey-Level Co-occurrence Matrix (`GLCM`) statistics at `d ∈ {1, 2}`, higher-order backscatter moments, linear-power TCR/PBR ratios, `7×7` Lee peak attenuation deltas (`lee7_atten_hh_db`), and morphological footprint area (`morph_area`) with `uses_inc_angle: false`.

### Ensemble Weights, Temperatures & Nested-CV Benchmarks (`fold_coarse`, `N = 1,604`: `753` Icebergs, `851` Ships)

All CV metrics below are verified from [v3_config.json](../backend/models/v3_config.json), [v2_config.json](../backend/models/v2_config.json), [xgb_metadata_v3.json](../backend/models/xgb_metadata_v3.json), [models.js](../frontend/src/data/models.js), and [BenchmarkTable.jsx](../frontend/src/components/BenchmarkTable.jsx) under strict orbit/incidence-angle-grouped `fold_coarse` cross-validation:

| Model / Tier | Artifact(s) & Disk Size | Runtime Status | Accuracy | LogLoss | ROC-AUC | Selective Acc @ Coverage (`Threshold`) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`xgb_angle_free`** | `xgb_baseline_v3.json` (`977.7 KB`) | Active (`v3`, `v3-lite`, `/compare`) | `88.16%` (`0.88155`) | `0.28274` | `0.95098` | N/A (`median_best_iteration: 636`) |
| **`v3` (6-Model Hybrid)** | `convnext` + `densenet121` + `5×small_cnn` + `xgb_v3` + `v2_effv2s` + `v2_small_cnn` (`180.05 MB` / `171.71 MiB` total) | Active ONNX Opt-In (`backend default`) | `91.58%` (`0.91584`) | `0.20245` | `0.97546` | `96.81%` @ `83.92%` (`τ = 0.84`, FP `65` / FN `70`) |
| **`v3-lite` (4-Model Native)** | `convnext` (`55.77 MB`) + `densenet121` (`28.25 MB`) + `5×small_cnn` (`11.76 MB`) + `xgb_v3` (`96.75 MB` / `92.27 MiB` total) | **Active Production UI Default** | **`91.83%`** (`0.91833`) | `0.19976` | `0.97637` | **`97.29%`** @ `82.92%` (`τ = 0.87`, FP `64` / FN `67`) |
| **CROMA Stage A / B** | Sentinel-1 Foundation Model | Offline GPU Research (`train_v4_sar_fm_colab.py`) | `85.16%` / `89.59%` | `0.34854` / `0.34209` | `0.93043` / `0.96052` | Research backbone for `v4` |
| **`v4` (`v3-lite` + CROMA)** | `v3-lite` + CROMA Stage B (`wt 0.3906`) | **Offline GPU Benchmark Only** (not in Render ONNX) | **`92.14%`** | **`0.18899`** (`-0.01077`) | **`0.97833`** | Cuts Fold-3 overconfidence via per-fold temp scaling |

#### Stacked L2 Meta-Learner Parameters ([v3_config.json](../backend/models/v3_config.json) & [v2_config.json](../backend/models/v2_config.json))
- **Formula:** $z = b + \sum_i w_i \cdot (z_i / T_i)$ where `v2` base learners (`sar_effv2s_v2.onnx`, `sar_small_cnn_v2.onnx`) are first pre-scaled by their `v2_config.json` temperatures (`effv2s: 0.8143`, `small_cnn: 0.8317`) before entering the `v3` stack (`test_v3_stacking_math_v2_precalibration_and_gating`).
- **`v3-lite` Weights (`intercept = 0.103272`):** `convnext_tiny`: `0.526307`, `xgb_angle_free`: `0.313442`, `small_cnn_raw`: `0.187063`, `densenet121_crop45`: `0.138097` (uses same per-model temperatures as `v3`).
- **`v3` Weights (`intercept = 0.093491`):** `convnext_tiny` (`w=0.467994`, `T=0.91617`), `xgb_angle_free` (`w=0.275491`, `T=1.00281`), `v2_effv2s_lee` (`w=0.164207`, `T=1.08788`), `small_cnn_raw` (`w=0.120762`, `T=0.59359`), `densenet121_crop45` (`w=0.103434`, `T=0.79098`), `v2_small_cnn_lee` (`w=0.032987`, `T=1.04304`).
- **Why `v3-lite` is the UI Default:** Omitting `sar_effv2s_v2.onnx` (`80.94 MB`) and `sar_small_cnn_v2.onnx` (`2.35 MB`) removes `83.29 MB` (`~46%`) of disk/memory footprint and improves `fold_coarse` nested-CV accuracy from `91.58%` to **`91.83%`** (lowering LogLoss from `0.20245` to `0.19976`).

### Mondrian Split Conformal Uncertainty Sets ([conformal.py](../backend/conformal.py))
- **Finite-Sample Quantile Calibration (`fit_mondrian_conformal`):** Separately on iceberg ($c=1$, $n_1=753$) and ship ($c=0$, $n_0=851$) out-of-fold validation chips, computes nonconformity scores $s_i = 1 - p(c_i)$ and finite-sample quantile $\lceil (n_c + 1)(1 - \alpha_c) \rceil / n_c$ at asymmetric maritime safety levels **$\alpha_{\text{iceberg}} = 0.02$** (strict 98% target guarantee because missing an iceberg risks hull collision) and **$\alpha_{\text{ship}} = 0.05$** (95% guarantee).
- **Prediction Set Emission (`compute_conformal_prediction_set`):**
  - Include `Iceberg` if $(1 - p_{\text{ice}}) \le q_{\text{iceberg}}$ (`0.893077` for `v3-lite`, `0.892654` for `v3`).
  - Include `Ship` if $p_{\text{ice}} \le q_{\text{ship}}$ (`0.725122` for `v3-lite`, `0.717108` for `v3`).
  - Emits singleton `{Ship}` / `{Iceberg}` or ambiguous escalation `{Ship, Iceberg}` (`is_ambiguous = true`, triggering HITL verification).
- **Verified Empirical Coverage (`v3-lite` / `v3`):** Iceberg coverage **`98.14%`** (`0.98141`), Ship coverage **`95.18%`** (`0.95182`), Overall **`96.57%`** (`0.96571`), with **`86.47%` singletons** on `v3-lite` (`13.53%` ambiguous, avg set size `1.1353`) and **`85.29%` singletons** on `v3` (`14.71%` ambiguous, avg set size `1.1471`).

---

## 5. Native v3 Explainability Architecture

Previously, explainability relied on Keras Grad-CAM (`best_resnet_fusion.keras`, `tensorflow-cpu`), which explained only the legacy `v1` ResNet50 model and could not run on Render's `512 MB` container. SAR Vision replaced the frontend workflow with **Native v3 Explainability** ([explain_v3.py](../backend/explain_v3.py), [ExplainV3Panel.jsx](../frontend/src/components/ExplainV3Panel.jsx)), explaining the two highest-weighted production `v3-lite` / `v3` learners (`convnext_tiny` + `xgb_angle_free`) with zero TensorFlow or PyTorch dependencies.

### 1. Spatial Attribution — ONNX Eigen-CAM over ConvNeXt-Tiny (`ExplainV3Service`)
- **Single-Pass Multi-Output Extraction:** Reuses the already-loaded `sar_convnext_tiny_v3.onnx` session on `(1, 75, 75, 3)` float32 input to fetch both the classification logit and the pre-GAP spatial tensor at `EIGENCAM_DEFAULT_LAYER` (`/core/backbone/stages/stages.3/blocks/blocks.2/Add_output_0`, shape `(1, 768, 4, 4)`). Zero additional ONNX weights or gradient backward passes are required.
- **Framework-Free Rank-1 SVD & Polarity Guard (`compute_eigencam_from_spatial`):** Reshapes activations to `(768, 16)`, runs `np.linalg.svd(..., full_matrices=False)` to project onto the principal singular vector, aligns eigenvector sign against signed channel/RMS energy (explicitly tested in `test_eigencam_signed_negative_mean_polarity_and_stats` so negative-mean ConvNeXt blocks do not flip to zero), bilinearly upsamples `4×4 -> 75×75`, and normalizes to `[0.0, 1.0]`.
- **Zero-Dependency Pure-Python PNG Encoding (`encode_heatmap_overlay_png`):** Maps intensities across a 5-stop color LUT with alpha transparency and writes valid RGBA PNG scanlines via Python's built-in `zlib` + `struct` modules (no Pillow or Matplotlib required in production), emitting `overlay_png_base64` (`data:image/png;base64,...`), `active_focus_pct` (`% pixels >= 0.5`), `mean_activation_pct`, `peak_row`, `peak_col`, and `convnext_raw_logit`.

### 2. Tabular Attribution — Exact XGBoost TreeSHAP
- **Exact Additivity (`ExplainV3Service.compute_shap_xgb`):** Runs `booster.predict(dmatrix, pred_contribs=True)` against `xgb_baseline_v3.json` over the `58` angle-free descriptors from [feature_extraction.py](../backend/preprocessing/feature_extraction.py).
- **Guarantee & Payload:** Preserves exact TreeSHAP additivity (`sum(shap_values) + base_bias == raw_margin` verified to `1e-4` in `test_real_treeshap_and_eigencam_and_v3_lite_end_to_end`), returning `base_bias`, `raw_margin`, `top_positive` (`<= 8` features pushing toward Iceberg), and `top_negative` (`<= 8` features pushing toward Ship) rendered as diverging bars in [ExplainV3Panel.jsx](../frontend/src/components/ExplainV3Panel.jsx).
- **Invocation Modes:** Executed on demand via `POST /api/predict/explain-v3` (default tab in `/app`) or inline during classification when `include_explain=true`.

---

## 6. 512 MB RAM & 0.1 vCPU Systems Engineering

Running multi-model deep learning ensembles inside a single `0.1 vCPU / 512 MB RAM` Docker container ([Dockerfile](../backend/Dockerfile)) requires strict native allocator, threading, and session-lifecycle controls across [ort_utils.py](../backend/ort_utils.py), [inference_v3.py](../backend/inference_v3.py), [main.py](../backend/main.py), and [predict.py](../backend/routers/predict.py).

| Control / Env Var | Production Docker Value | Local / Non-Constrained Behavior | Code Reference | Purpose |
| :--- | :---: | :---: | :--- | :--- |
| **`LOW_MEMORY_MODE`** | `1` | `0` (unset default) | [ort_utils.py](../backend/ort_utils.py), [Dockerfile](../backend/Dockerfile) | Enables arena disabling, swaps sessions on legacy calls, startup prewarms **only** `v3-lite`. |
| **`ORT_INTRA_OP_THREADS`** | `1` | CPU count / ORT default | [ort_utils.py](../backend/ort_utils.py), [Dockerfile](../backend/Dockerfile) | Pairs with `inter_op_num_threads=1` & `ORT_SEQUENTIAL`; eliminates thread contention on `0.1 vCPU`. |
| **`OPENBLAS/OMP/MKL_NUM_THREADS`** | `1` | Unpinned | [main.py](../backend/main.py), [Dockerfile](../backend/Dockerfile) | Stops OpenMP/BLAS workers from spawning multi-MB per-thread heap arenas. |
| **`V3_PARALLEL_EXEC` / `WORKERS`** | `0` / `1` | `1` / multi-worker | [inference_v3.py](../backend/inference_v3.py), [Dockerfile](../backend/Dockerfile) | Serializes `v3` & `v3-lite` branch execution sequentially inside a single request. |
| **`MAX_CONCURRENT_INFERENCE`** | `1` | Configurable semaphore | [inference_v3.py](../backend/inference_v3.py), [Dockerfile](../backend/Dockerfile) | Bounds simultaneous requests via `_INFERENCE_SEMAPHORE = BoundedSemaphore(1)` to cap peak RSS. |
| **`V3_TTA_BATCH_SIZE`** | `1` | Higher batch sizes (`8` supported) | [ort_utils.py](../backend/ort_utils.py), [Dockerfile](../backend/Dockerfile) | `run_session_microbatched()` runs `(1, 75, 75, 3)` slices; matches batch `8` outputs within `1e-6`. |
| **`V3_LITE_TTA_VIEWS`** | **`1`** | `2` (if `LOW_MEMORY_MODE=1` & unset) or `8` local | [ort_utils.py](../backend/ort_utils.py), [Dockerfile](../backend/Dockerfile) | Cuts `v3-lite` ONNX invocations from 56 down to 7 total calls (1 `convnext`, 1 `densenet`, 5 `small_cnn` folds); full `v3` stays at 8 views. |
| **ORT Arena & Mem Pattern** | Disabled (`False`) | Enabled | [ort_utils.py](../backend/ort_utils.py) | `enable_cpu_mem_arena=False` & `enable_mem_pattern=False` prevent ORT from hoarding unused native heap slabs. |
| **`malloc_trim(0)` + `gc.collect()`** | Active on Linux | Python GC only on Windows | [ort_utils.py](../backend/ort_utils.py) | `release_memory()` calls Python GC + glibc `ctypes.CDLL("libc.so.6").malloc_trim(0)` to return freed ORT pages immediately to the OS. |

### Dynamic Session Swapping & Startup Prewarming
- **Startup Prewarming (`_prewarm_models()` in [main.py](../backend/main.py)):** Under `LOW_MEMORY_MODE=1`, startup prewarms **only** `v3-lite` (`SARClassifierV3.load(lite=True)`) followed by `release_memory()`, holding `96.75 MB` of weights plus XGBoost in RAM while skipping `sar_effv2s_v2.onnx` (`80.94 MB`), `sar_small_cnn_v2.onnx`, `sar_classifier.onnx` (`94.57 MB`), and Keras.
- **Mutually Exclusive Session Swap (`_MODEL_SWAP_LOCK`):** When a user invokes legacy `v1` `/api/predict/angle-sweep` (capped at `LOW_MEMORY_MAX_SWEEP_POINTS = 11` sequential `(1, 75, 75, 3)` steps) or `/api/predict/compare`, [predict.py](../backend/routers/predict.py) acquires `_MODEL_SWAP_LOCK`, unloads `v3`/`v2` ONNX sessions (`unload_sessions()`), executes `v1` ResNet50 (`sar_classifier.onnx`), and tears down `v1` (before running XGBoost on `/compare`) followed by `release_memory()` so heavy ONNX models never coexist simultaneously in RAM (`test_low_memory_angle_sweep_and_compare_swap_sequential`).

---

## 7. Backend Module Map, REST API Contract Matrix & SQLite Persistence

### Backend Module Map

| Module | Path | Responsibility |
| :--- | :--- | :--- |
| **App Bootstrap & Proxy** | [main.py](../backend/main.py) | FastAPI lifecycle, Windows BLAS guard, `_prewarm_models()`, `DynamicProxyHeadersMiddleware`, SlowAPI & CORS middleware, `/health` & `/api/health`. |
| **Prediction Router** | [routers/predict.py](../backend/routers/predict.py) | Primary classification, batch (`<=50`), `.npz`/`.json` upload (`<=2 MB`), model catalog, Explain v3, legacy `v1` sweep/compare, history/HITL/CSV routes, and legacy Grad-CAM `503`. |
| **Samples Router** | [routers/samples.py](../backend/routers/samples.py) | Catalog metadata (9 curated Sentinel-1 targets), on-disk `.npz` loader from `local_data/sample_chips`, `samples_available` probe. |
| **Scene CFAR Router** | [routers/scene.py](../backend/routers/scene.py) | **Backend-only API:** Multi-target SAR scene ingestion (`.npz`, `.json`, GeoTIFF `<=50 MB`) and CFAR detection orchestration. |
| **v3 / v3-lite Engine** | [inference_v3.py](../backend/inference_v3.py) | Double-checked lazy loader for 6 (`v3`) or 4 (`v3-lite`) learners, L2 meta-learner stacking, TTA micro-batching, `_INFERENCE_SEMAPHORE`. |
| **Native Explainability** | [explain_v3.py](../backend/explain_v3.py) | ConvNeXt-Tiny ONNX Eigen-CAM (Rank-1 SVD + `zlib` PNG overlay) + exact XGBoost TreeSHAP `pred_contribs`. |
| **Conformal Calibrator** | [conformal.py](../backend/conformal.py) | Mondrian finite-sample quantile fit (`fit_mondrian_conformal`) & prediction set computation (`compute_conformal_prediction_set`). |
| **Memory & ORT Controls** | [ort_utils.py](../backend/ort_utils.py) | Low-memory ORT session options (`enable_cpu_mem_arena=False`), micro-batched runner, `_MODEL_SWAP_LOCK`, Linux `malloc_trim(0)`. |
| **Server Cache** | [inference_cache.py](../backend/inference_cache.py) | Thread-safe `32`-entry `OrderedDict` LRU cache with SHA-256 keying and `TESTING=1` bypass guard. |
| **Legacy v2 / v1 / XGB** | [inference_v2.py](../backend/inference_v2.py), [inference.py](../backend/inference.py), [xgb_inference.py](../backend/xgb_inference.py) | `v2` Lee ensemble loader, `v1` ResNet50 ONNX (`sar_classifier.onnx`) + angle sweep, `xgb_baseline_v3.json` margin predictor ([xgboost_service.py](../backend/xgboost_service.py) alias). |
| **Legacy Grad-CAM** | [gradcam.py](../backend/gradcam.py) | **Backend-only legacy:** Lazy TensorFlow Keras `best_resnet_fusion.keras` Grad-CAM loader (disabled in slim prod image). |
| **Signal Preprocessing** | [sar_preprocessing.py](../backend/preprocessing/sar_preprocessing.py), [preprocessing_v2.py](../backend/preprocessing/preprocessing_v2.py), [feature_extraction.py](../backend/preprocessing/feature_extraction.py), [radar_telemetry.py](../backend/preprocessing/radar_telemetry.py), [cfar_prescreener.py](../backend/preprocessing/cfar_prescreener.py) | Isolated `v1` (`5×5` Lee) & `v2` (`7×7` Lee) image builders, 58 angle-free descriptors, linear-power TCR/ENL telemetry, CA-CFAR + coastal mask + sidelobe suppression. |
| **Validation, DB, Limits & Logs** | [schemas.py](../backend/schemas.py), [history.py](../backend/history.py), [limiter.py](../backend/limiter.py), [logging_config.py](../backend/logging_config.py) | Pydantic v2 finite/shape validators (`CHIP_LENGTH=5625`), SQLite persistence + HITL migration + CSV neutralization, SlowAPI limiter, sanitized stdout logging. |

### REST API Contract Matrix

| Endpoint | Method | Active / Legacy Status | Key Guards & Behavior |
| :--- | :---: | :--- | :--- |
| `/health`, `/api/health` | `GET` | **Active Production** | Reports `status`, `default_model`, `v3_available`, `samples_available`, `models_loaded`. Excluded from slow cold-start retry backoff via `4s` OOM probe. |
| `/api/models` | `GET` | **Active Production** | Exposes available model configs (`v3`, `v3_lite`, `v2`, `v1`), meta-learner weights, `review_threshold`, `conformal` quantiles, and `samples_available`. |
| `/api/predict` | `POST` | **Active Production** | Query `?model=v1\|v2\|v3\|v3-lite&include_explain=bool`. SlowAPI rate-limited, Server LRU cached (`32`), returns `PredictionOutput` + `conformal` + `telemetry` + `prediction_id`. |
| `/api/predict/explain-v3` | `POST` | **Active Production** | Computes ONNX ConvNeXt Eigen-CAM (`overlay_png_base64`, `active_focus_pct`) + exact XGBoost TreeSHAP (`raw_margin`, top `<=8` positive/negative features). Server cached. |
| `/api/predict/batch` | `POST` | **Active Production** | SlowAPI `5/minute`, hard cap **`50` chips** (`BatchChipInput`), shared `?model=` resolution, per-chip conformal/telemetry & SQLite logging. |
| `/api/predict/upload` | `POST` | **Active Production** | Multipart `.json` or `.npz` upload, max **`2 MB`** (`413` if exceeded), offloaded to threadpool, `safe_log_filename` sanitized logging, `np.load` with pickle disabled. |
| `/api/predict/angle-sweep` | `POST` | **Active (`v1` Legacy Tab)** | Evaluates `v1` ResNet50 across `30.0°–46.0°` (default `9` steps, capped at `11` under `LOW_MEMORY_MODE=1`). Uses `_MODEL_SWAP_LOCK`; Server cached. |
| `/api/predict/compare` | `POST` | **Active (`v1` Legacy Tab)** | SlowAPI `10/minute`. Requires `inc_angle`. Swaps/unloads `v1` ResNet50 before running 58-feature XGBoost baseline + consensus + texture highlights. Server cached. |
| `/api/history` | `GET` | **Active Production** | Gated by `HISTORY_ENABLED`; newest-first SQLite audit rows (`limit <= 200`). Returns `404` when disabled. |
| `/api/history/{id}/review` | `PATCH` | **Active Production (HITL)** | Persists operator `analyst_label` (`Ship` / `Iceberg`), optional `analyst_notes`, and UTC `reviewed_at` timestamp (`404` if ID absent). |
| `/api/history/export` | `GET` | **Active Production** | `?format=csv` downloads formula-neutralized audit log (`_safe_csv_cell`) including `ground_truth_binary` and `is_override` columns. |
| `/api/samples`, `/api/samples/{id}` | `GET` | **Active Production** | Serves 9 benchmark catalog definitions and raw chip arrays from `local_data/sample_chips/*.npz` (`404` when unmounted on serverless hosts). |
| `/api/predict/gradcam` | `POST` | **Backend-Only Legacy** | SlowAPI `10/minute`. Returns HTTP **`503`** advising `/api/predict/explain-v3` in slim production container (Grad-CAM UI tab removed). |
| `/api/scene/ingest`, `/api/scene/detect` | `POST` | **Backend-Only API** | Accepts `.npz`/`.json`/GeoTIFF scenes (`<=50 MB`, `[75, 4000]` px/axis) for CA-CFAR + coastal masking + sidelobe suppression (`/scene` UI route removed). |

### SQLite Audit Database Schema & HITL Flow ([history.py](../backend/history.py))
- **`predictions` table:** Stores `id` (PK autoincrement), `timestamp` (UTC ISO), `predicted_class`, `probability_iceberg`, `confidence`, `inc_angle`, `model_used` (`ensemble_v3_lite`, `ensemble_v3`, `ensemble_v2`, `resnet50`), `source`, and HITL columns added via safe idempotent `ALTER TABLE` startup migration (`analyst_label`, `analyst_notes`, `reviewed_at`).
- **Concurrency & Formula Safety:** Serialized per-write via `_db_lock` (`PREDICTIONS_DB_PATH` configurable; pytest swaps cleanly into `tmp_path`). On `GET /api/history/export?format=csv`, `_safe_csv_cell()` neutralizes CSV/spreadsheet formula injection by prefixing any string starting with `=`, `+`, `-`, `@`, `\t`, or `\r` with `'`. *(Note: Batch summary export in [BatchPage.jsx](../frontend/src/pages/BatchPage.jsx) builds a separate client-side CSV of in-memory batch predictions, whereas "Export Audit CSV" fetches `/api/history/export?format=csv`.)*

---

## 8. Frontend, Security & Verification Architecture

### Active SPA Routes & Component Architecture ([App.jsx](../frontend/src/App.jsx), [ChipContext.jsx](../frontend/src/context/ChipContext.jsx))
All pages render inside [Layout.jsx](../frontend/src/components/Layout.jsx), backed by a global `ChipProvider`, `Ctrl+K` [CommandPalette.jsx](../frontend/src/components/CommandPalette.jsx), and slide-over [HistoryDrawer.jsx](../frontend/src/components/HistoryDrawer.jsx):

| Route | Component | Active Capabilities |
| :--- | :--- | :--- |
| **`/`** | [LandingPage.jsx](../frontend/src/pages/LandingPage.jsx) | System overview, radar signature primer, navigation to workstation routes. |
| **`/app`** | [AnalysisPage.jsx](../frontend/src/pages/AnalysisPage.jsx) | Dual-pol [ChipCanvas.jsx](../frontend/src/components/ChipCanvas.jsx) (`composite`, `hh`, `hv`, `ratio`, zoom/pan, `10 m/px` ruler), [Dropzone.jsx](../frontend/src/components/Dropzone.jsx) (client-side `.npy`/`.json` upload; backend `POST /api/predict/upload` also supports `.npz`/`.json`), [DatasetSelector.jsx](../frontend/src/components/DatasetSelector.jsx), [ResultsPanel.jsx](../frontend/src/components/ResultsPanel.jsx) (Confidence gate, Mondrian conformal set badge, quick HITL Confirm/Override, per-model vote breakdown), [ExecutiveReportModal.jsx](../frontend/src/components/ExecutiveReportModal.jsx), and 4 diagnostic tabs: **`Native v3 Explainability` (`explain_v3` default)**, **`Angle sweep` (`v1`)**, **`Compare models` (`v1`)**, and **`Radar Telemetry`**. Legacy `?tab=gradcam` URLs safely normalize to `explain_v3`. |
| **`/batch`** | [BatchPage.jsx](../frontend/src/pages/BatchPage.jsx) | Multi-file `.json` batch evaluator (up to 50 chips), model selector (`v3-lite` default), review-threshold triage filter, client Batch CSV & server Audit CSV export, one-click inspect into `/app`. |
| **`/analytics`** | [AnalyticsPage.jsx](../frontend/src/pages/AnalyticsPage.jsx) | Lazy Recharts charts over `/api/history` audit records, interactive **`v3` Risk-Coverage Frontier (`V3_RISK_COVERAGE_FRONTIER`)** over `N=1,604` OOF predictions, and [BenchmarkTable.jsx](../frontend/src/components/BenchmarkTable.jsx). |
| **`/about`** | [AboutPage.jsx](../frontend/src/pages/AboutPage.jsx) | Architecture & methodology documentation aligned with `v3-lite` / `v3`, Eigen-CAM + TreeSHAP, and offline `v4 (CROMA)` comparison. |
| **`/privacy`** | [PrivacyPage.jsx](../frontend/src/pages/PrivacyPage.jsx) | Ephemeral telemetry disclosure, IP/header handling, data retention summary. |
| **`/scene`** | Legacy Redirect | `<Navigate to="/app" replace />` (`ScenePage.jsx` removed cleanly from frontend navigation and Command Palette). |
| **`/compare`**, **`/angle`** | Legacy Redirects | `<Navigate to="/app?tab=compare" replace />` and `<Navigate to="/app?tab=sweep" replace />` (`App.jsx` deep-link redirects). |
| **`*`** | [NotFoundPage.jsx](../frontend/src/pages/NotFoundPage.jsx) | Fallback 404 route. |

### Vite Production Bundle Breakdown & Code Splitting ([vite.config.js](../frontend/vite.config.js))
Verified directly via `npm --prefix frontend run build` (`vite v6.4.3`, **`1,106` modules transformed**, built in `44.24s`):

| Chunk Asset | Raw Size | Gzip Size | Purpose / Loading Behavior |
| :--- | :---: | :---: | :--- |
| `vendor-charts-*.js` | `444.60 kB` | `117.59 kB` | Recharts (`AnalyticsPage` + deferred `AngleSensitivityChart` tab on `/app`); never blocks initial landing paint. |
| `vendor-react-*.js` | `183.06 kB` | `60.24 kB` | `react`, `react-dom`, `react-router-dom` runtime chunk. |
| `AnalysisPage-*.js` | `153.55 kB` | `39.78 kB` | Single-chip ATR workstation route chunk. |
| `vendor-motion-*.js` | `135.42 kB` | `44.58 kB` | `framer-motion` animations (`useReducedMotion()` respected across components). |
| `index-*.js` / `index-*.css` | `85.47 kB` / `73.47 kB` | `26.23 kB` / `29.20 kB` | Core shell (`App`, `Layout`, `ChipContext`, `api.js`, `CommandPalette`) + Tailwind CSS utilities. |
| Other Lazy Route Chunks | `0.95 kB` – `22.31 kB` | `0.50 kB` – `5.76 kB` | `AnalyticsPage` (`22.31 kB`), `BatchPage` (`19.36 kB`), `AboutPage` (`18.26 kB`), `BenchmarkTable` (`4.22 kB`), `PrivacyPage` (`3.78 kB`), `NotFoundPage` (`0.95 kB`). |

### Graceful Sample Fallback ([syntheticChips.js](../frontend/src/data/syntheticChips.js), [api.js](../frontend/src/api.js))
Because competition `.npz` sample files (`local_data/sample_chips`) are excluded from git/Docker images (`samples_available: false`), `checkHealth()` (`/health`) and `fetchModels()` (`/api/models`) populate `cachedSamplesAvailable` so `loadSampleChip()` short-circuits directly to deterministic client-side `generateSyntheticSampleChip()` generation without triggering `/api/samples/*` `404` network requests. As a secondary fallback before `/health` finishes, `sampleDiscoveryPromise` + `fetchJsonChipOrNull()` (`res.ok && isJsonResponse()`) coalesce probing and guard against HTTP `404` or SPA HTML rewrites before falling back cleanly to `generateSyntheticSampleChip()`.

### Security Architecture Summary
- **Input & Serialization Hygiene:** Finite numeric enforcement (`NaN`/`Inf` -> `422` JSON / `400` upload), array length `5,625` validation, upload size caps (`2 MB` `/predict/upload`, `50 MB` `/scene/ingest`), `safe_log_filename()` regex sanitization ([logging_config.py](../backend/logging_config.py)), default `allow_pickle=False` on `np.load`.
- **SQL & CSV Protection:** Parameterized SQLite queries exclusively (`test_sql_injection_attempt_history_safe`), server CSV formula-injection neutralization (`'=` prefixing in [history.py](../backend/history.py)), CORS allowlist (`ALLOWED_ORIGINS`), proxy-aware SlowAPI rate limits, and Vercel OWASP headers ([vercel.json](../frontend/vercel.json)).

### Verification Baseline (Live Observed Suite Results)

| Verification Command | Scope | Live Observed Result |
| :--- | :--- | :--- |
| **`TESTING=1 .venv/Scripts/pytest.exe backend/tests -q --tb=short`** | Full backend unit, contract, adversarial, conformal, explainability, HITL, cache, low-memory swap & scene suites | **`155 passed, 0 failed, 0 skipped`** (`216.82s`): [test_predict.py](../backend/tests/test_predict.py) (`60`), [test_scene_ingest.py](../backend/tests/test_scene_ingest.py) (`31`), [test_adversarial_inputs.py](../backend/tests/test_adversarial_inputs.py) (`25`), [test_predict_v3.py](../backend/tests/test_predict_v3.py) (`23`), [test_predict_v2.py](../backend/tests/test_predict_v2.py) (`10`), [test_samples.py](../backend/tests/test_samples.py) (`6`). |
| **`npm --prefix frontend run build`** | Full frontend JSX compilation, Rollup chunking & CSS tree-shaking | **Passed cleanly** (`vite v6.4.3`, **`1,106` modules transformed**, `44.24s`). |
