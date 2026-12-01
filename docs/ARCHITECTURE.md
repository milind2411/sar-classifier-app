# System Architecture — SAR Vision (`sar-classifier-app`)

> **Document Scope:** Verified runtime, ML, backend, frontend, and production systems architecture reflecting the current codebase (`docs/ARCHITECTURE.md`). Relative source links resolve from `docs/` to repository files; removed UI features (`Grad-CAM` panel, `Scene ATR` `/scene` UI) are explicitly distinguished from backend endpoints retained for local diagnostics and regression test coverage.

---

## 1. Executive Overview & Design Constraints

**SAR Vision** is a full-stack maritime Automated Target Recognition (ATR) system that classifies Sentinel-1 C-band (`5.405 GHz`) Interferometric Wide (`IW`) dual-polarization (`HH` + `HV`, `75 × 75 px` at `10 m/px`) radar chips as **Surface Vessel (`ship`)** or **Glacial Iceberg (`iceberg`)**.

The architecture solves four compounding engineering and scientific challenges under strict **\$0 free-tier cloud constraints**:

1. **Eliminating Orbit / Incidence-Angle Leakage:** On the Statoil/C-CORE dataset (`N = 1,604`), acquisition look angles (`30°–46°`) correlate spuriously with class labels across satellite passes. Primary serving engines (`v3-lite`, `v3`, `v2`) ignore `inc_angle` across preprocessing, ONNX CNN graphs, and `58` tabular features, and are validated using strictly angle-grouped 5-fold `fold_coarse` nested cross-validation. Legacy ResNet50 (`v1`) is preserved only for controlled angle-sensitivity diagnostics (`/app?tab=sweep`) and model comparison (`/app?tab=compare`).
2. **Asymmetric Maritime Risk Calibration:** False negatives on icebergs pose far greater collision risk than false positives on vessels. Calibration pairs L2 logistic logit stacking with **class-conditional Mondrian split conformal prediction** (`alpha_iceberg = 0.02`, `alpha_ship = 0.05`) and selective confidence review gates (`0.87` for `v3-lite`, `0.84` for `v3`), escalating borderline contacts as `{Ship, Iceberg}` for Human-in-the-Loop (`HITL`) review.
3. **Zero-TensorFlow Dual Explainability:** Production Docker containers (`backend/requirements-prod.txt`) exclude TensorFlow and Matplotlib entirely. Spatial and physical explainability execute natively on CPU via ConvNeXt-Tiny **Rank-1 SVD Eigen-CAM** (`onnxruntime` + `numpy` + `scipy` + `zlib` PNG encoder) and exact **TreeSHAP** (`xgboost` `pred_contribs=True`).
4. **Render `0.1 vCPU / 512 MB RAM` + Privacy-Browser Delivery:** Dynamic ONNX session swapping with `LOW_MEMORY_MODE=1`, ONNX Runtime arena disabling, `glibc` `malloc_trim(0)`, canonical single-view `V3_LITE_TTA_VIEWS=1` slicing, two-tier bounded LRU caching (`32` server / `48` client entries), route code-splitting (`85.47 kB` entry JS), and same-origin Vercel edge rewrites keep cold traffic fast, private, and immune to `502` OOM worker crashes.

---

## 2. High-Level Deployment & Cloud Topology

```mermaid
flowchart LR
    U["Browser SPA\nReact 18 + Vite · 85.47 kB Entry\n48-Entry Map LRU · Self-Hosted Fonts"] -->|Same-Origin HTTPS| V["Vercel Edge Network\nfrontend/vercel.json\n/api/* & /health Rewrites · OWASP Headers"]
    V -->|HTTPS Proxy| R["Render Docker Container\nFastAPI + Uvicorn · 0.1 vCPU / 512 MB RAM\nLOW_MEMORY_MODE=1 · Swap Lock + malloc_trim"]
    R <-->|SHA-256 Lookup| C["Server Inference Cache\n32-Entry OrderedDict LRU\nDisabled under TESTING=1"]
    R -->|ONNX + XGBoost| M["Serving Stack\nv3-lite / v3 / v2 / v1 ONNX\nxgb_baseline_v3.json + Conformal"]
    R -->|Audit Metadata & HITL| DB[("SQLite Database\nbackend/data/predictions.db\nHISTORY_ENABLED Toggle")]
    UR["UptimeRobot\n5-min GET /health Probe"] -->|Keep-Alive| R
```

### Deployment Topology Notes
- **Vercel Static + Same-Origin Proxy ([`frontend/vercel.json`](../frontend/vercel.json)):** Serves Vite production assets globally with `1`-year `immutable` caching under `/assets/(.*)` and proxies `/health` and `/api/:path*` to Render (`https://sar-classifier-app.onrender.com`), avoiding browser cross-origin preflights and strict tracker/shield blocks.
- **Render Container ([`backend/Dockerfile`](../backend/Dockerfile)):** Runs `python:3.11.11-slim` with `libgomp1` as non-root `appuser` executing `uvicorn main:app` bounded strictly to `1` thread per BLAS/OpenMP/ORT pool and `1` concurrent heavy inference at a time.
- **Keep-Alive & Local Docker Compose ([`docker-compose.yml`](../docker-compose.yml)):** UptimeRobot polls `/health` every `5` minutes to reduce Render free-tier spin-down; locally or on VMs, [`docker-compose.yml`](../docker-compose.yml) wires an internal Nginx reverse proxy (`frontend/nginx.conf`, `52m` body limit) to FastAPI over a private bridge network (`sar-net`) with persistent `sar-db-data` volume mounting.

---

## 3. End-to-End Request Lifecycle & Two-Tier Caching

```mermaid
sequenceDiagram
    participant UI as Workspace UI
    participant API as Client api.js
    participant Edge as Vercel Proxy
    participant Router as FastAPI Router
    participant Cache as Server LRU Cache
    participant Engine as ONNX + XGB Engine
    participant DB as SQLite history.py

    UI->>API: predict(band_1, band_2, inc_angle, model)
    alt Client LRU hit and not bypassCache
        API-->>UI: Return cloned payload (FROM_CACHE_SYM, 0 ms)
    else Client miss or bypassCache=true
        API->>Edge: POST /api/predict?model=v3-lite
        Edge->>Router: Rewrite to FastAPI /api/predict
        Router->>Router: Pydantic ChipInput check (5625 finite floats)
        Router->>Cache: get_cached_inference(SHA-256 key)
        alt Backend LRU hit and TESTING!=1
            Cache-->>Router: Cached fields + telemetry
        else Backend LRU miss
            Router->>Engine: Acquire _MODEL_SWAP_LOCK + Semaphore
            Engine->>Engine: Unload competing sessions if LOW_MEMORY_MODE=1
            Engine->>Engine: Preprocess + ONNX/XGB inference + Conformal Set
            Engine->>Router: Prediction dict + RadarQualityTelemetry
            Router->>Cache: set_cached_inference(key, payload)
        end
        Router->>DB: log_prediction() outside cache wrapper
        DB-->>Router: Assigned prediction_id (or None)
        Router-->>API: HTTP 200 PredictionOutput JSON
        API->>API: Insert into 48-entry Map LRU
        API-->>UI: Fresh response payload
    end
```

### Key Caching & Consistency Properties
- **Zero Drift Across Cache Keys:**
  - **Client ([`frontend/src/api.js`](../frontend/src/api.js)):** `computeChipPayloadHash()` mixes all `5,625` IEEE-754 float64 bit-pairs of `band_1` and `band_2` across two 32-bit FNV-style lanes alongside `(endpoint, model, normalizeAngleKey(inc_angle))`. Cached entries return deep clones tagged with a non-enumerable `FROM_CACHE_SYM` symbol (`isFromCacheResponse()`), while manual `Refresh` / `Retry` actions pass `{ bypassCache: true }`.
  - **Server ([`backend/inference_cache.py`](../backend/inference_cache.py)):** Computes a `SHA-256` digest over `(endpoint, model, round(inc_angle, 4), float64_bytes(band_1), float64_bytes(band_2), optional extra)` inside a `threading.Lock()`-guarded `OrderedDict` (`maxsize=32`). Disabled automatically when `TESTING=1`.
- **Audit Integrity Outside the Cache:** `_classify_and_telemetry_cached()` caches only pure model outputs (`fields`, `model_used`, `telemetry`), leaving `log_prediction()` in [`backend/routers/predict.py`](../backend/routers/predict.py) outside the cache boundary so every request receives a unique SQLite `prediction_id` (when `HISTORY_ENABLED=true`) for HITL tracking.

---

## 4. ML, SAR Signal Processing & Conformal Pipeline

```mermaid
flowchart TD
    Raw["Raw Dual-Pol SAR Chip\nband_1 (HH dB) + band_2 (HV dB), 75x75"] --> Tel["Radar Telemetry\nbackend/preprocessing/radar_telemetry.py\nLinear Power 10^(dB/10) + 5x5 Lee -> TCR, ENL, Speckle %"]
    Raw --> CompRaw["Raw Mean Composite\n[HH, HV, 0.5*(HH+HV)]"]
    Raw --> CompHyb["Hybrid Power Composite\n[HH, HV, log1p(100*(P_HH+P_HV))]"]
    Raw --> Lee5["5x5 Adaptive Lee + Raw Stats\nbackend/preprocessing/feature_extraction.py"]
    Raw --> Lee7["7x7 Adaptive Lee Filter\nbackend/preprocessing/preprocessing_v2.py"]

    CompRaw --> SCNN["small_cnn_raw (5-fold ONNX bag)"]
    CompRaw --> CNX["convnext_tiny (ONNX + CAM output)"]
    CompHyb --> DN["densenet121_crop45 (ONNX)"]
    Lee5 --> XGB["58 Angle-Free Features -> xgb_baseline_v3.json"]
    Lee7 -.->|v3 / v2 only| V2CNN["v2_effv2s_lee + v2_small_cnn_lee"]

    SCNN --> TTA["D4 View Slicing\n1 view (Render v3-lite) / 8 views (local & v3)"]
    CNX --> TTA
    DN --> TTA
    V2CNN -.-> Temp["Per-Model Temperature Scaling\ncal_logit_i = raw_logit_i / T_i"]
    TTA --> Temp
    XGB --> Temp

    Temp --> Stack["Level-2 L2 Logistic Stacker\nz = b + sum(w_i * cal_logit_i) -> p = sigmoid(z)"]
    Stack --> Conf["Mondrian Split Conformal Gate\nbackend/conformal.py\nCheck s_ice <= q_ice and s_ship <= q_ship"]
    Conf --> Out["Final Triage Decision\n{Ship}, {Iceberg}, {Ship, Iceberg} Escalate\n+ confidence < review_threshold gate"]
```

### A. SAR Preprocessing & Radar Telemetry (`backend/preprocessing/`)
1. **Adaptive Lee Filtering ([`sar_preprocessing.py`](../backend/preprocessing/sar_preprocessing.py) & [`preprocessing_v2.py`](../backend/preprocessing/preprocessing_v2.py)):**
   - Computes local mean $\mu$ and local variance $\sigma_{\text{loc}}^2$ via `scipy.ndimage.uniform_filter` against global band variance $\sigma_{\text{noise}}^2 = \text{Var}(\text{img})$, preserving sharp metallic corner reflectors ($W \to 1$) while smoothing homogeneous sea clutter ($W \to 0$).
   - **Deliberate train-serve isolation:** `v1` and tabular feature extraction use a **`5×5` kernel** (`eps = 1e-6`, `v1` adds per-sample min-max `[0, 1]` normalization + `inc_angle`), whereas `v2`/`v3` legacy branches use a **`7×7` kernel** (`eps = 1e-8`, dataset standardization & resize to `128 px` baked directly inside the exported ONNX graphs).
2. **Radar Quality Telemetry ([`radar_telemetry.py`](../backend/preprocessing/radar_telemetry.py)):**
   - Operates in linear power ($P = 10^{\text{dB}/10}$), comparing the centered `15×15` target core against the surrounding ocean clutter annulus (masking out the central `25×25` box).
   - Emits `target_to_clutter_ratio_db` (`>= 6.0 dB` -> `"High Contrast Target"`, else `"Low Contrast / High Clutter"`), `speckle_reduction_pct`, `enl_filtered` ($\mu^2 / \sigma^2$), `cross_pol_delta_db` (mean `HH_lee - HV_lee`), and `dynamic_range_db`.
3. **58 Angle-Free Physical Descriptors ([`feature_extraction.py`](../backend/preprocessing/feature_extraction.py)):**
   - **24 GLCM Haralick features:** Orientation-averaged (`0°`, `45°`, `90°`, `135°`) `contrast`, `homogeneity`, `energy`, and `correlation` at integer offsets `d ∈ {1, 2}` over `(1, 99)` percentile `16`-level quantized `5×5` Lee channels (`hh`, `hv`, `diff`), implemented in vectorized NumPy (`np.bincount`) without `scikit-image`.
   - **24 first-order clutter moments:** `mean`, `std`, `max`, `min`, `skew`, `kurt`, `peak_to_mean`, `center_delta` across `hh`, `hv`, and `diff`.
   - **10 raw-dB morphology & radiometry features:** Connected-component binary segmentation above `mean(clutter) + 3*std(clutter)` within the `25×25` core (`morph_area`, `morph_eccentricity`, `morph_axis_ratio`, `morph_solidity` via an exact in-memory Andrew's monotone-chain 2D convex hull avoiding SciPy temp files) plus `raw_pbr_hh`, `raw_pbr_hv`, `raw_tcr_db`, `center_log_lin_power`, `lee7_atten_hh_db`, and `raw_pol_peak_diff`.

### B. Model Zoo, L2 Logit Stacking & Verified Nested-CV Benchmarks (`backend/models/v3_config.json`)

Evaluated under strictly incidence-angle-grouped 5-fold `fold_coarse` nested cross-validation (`N = 1,604`: `753` icebergs, `851` ships; zero separate held-out external test set):

| Model / Tier | Composition & Artifacts | Logit Stack Weight (`w_i`) | Temp (`T_i`) | Accuracy | LogLoss | ROC-AUC | Review Gate & Selective Yield |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`v3-lite`** *(UI Default)* | 4 native branches (`b = +0.103272`) | `convnext_tiny: 0.526307`<br>`xgb_angle_free: 0.313442`<br>`small_cnn_raw: 0.187063`<br>`densenet121_crop45: 0.138097` | `0.91617`<br>`1.00281`<br>`0.59359`<br>`0.79098` | **`91.83%`** (`0.91833`) | **`0.19976`** | **`0.97637`** | `0.87` gate -> **`97.29%`** sel. acc @ `82.92%` cov (`64` FP, `67` FN full cohort) |
| **`v3`** *(Full 6-Model)* | 4 native + 2 `v2` Lee ONNX (`b = +0.093491`) | Native `0.467994 / 0.275491 / 0.120762 / 0.103434`<br>+ `v2_effv2s_lee: 0.164207`<br>+ `v2_small_cnn_lee: 0.032987` | Same native<br>+ `1.08788`<br>+ `1.04304` | `91.58%` (`0.91584`) | `0.20245` | `0.97546` | `0.84` gate -> **`96.81%`** sel. acc @ `83.92%` cov (`65` FP, `70` FN full cohort) |
| **`v2`** | `sar_effv2s_v2.onnx` (`77.2 MiB`), `sar_small_cnn_v2.onnx` (`2.24 MiB`) | Equal logit average | `effv2s: 0.8143`<br>`small_cnn: 0.8317` | `—` | `—` | `—` | `0.825` median CV threshold targeting `97%` accepted accuracy |
| **`xgb_baseline_v3`** | `xgb_baseline_v3.json` (`0.93 MiB`, `58` features, `636` median trees) | L1 member + `/compare` | `1.00281` (v3 stack) | `88.16%` (`0.88155`) | `0.28274` | `0.95098` | Direct `0.50` when standalone |
| **`v1`** *(Diagnostic)* | `sar_classifier.onnx` (`90.2 MiB`, ResNet50 + angle MLP) | `—` | `—` | `—` | `—` | `—` | Direct `0.50`; requires `inc_angle` in `[15, 60]` |
| **`v4 (CROMA)`** *(Offline GPU)* | `v3-lite` + Rank-8 LoRA CROMA SSL (`Stage B: 89.59%`) | Mean CROMA weight `0.3906` | Per-fold calibrated | **`92.14%`** *(offline)* | **`0.18899`** (`-0.01077`) | **`0.97833`** | Excluded from Render CPU container |

### C. Mondrian Class-Conditional Conformal Prediction ([`backend/conformal.py`](../backend/conformal.py))
- Separates out-of-fold calibration residuals by ground-truth class: $s_{\text{ice}} = 1 - p_{\text{ice}}$ for true icebergs (`n_iceberg = 753`) and $s_{\text{ship}} = p_{\text{ice}}$ for true ships (`n_ship = 851`).
- Computes finite-sample quantile $\lceil(n_c + 1)(1 - \alpha_c)\rceil / n_c$ with asymmetric error budgets (`alpha_iceberg = 0.02`, `alpha_ship = 0.05`):
  - **`v3-lite`:** `q_iceberg = 0.893077`, `q_ship = 0.725122` -> **`98.141%`** empirical iceberg coverage, **`95.182%`** ship coverage, **`96.571%`** overall coverage, **`86.471%`** singleton rate (`13.529%` ambiguous `{Ship, Iceberg}`, `avg_set_size = 1.1353`).
  - **`v3`:** `q_iceberg = 0.892654`, `q_ship = 0.717108` -> same class empirical coverage, **`85.287%`** singleton rate (`avg_set_size = 1.1471`).
- Runtime decision rule in `compute_conformal_prediction_set(p)`: include `"Ship"` iff $p \le q_{\text{ship}}$ and include `"Iceberg"` iff $(1 - p) \le q_{\text{iceberg}}$, marking `is_ambiguous = (len(prediction_set) != 1)`.

---

## 5. Native v3 Explainability Architecture (`backend/explain_v3.py`)

Replaces heavy TensorFlow gradient graphs cleanly on CPU via `POST /api/predict/explain-v3`:

1. **Spatial Attribution — ConvNeXt-Tiny Rank-1 SVD Eigen-CAM (`compute_eigencam_convnext`):**
   - Inspects `sar_convnext_tiny_v3.onnx` (`53.2 MiB`), which exposes two ONNX outputs (patched via [`backend/scripts/add_convnext_cam_output.py`](../backend/scripts/add_convnext_cam_output.py)): raw classification logit plus pre-GAP spatial activations (`/core/backbone/stages/stages.3/blocks/blocks.2/Add_output_0`, shape `(1, 768, 4, 4)`).
   - Executes a single canonical forward pass (`build_raw_mean_composite`, `batch_size=1`) inside `_MODEL_SWAP_LOCK` (unloading `v1` first when `LOW_MEMORY_MODE=1`).
   - Centers all `768` channels across the `16` spatial cells, computes thin SVD (`np.linalg.svd(..., full_matrices=False)`), projects onto $s_0 v_0^T$, aligns eigenvector polarity against centered pixel $L_2$ activation energy (preventing sign flips from negative GELU/residual activations), applies ReLU + max-normalization, bilinearly upsamples `4×4 -> 75×75` (`scipy.ndimage.zoom(..., order=1)`), computes `active_focus_pct` (`mean(heatmap >= 0.5) * 100`) and `mean_activation_pct`, and encodes an RGBA thermal overlay PNG in pure Python (`struct` + `zlib`) returned as `overlay_png_base64`.
2. **Physical Feature Attribution — Exact XGBoost TreeSHAP (`compute_shap_xgb`):**
   - Evaluates the `58` angle-free physical features through `xgb.Booster.predict(dmatrix, pred_contribs=True)` (`< 5 ms` CPU).
   - Verifies exact log-odds additivity (`base_bias + sum(shap_values) == raw_margin`, `shap_probability = sigmoid(raw_margin)`) and returns top `8` positive (Iceberg-pushing), negative (Ship-pushing), and highest-magnitude features for diverging log-odds bars in [`ExplainV3Panel.jsx`](../frontend/src/components/ExplainV3Panel.jsx).

---

## 6. 512 MB RAM Production Systems Engineering

| Parameter / Mechanism | Default (`LOW_MEMORY_MODE=0`) | Render Prod (`Dockerfile`: `LOW_MEMORY_MODE=1`) | Effect & Source Module |
| :--- | :---: | :---: | :--- |
| `LOW_MEMORY_MODE` | `0` | **`1`** | Enables strict single-engine residency, ORT arena disabling, and `malloc_trim(0)` (`ort_utils.py`) |
| `enable_cpu_mem_arena` / `enable_mem_pattern` | `True` / `True` | **`False` / `False`** | Stops ORT from hoarding peak scratch arenas across calls (`ort_utils.create_ort_session`) |
| `ORT_INTRA_OP_THREADS` | `2` | **`1`** | Prevents thread-pool stack/arena multiplication alongside `OPENBLAS=OMP=MKL=1` (`Dockerfile`) |
| `V3_PARALLEL_EXEC` / `V3_PARALLEL_WORKERS` | `1` / `4` | **`0` / `1`** | Serializes Level-1 `v3` CNN branches and drops temporary NumPy TTA arrays sequentially (`inference_v3.py`) |
| `MAX_CONCURRENT_INFERENCE` | `2` | **`1`** | Bounded semaphore serializing heavy ONNX execution (`inference_v3.py`) |
| `V3_TTA_BATCH_SIZE` | `1` | **`1`** | Micro-batches D4 TTA views sequentially via `run_session_microbatched` (`ort_utils.py`) |
| `V3_LITE_TTA_VIEWS` | `8` (or `2` if low-mem unset) | **`1`** | Slices `v3-lite` to canonical identity view (`[1, 8]` clamp), cutting CNN pass count `8×` while leaving full `v3` at `8` views (`ort_utils.py`, `inference_v3.py`) |
| Startup Prewarming | `v2`, `v3`, optional TF Grad-CAM | **`v3-lite` only** | Avoids loading `80.9 MB` `EffV2-S` and `94.6 MB` `v1` ResNet50 at boot (`main.py`) |
| Dynamic Session Swapping (`_MODEL_SWAP_LOCK`) | Off | **Active** | Before `v1` (`/angle-sweep` capped at `<=11` angles across `30°–46°` & `/compare`), unloads `v3`/`v2` sessions; unloads `v1` in `finally`; switching back to `v3-lite` pops `v2` keys (`routers/predict.py`, `inference.py`, `inference_v3.py`) |
| `release_memory()` | `gc.collect()` | **`gc.collect()` + `malloc_trim(0)`** | Invokes `ctypes.CDLL("libc.so.6").malloc_trim(0)` on Linux inside `try/except` to return freed C++ ONNX pages to the kernel (`ort_utils.py`) |

---

## 7. Backend Architecture, Module Map & API Reference

### A. Backend Module Map (`backend/`)

| File / Package | Primary Responsibility |
| :--- | :--- |
| [`main.py`](../backend/main.py) | FastAPI app initialization, lifespan background prewarming, CORS (`ALLOWED_ORIGINS`), `SlowAPI` 429 handler, sanitized `422` handler, `DynamicProxyHeadersMiddleware`, `/health` & `/api/health` |
| [`schemas.py`](../backend/schemas.py) | All Pydantic v2 contracts (`ChipInput`, `BatchChipInput`, `PredictionOutput`, `ExplainV3Output`, `ConformalSetOutput`, `RadarQualityTelemetry`, `AnalystReviewRequest`, `HealthResponse`, `SceneManifest`) |
| [`ort_utils.py`](../backend/ort_utils.py) | Shared ORT session factory, `_MODEL_SWAP_LOCK`, `release_memory()` / `malloc_trim(0)`, micro-batched TTA runner, low-memory config helpers |
| [`inference_v3.py`](../backend/inference_v3.py) | `SARClassifierV3` (`v3` 6-model & `v3-lite` 4-model stacks, L2 logit stacking, shared `v2`/`xgb` reuse optimization, conformal integration) |
| [`inference_v2.py`](../backend/inference_v2.py) | `SARClassifierV2` (`EffV2-S` + `Small CNN`, temperature calibration, `0.825` threshold) |
| [`inference.py`](../backend/inference.py) | Legacy `SARClassifier` (`v1` ResNet50 + `inc_angle` ONNX session, sequential `angle_sweep`, binary `classify()`) |
| [`explain_v3.py`](../backend/explain_v3.py) | `ExplainV3Service`: ConvNeXt-Tiny Rank-1 SVD Eigen-CAM + `zlib` PNG encoder + XGBoost TreeSHAP |
| [`conformal.py`](../backend/conformal.py) | Pure-NumPy Mondrian split conformal quantile fitter and prediction set evaluator |
| [`xgb_inference.py`](../backend/xgb_inference.py) | Singleton `XGBoostBaselineClassifier` (`xgb_baseline_v3.json`, `58` angle-free descriptors, raw margin + probability) |
| [`preprocessing/`](../backend/preprocessing/feature_extraction.py) | `sar_preprocessing.py` (`5×5` Lee), `preprocessing_v2.py` (`7×7` Lee + D4 TTA), `feature_extraction.py` (`58` features), `radar_telemetry.py` (`TCR`/`ENL`), `cfar_prescreener.py` (backend scene tiler) |
| [`inference_cache.py`](../backend/inference_cache.py) | Thread-safe `32`-entry `OrderedDict` SHA-256 LRU cache (`TESTING=1` bypass) |
| [`history.py`](../backend/history.py) | SQLite `predictions.db` persistence, schema migration, HITL review updates, CSV formula-injection sanitization |
| [`routers/predict.py`](../backend/routers/predict.py) | `/models`, `/predict`, `/predict/batch`, `/predict/upload`, `/predict/explain-v3`, `/predict/angle-sweep`, `/predict/compare`, `/history*`, legacy `/predict/gradcam` |
| [`routers/samples.py`](../backend/routers/samples.py) | Sample catalog (`9` targets), disk availability probe (`are_samples_available()`), `/samples/{id}` loader |
| [`routers/scene.py`](../backend/routers/scene.py) | Backend-only CA-CFAR ingestion & GeoTIFF IFD georeference parser (`/scene/ingest`, `/scene/detect`) |
| [`gradcam.py`](../backend/gradcam.py), [`limiter.py`](../backend/limiter.py), [`logging_config.py`](../backend/logging_config.py) | Optional TF Grad-CAM lazy loader (`conv3_block4_3_conv`), `slowapi` IP limiter, stdout logging & `safe_log_filename()` |

### B. REST Endpoint Reference

| Method & Path | Query / Request Schema | Response Schema | Cache / History / Rate Limit | Frontend / Usage Status |
| :--- | :--- | :--- | :--- | :--- |
| `GET /health`, `/api/health` | `—` | `HealthResponse` (`status`, `default_model`, `v3_available`, `samples_available`, `models_loaded`) | Open; hydrates frontend `samples_available` | **Active UI** (`ChipContext`, UptimeRobot) |
| `GET /api/models` | `—` | `ModelsInfoResponse` (`default_model`, `available_models`, `v3`, `v3_lite`) | Open | **Active UI** (`ChipContext` metadata) |
| `POST /api/predict` | `ChipInput` (`band_1`, `band_2`, opt `inc_angle`), `?model=`, `?include_explain=bool` | `PredictionOutput` (`conformal`, `telemetry`, `explain_v3`, `prediction_id`) | Server `32`-LRU cached; logs to SQLite outside cache (`source="predict"`) | **Active UI** (`/app` classification) |
| `POST /api/predict/explain-v3` | `ChipInput`, `?model=v3\|v3-lite` | `ExplainV3Output` (`tree_shap`, `eigencam`, `latency_ms`) | Server `32`-LRU cached; `_MODEL_SWAP_LOCK` | **Active UI** (`/app` default `Native v3 Explainability` tab) |
| `POST /api/predict/batch` | `BatchChipInput` (max `50` chips), `?model=` | `BatchPredictionOutput` (`results`) | `5/minute`; per-chip cache + SQLite log (`source="batch"`) | **Active UI** (`/batch` screening) |
| `POST /api/predict/upload` | `UploadFile` (`.json`/`.npz`, max `2 MB`), `?model=` | `PredictionOutput` | Threadpool parse -> cache -> SQLite log (`source="upload"`) | **Active UI** (`/app` Dropzone) |
| `POST /api/predict/angle-sweep` | `AngleSweepInput` (`angles` opt, `[0, 90]`) | `AngleSweepOutput` (`points[]`) | Server `32`-LRU cached; `LOW_MEMORY_MODE` swaps to `v1` (`<=11` pts) | **Active UI** (`/app` `Angle sweep` tab) |
| `POST /api/predict/compare` | `ChipInput` (requires `inc_angle`) | `ModelComparisonOutput` (`resnet`, `xgboost`, `consensus`, `texture_highlights`) | `10/minute`; server `32`-LRU cached; sequential `v1` then `XGB` | **Active UI** (`/app` `Compare models` tab) |
| `GET /api/samples`, `/samples/{id}` | Path `sample_id` | `List[SampleMetadata]` / `SampleChipResponse` | `404` when chips omitted on disk; frontend skips when `samples_available=false` | **Active Catalog** / local chip loader |
| `GET /api/history` | `?limit=50` (`[1, 200]`) | `List[PredictionHistoryItem]` | `404` when `HISTORY_ENABLED=false` | **Active UI** (`HistoryDrawer`, `/analytics`) |
| `PATCH /api/history/{id}/review` | `AnalystReviewRequest` (`Ship` \| `Iceberg`, `analyst_notes`) | `PredictionHistoryItem` | `404` if disabled or missing row | **Active UI** (`ResultsPanel`, `/batch`, `HistoryDrawer`) |
| `GET /api/history/export` | `?format=csv\|json`, `?reviewed_only=bool` | CSV download (`sar_audit_log.csv`) / JSON | Neutralizes leading `=+-@\t\r` cells (`_safe_csv_cell`) | **Active UI** (`/batch`, `/analytics`, `HistoryDrawer`) |
| `POST /api/predict/gradcam` | `ChipInput` (`inc_angle` required) | `GradCamOutput` | `10/minute`; HTTP `503` when TensorFlow excluded | **Backend-Only Legacy** (UI removed; retained for local/Node `503` test coverage) |
| `POST /api/scene/ingest`, `/scene/detect` | `UploadFile` (`.npz`/`.json`/`.tif`/`.tiff`, max `50 MB`) + CFAR params | `SceneManifest` (`CFARTarget[]`) | `>=4000 px` axis cap, threadpool CFAR | **Backend-Only API** (`/scene` UI removed, redirects to `/app`; tested in `pytest`) |

### C. SQLite Persistence Schema (`backend/history.py`)
Stored in `backend/data/predictions.db` (configurable via `PREDICTIONS_DB_PATH`, disabled completely via `HISTORY_ENABLED=false`, guarded from test writes via `TESTING=1`):

- **Table `predictions`** (`idx_predictions_timestamp` descending):
  - Core inference fields: `id INTEGER PRIMARY KEY AUTOINCREMENT`, `timestamp TEXT`, `predicted_class TEXT`, `probability_iceberg REAL`, `confidence REAL`, `inc_angle REAL NULL`, `model_used TEXT`, `source TEXT`.
  - HITL columns auto-migrated via `_ensure_hitl_columns()`: `analyst_label TEXT NULL`, `analyst_notes TEXT NULL`, `reviewed_at TEXT NULL`.
- **Privacy Invariant:** Raw `75×75` backscatter matrices (`band_1`, `band_2`) and upload filenames are never written to disk or SQLite.

---

## 8. Frontend Architecture (`frontend/src/`)

### A. Route Map, Code Splitting & Rollup Bundles ([`App.jsx`](../frontend/src/App.jsx), [`vite.config.js`](../frontend/vite.config.js))

```text
frontend/src/App.jsx (<Suspense fallback={<RouteLoadingFallback />}>)
├── /           → LandingPage.jsx (eager)        ── Minimal critical path: 85.47 kB entry JS (26.23 kB gzip)
├── /app        → AnalysisPage.jsx (lazy)        ── 4 tabs: explain_v3 (default), sweep (v1), compare (v1), telemetry
├── /batch      → BatchPage.jsx (lazy)           ── Up to 50 chips, sample batch, inline HITL, Batch + Audit CSV export
├── /analytics  → AnalyticsPage.jsx (lazy)       ── Always renders V3_RISK_COVERAGE_FRONTIER + BenchmarkTable; lazy vendor-charts (444.60 kB Recharts)
├── /about      → AboutPage.jsx (lazy)           ── Radar physics, nested-CV disclosures, BenchmarkTable
├── /privacy    → PrivacyPage.jsx (lazy)         ── Zero-tracker, volatile RAM, SQLite policy disclosure
├── /scene      → <Navigate to="/app" replace />
├── /compare    → <Navigate to="/app?tab=compare" replace />
├── /angle      → <Navigate to="/app?tab=sweep" replace />
└── *           → NotFoundPage.jsx (lazy)
```

Rollup `manualChunks` in [`frontend/vite.config.js`](../frontend/vite.config.js) splits `vendor-react` (`react`, `react-dom`, `scheduler`, `react-router`), `vendor-motion` (`framer-motion`, `motion-*`), and `vendor-charts` (`recharts`, `d3-*`, `victory-vendor`) so landing visitors on `/` never download charting bundles upfront. Production UI assets use self-hosted `@fontsource/space-grotesk` and `@fontsource/jetbrains-mono` (`0` third-party font/CDN requests).

### B. State Management, Short-Circuit Fallback & Client Caching
- **Shared State ([`ChipContext.jsx`](../frontend/src/context/ChipContext.jsx)):** Holds `chip`, `selectedModel` (`v3-lite` UI default via [`data/models.js`](../frontend/src/data/models.js)), `result`, `compareResult`, `sweepData`, `explainV3Data`, `backendOnline`, `isColdStart`, and `coldStartRetrying`. Orchestrates single predictions, sequential `handleExecuteFullPipeline` (running `predict` -> `explainV3` -> `angleSweep` -> `compare` strictly sequentially to align with Render's `512 MB` swap lock), HITL review updates, and `.txt` dossier exports (`handleExportReport`).
- **Tab Query Fallback ([`AnalysisPage.jsx`](../frontend/src/pages/AnalysisPage.jsx)):** `VALID_TABS = Set(['explain_v3', 'sweep', 'compare', 'telemetry'])`. Any legacy or invalid `?tab=...` query (such as `?tab=gradcam`) defaults safely to `'explain_v3'`. `autoTabFetchedRef` automatically triggers `angleSweep` / `compare` on first tab visit and immediately restores cached `explainV3Data` on preset/tab revisits (`hasCachedExplainV3()`).
- **Zero-`404` Synthetic Sample Short-Circuit ([`api.js`](../frontend/src/api.js), [`syntheticChips.js`](../frontend/src/data/syntheticChips.js)):** `checkHealth()` and `fetchModels()` hydrate `samples_available`. When `false` (public deployments excluding Kaggle chips), `loadSampleChip()` returns deterministic multi-look Gamma-speckle simulated chips calibrated to catalog contrast (`TCR`) directly in memory. If `/health` is still in flight, a single coalescing `sampleDiscoveryPromise` prevents parallel `404`/HTML-fallback sprays on `/batch`.
- **Keyboard-First UX ([`Layout.jsx`](../frontend/src/components/Layout.jsx), [`CommandPalette.jsx`](../frontend/src/components/CommandPalette.jsx)):** Global `Ctrl+K` / `⌘K` palette lets operators switch models (`M 1/2/3/L`), jump routes (`G A/B/Y/H/O/I`), load presets, or export `.txt` reports without mouse navigation.

---

## 9. Security, Reliability & Verification Architecture

### A. HTTP Hardening & Input Guardrails
- **Edge Security Headers ([`frontend/vercel.json`](../frontend/vercel.json)):** `X-Frame-Options: DENY` (clickjacking), `X-Content-Type-Options: nosniff` (MIME sniffing), `Referrer-Policy: strict-origin-when-cross-origin`, and `Permissions-Policy: geolocation=(), microphone=(), camera=()`.
- **Origin & Proxy Defense ([`backend/main.py`](../backend/main.py), [`backend/routers/predict.py`](../backend/routers/predict.py)):** Explicit `ALLOWED_ORIGINS` allow-list; `DynamicProxyHeadersMiddleware` leaves `X-Forwarded-For` untrusted unless `FORWARDED_ALLOW_IPS` is explicitly configured; `safe_log_filename()` prevents header/path injection in logs; `np.load(..., allow_pickle=False)` blocks pickle RCE on `.npz` uploads; CSV formula-injection prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`) are escaped in [`history.py`](../backend/history.py).
- **Resilient Retry & OOM Detection ([`frontend/src/api.js`](../frontend/src/api.js)):**
  - `REQUEST_TIMEOUT_MS = 90_000` sized for cold starts; up to `2` backoff retries (`3s`, `6s`) when Render is booting (`503`/network failure).
  - Distinguishes **structured JSON HTTP `503`** (`isFeatureUnavailable = true`, `isNonRetryable = true`) from transient boot `503`s.
  - On HTTP `502` or CORS-stripped `TypeError`, probes `/health` via `isEngineHealthyNow()`: if `/health` responds `200 OK`, aborts retries immediately and surfaces `v3-lite` OOM guidance rather than hammering a struggling worker.

### B. Automated Verification Suite

- **Backend `pytest` Suite (`155 passed` in `backend/tests/`):**
  - `test_adversarial_inputs.py` (**25**): `NaN`/`Inf` rejections, wrong array length (`422`/`400`), corrupted JSON/NPZ, `413` upload limits, `[15°, 60°]` bounds, SQL injection & path traversal guards, constant zero-variance chips.
  - `test_predict.py` (**60**): End-to-end sample accuracy (`ship_1..3`, `iceberg_1..3`), `/compare`, `/angle-sweep`, `/batch` 50-chip cap, `.json`/`.npz` `/upload`, SQLite history CRUD + `HISTORY_ENABLED=false` `404` checks, CORS & rate limiting.
  - `test_predict_v2.py` (**10**): `7×7` Lee preprocessing parity, 8-view D4 TTA spread, temperature calibration, `needs_review` gating.
  - `test_predict_v3.py` (**23**): 58-feature extraction + convex-hull parity, `v3` & `v3-lite` logit stacking, Mondrian quantiles, Eigen-CAM Rank-1 SVD + PNG structure, TreeSHAP log-odds additivity, HITL migration + CSV sanitization, `LOW_MEMORY_MODE=1` `malloc_trim` + swap lock + `V3_LITE_TTA_VIEWS` slicing, and `inference_cache` LRU + `TESTING=1` bypass.
  - `test_samples.py` (**6**) & `test_scene_ingest.py` (**31**): Sample discovery flags (`samples_available`) + backend scene prescreener invariants.
- **Frontend Production Build & Scratch Node Verification:**
  - `npm --prefix frontend run build` (`vite build`) verifies ESM bundling, CSS compilation, lazy chunks, and tree-shaking cleanly (`1106` modules transformed, `85.47 kB` entry chunk).
  - Targeted Node assertions verify retry caps / non-retryable JSON `503` / `samples_available` short-circuit (`test_502_retry_cap.mjs`), client `48`-entry LRU eviction + `bypassCache` (`verify_frontend_cache.mjs`), `computeEigenCamStats` normalization (`verify_eigencam_ui.mjs`), and deterministic synthetic chip contrast calibration (`verify_synthetic_chips.mjs`).
