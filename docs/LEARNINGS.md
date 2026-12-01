# What I Learned Building SAR Vision

*An engineering retrospective on taking a Sentinel-1 C-band Ship vs. Iceberg classifier from an offline Kaggle notebook to a low-memory ONNX + XGBoost production web system.*

---

## 1. The Core Shift: From Kaggle Notebook to Production ML System

Training a deep neural network inside an interactive notebook on `N = 1,604` radar chips is optimizing in a sandbox: GPU memory is plentiful, latency per sample barely registers, and dataset shortcuts often inflate validation metrics quietly. Shipping **SAR Vision** publicly with a **\$0 hosting budget**—Vercel's edge CDN in front of a free Render Docker container constrained to **`0.1 vCPU` and `512 MB` RAM**—forced a completely different set of engineering priorities:

- **Resilience beats theoretical ensemble bloat:** A 6-model ensemble + Keras Grad-CAM stack looks great in a training notebook and crashes immediately with `502` Out-of-Memory restarts in `512 MB` RAM.
- **Physical honesty beats flattering splits:** An accuracy score means nothing if the model is secretly memorizing satellite look-angle orbits instead of metallic ship geometry.
- **Deployment plumbing decides user perception:** A working ML API still feels broken if privacy browsers block cross-origin calls, `404` sample probes cascade into HTML parse failures, or landing pages force first-time visitors to download `444 kB` of charting libraries.

Every architecture choice in this repository—from FP16 ONNX compression (`8a7eb20`) and glibc `malloc_trim(0)` (`497ede6`) to Vercel same-origin rewrites (`d058732`) and UI scope pruning (`74677d1`, `312c648`)—came directly from diagnosing real production bottlenecks.

---

## 2. Machine Learning & Domain-Physics Learnings

### Offline Metrics Can Lie: Incidence-Angle Orbit Leakage
On the Statoil/C-CORE Sentinel-1 dataset, legacy `v1` (dual-branch ResNet50 + `inc_angle` MLP in [`inference.py`](../backend/inference.py)) used the satellite viewing angle (`30°–46°`) alongside image arrays. Because acquisition geometry correlates with class labels across orbits, angle-fusion models learn shortcut correlations instead of pure radar scattering physics.

- **What I built:** Instead of merely dropping the feature mentally, I built an angle-free stack (`v2`, `v3-lite`, `v3`), validated everything under strictly incidence-angle-grouped 5-fold `fold_coarse` nested cross-validation (`N = 1,604`), and kept legacy `v1` exposed inside the `/app` **Angle sweep** tab so anyone can hold a chip's pixels fixed and watch `v1` drift across `30°–46°` (e.g., shifting `Tabular Iceberg Kilo` from **`64.4%`** to **`77.0%`** probability on identical backscatter).
- **What it taught me:** Always build an explicit falsification diagnostic into the product, and disclose validation boundaries honestly—even when that means stating clearly on `/about` and [`README.md`](../README.md) that there is no independent external Sentinel-1 test set beyond grouped nested CV.

### Probabilities Are Not Decisions: Mondrian Conformal Prediction
Binary `0.50` argmax thresholding treats mistaking an iceberg for a ship (`false negative`) identically to mistaking a ship for an iceberg (`false positive`). In sub-polar navigation, those errors carry radically asymmetric consequences.

- **What I built:** Implemented pure-NumPy class-conditional **Mondrian split conformal prediction** in [`conformal.py`](../backend/conformal.py), calibrating separate finite-sample residual quantiles for icebergs (`alpha_iceberg = 0.02`, `n = 753`) and ships (`alpha_ship = 0.05`, `n = 851`). On [`v3_config.json`](../backend/models/v3_config.json), `v3-lite` uses `q_iceberg = 0.893077` and `q_ship = 0.725122`, achieving **`98.141%`** empirical iceberg coverage and **`95.182%`** ship coverage while turning borderline cases (`13.529%`, `avg_set_size = 1.1353`) into explicit **`{Ship, Iceberg} — Escalate`** alerts rather than silent `58%` guesses.
- **What it taught me:** Calibrated abstention (`{Ship, Iceberg}` + confidence gate `0.87`, yielding `97.29%` accuracy on the `82.92%` auto-accepted subset) makes an ML system dramatically safer without changing the underlying weights.

### Blending Deep Vision with Radar Physics (and Pruning Noisy Ensemble Branches)
Combining diverse spatial representations (`ConvNeXt-Tiny` raw `[HH, HV, 0.5*(HH+HV)]`, `DenseNet-121` cropped linear-power hybrid `log1p(100*(P_HH+P_HV))`, and `5-fold Small CNN Raw`) with `58` strictly angle-free Haralick GLCM, clutter moment, and convex-hull morphology features ([`feature_extraction.py`](../backend/preprocessing/feature_extraction.py)) via **temperature-scaled L2 logit stacking** (`v3_config.json`) outperformed every single branch on its own (`88.16%` standalone XGBoost vs `91.83%` `v3-lite`).

- **Counterintuitive surprise #1 (Fewer models beat more):** Dropping the two heavier `7×7` Lee legacy `v2` CNN branches (`sar_effv2s_v2.onnx` at `77.2 MiB` and `sar_small_cnn_v2.onnx` at `2.24 MiB`) from 6-model `v3` (`91.58%`, `0.20245` log-loss) to 4-model `v3-lite` (**`91.83%`**, **`0.19976`** log-loss, `0.97637` AUC) actually *improved* nested-CV accuracy and log-loss while slashing ONNX weight footprint by ~80 MB (`94afa01`). And preserving train-serve filter separation between `5×5` Lee (`v1` / XGBoost in [`sar_preprocessing.py`](../backend/preprocessing/sar_preprocessing.py)) and `7×7` Lee (`v2` in [`preprocessing_v2.py`](../backend/preprocessing/preprocessing_v2.py)) taught me never to "DRY-unify" preprocessing code that ONNX graphs were already trained against.
- **Counterintuitive surprise #2 (Calibrating physics simulations):** When Kaggle's competition rules required keeping raw chips out of public git/Docker deploys (`b604227`), my initial synthetic fallback presets in [`syntheticChips.js`](../frontend/src/data/syntheticChips.js) modeled icebergs with unrealistically broad plateaus and near-1:1 `HV/HH` energy ratios (`0.96`). Testing those synthetic chips against real ONNX `v3-lite` weights in commit `7bc28c6` exposed mismatches immediately—recalibrating to multi-lobe glacial domes with realistic multi-look Gamma speckle and `0.16–0.54` cross-pol ratios brought every preset back into sharp alignment (`ship_1` `99.3%`, `iceberg_2` `93.7%`, marginal `iceberg_1` `57.8%` review).

### Practical Explainability Without Heavy Frameworks
Keeping Keras Grad-CAM (`gradcam.py`) in production meant paying TensorFlow's `~500 MB` RAM import tax—impossible inside a `512 MB` container.

- **What I built:** Patched `sar_convnext_tiny_v3.onnx` (`53.2 MiB` stored in FP16 via `8a7eb20` + [`add_convnext_cam_output.py`](../backend/scripts/add_convnext_cam_output.py)) to expose its pre-GAP `(1, 768, 4, 4)` activation tensor as a second ONNX output node, then implemented **Rank-1 SVD Eigen-CAM** (`np.linalg.svd` + bilinear `scipy.ndimage.zoom` + pure-Python `zlib` PNG encoder) alongside exact **XGBoost TreeSHAP** (`pred_contribs=True`) in [`explain_v3.py`](../backend/explain_v3.py).
- **What it taught me:** Exporting one intermediate spatial tensor in ONNX gives crisp `75×75` visual attributions plus exact tabular log-odds contributions (`Base bias + sum(SHAP) == raw_margin`) with zero TensorFlow or Matplotlib dependencies in [`requirements-prod.txt`](../backend/requirements-prod.txt).

---

## 3. Production Systems & Resource-Constraint Engineering

### Debugging Real Memory Ceilings (`512 MB` RAM / `502` OOM Kills)
Locally on Windows, hitting OpenBLAS virtual memory limits at startup (`c49076c`) taught me to default `OPENBLAS_NUM_THREADS=1`. In production on Render's `512 MB` container, a harder failure surfaced: primary `v3-lite` worked, yet clicking **Angle sweep (`v1`)** or **Compare models (`v1`)** triggered silent `502 Bad Gateway` container OOM restarts while `/health` stayed green right before and after.

- **Root causes & fixes (`94afa01`, `497ede6`):**
  1. ONNX Runtime's default CPU memory arena (`enable_cpu_mem_arena=True`) and `enable_mem_pattern=True` permanently retained peak scratch allocations between models instead of freeing them.
  2. Loading `v1` ResNet50 (`90.2 MiB` ONNX) on top of resident `v3`/`v2` sessions (`~80–160 MiB`), or stacking 9 sweep angles into one ONNX batch, pushed RSS past `512 MB`.
  3. Python's `gc.collect()` frees Python wrappers, not `glibc` C++ heap arenas held by `onnxruntime`.
  - In [`ort_utils.py`](../backend/ort_utils.py) and [`Dockerfile`](../backend/Dockerfile), enabling `LOW_MEMORY_MODE=1` disables ORT CPU arenas/patterns, pins `ORT_INTRA_OP_THREADS=1`, serializes `V3_PARALLEL_EXEC=0` and `MAX_CONCURRENT_INFERENCE=1`, runs `v1` sweeps strictly at `batch_size=1` (capped `<= 11` steps), swaps sessions under a reentrant `_MODEL_SWAP_LOCK` ([`routers/predict.py`](../backend/routers/predict.py)), and invokes `ctypes.CDLL("libc.so.6").malloc_trim(0)` inside `release_memory()` so freed C++ pages actually return to Linux.
- **What it taught me:** Never assume `gc.collect()` or `del session` drops container RSS on Linux C-extension runtimes—verify heap release policy explicitly when living inside `512 MB`.

### Measuring Latency vs. Accuracy Empirically
On Render's `0.1 vCPU`, running full 8-view D4 test-time augmentation across 7 CNN sessions per click (`5`-fold `small_cnn_raw` + `convnext_tiny` + `densenet121_crop45`) created multi-second tail latencies for repeat public demos.

- **What I built (`494a471`):** Added `V3_LITE_TTA_VIEWS` (clamped `[1, 8]`, set to `1` in [`Dockerfile`](../backend/Dockerfile) under `LOW_MEMORY_MODE=1` while defaulting to `8` locally) to slice [`inference_v3.py`](../backend/inference_v3.py)'s D4 array down to the canonical identity view on `v3-lite`—leaving full `v3` untouched at 8 views.
- **What it taught me:** Always measure accuracy sensitivity on real artifacts *before* shipping latency shortcuts. Running every calibrated preset through the real ONNX weights confirmed ~4×–5.5× faster execution while keeping clear presets decisively right (`ship_1` `99.3%`, `iceberg_2` `93.7%`) and keeping marginal `iceberg_1` safely in `{Ship, Iceberg}` Analyst Review (`57.8%`). And equally important: disclose `V3_LITE_TTA_VIEWS=1` vs. the 8-view nested-CV benchmark (`91.83%`) honestly rather than hiding the serving difference.

### Two-Tier Bounded Caching Without Breaking Observability
- **What I built (`494a471`):** Added a `32`-entry thread-safe SHA-256 `OrderedDict` LRU in [`inference_cache.py`](../backend/inference_cache.py) and a `48`-entry two-lane float64 bit-hash `Map` LRU in [`frontend/src/api.js`](../frontend/src/api.js).
- **Subtle invariants that matter:**
  1. Moving SQLite `log_prediction()` *outside* `_classify_and_telemetry_cached()` in [`routers/predict.py`](../backend/routers/predict.py) ensured repeat preset hits still generate a real `prediction_id` for audit logs and HITL review without re-running ONNX.
  2. Auto-disabling the backend cache whenever `TESTING=1` prevented stale cross-test cache hits during `pytest`.
  3. Tagging cached frontend responses with a private `FROM_CACHE_SYM` symbol let UI controls expose explicit `{ bypassCache: true }` (`Refresh` / `Retry`) without corrupting live retry detection.

---

## 4. Full-Stack, Security & Product Discipline Learnings

### Localhost ≠ Real Browsers
Moving from `localhost:5173 -> localhost:8000` to `sar-classifier-app.vercel.app -> sar-classifier-app.onrender.com` broke cleanly in ways local testing hides:
- Strict privacy browsers (such as Brave Shields) treated cross-site API fetches to `onrender.com` as third-party tracking requests. Adding same-origin `/api/:path*` and `/health` rewrites plus OWASP response headers (`X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy`, `Permissions-Policy`) in [`frontend/vercel.json`](../frontend/vercel.json) (`d058732`, `75d3ba9`) eliminated both cross-origin failures and `OPTIONS` preflight overhead.
- Uncaught SPA rewrites on `/sample_chips/*.json` returned HTTP `200 OK` HTML (`<!DOCTYPE html>`), crashing `res.json()`. Guarding `content-type` via `parseJsonSafe()` (`0ac5fa2`) and exposing `samples_available` from `/health` and `/api/models` (`75d3ba9`) eliminated the `/api/samples/*` `404` + HTML waterfall entirely.
- On the backend, input hardening (`ChipInput` rejecting `NaN`/`Inf`, [`_custom_validation_exception_handler`](../backend/main.py) stripping `5,625`-float payloads from `422` errors, `allow_pickle=False` on `.npz` uploads, `safe_log_filename()`, untrusted `X-Forwarded-For` opt-in via `FORWARDED_ALLOW_IPS`, and leading `=+-@\t\r` neutralization in [`history.py`](../backend/history.py)) turned theoretical security gaps into tested invariants.

### Frontend Performance Budgeting
- Inspecting the initial production Vite bundle showed `/analytics` pulling `444.60 kB` of `Recharts` / `D3` onto `/` (`~581 kB` upfront download). Adding route-level `React.lazy()` + `<Suspense>` in [`App.jsx`](../frontend/src/App.jsx) and Rollup `manualChunks` in [`vite.config.js`](../frontend/vite.config.js) (`75d3ba9`) shrank the initial `/` JS entry down to **`85.47 kB` (`26.23 kB` gzip)**, deferring `vendor-charts` (`444.60 kB`) strictly to `/analytics` while decoupling static `V3_RISK_COVERAGE_FRONTIER` charts from `HISTORY_ENABLED=false`.

### Catching Silent UI Bugs & Pruning Scope
- **Silent Eigen-CAM bug (`ead46f3`):** Visual inspection of the live workspace revealed **Active focus area: `0.0%`** and **Mean activation: `0.0%`** alongside `"Mean activation"` clipping past its card border despite bright hotspots. Checking `git show ead46f3` traced both to real defects: uncentered SVD polarity on signed ConvNeXt `(768, 4, 4)` activations could collapse ReLU outputs, while the frontend loop / missing `min-w-0 break-words` layout squeezed nested grid cards. Mean-centering channels prior to SVD, aligning sign with centered `L2` activation energy, computing canonical server stats (`active_focus_pct`, `mean_activation_pct`), and widening flexbox `min-w-0` containers fixed both permanently.
- **Scope pruning beats feature sprawl (`74677d1`, `312c648`):** Leaving a permanently `disabled` Grad-CAM tab in `/app` and a heavy `Scene ATR` (`/scene`) UI flow confused visitors about what the product does best. Deleting the dead Grad-CAM UI (`-801` lines in `74677d1`, leaving low-level `api.gradcam` solely for non-retryable `503` tests) and removing `ScenePage.jsx` (`-1,007` lines in `312c648`, redirecting `/scene -> /app` cleanly while preserving backend tests) made the UX crisp around single-chip (`/app`), batch (`/batch`), and risk-coverage (`/analytics`) workflows.

---

## 5. Testing, Verification & Engineering Hygiene

- **Test suites as refactoring guardrails:** Maintaining **`155` automated `pytest` tests** across `6` modules (`test_adversarial_inputs.py` `25`, `test_predict.py` `60`, `test_predict_v2.py` `10`, `test_predict_v3.py` `23`, `test_samples.py` `6`, `test_scene_ingest.py` `31`), GitHub Actions CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml), catching Python `3.11` wheel breaks like pinning `tifffile==2026.3.3` in `8aa9440`), and targeted Node ESM checks (`test_502_retry_cap.mjs`, `verify_frontend_cache.mjs`, `verify_eigencam_ui.mjs`, `verify_synthetic_chips.mjs`) meant every invasive performance rewrite (`94afa01`, `497ede6`, `494a471`, `74677d1`, `312c648`) could be verified end-to-end in minutes instead of relying on guesswork.
- **Real-world monitoring details:** Free containers sleep after 15 minutes of inactivity. Using an **UptimeRobot 5-minute `GET /health` Keyword monitor** keeps the container awake cleanly—avoiding the classic `HEAD` check trap where FastAPI's `@app.get("/health")` returns `405 Method Not Allowed`. And separating structured JSON `503` (`TensorFlow omitted`) from `502` OOM (`isEngineHealthyNow()` probing `/health` in [`api.js`](../frontend/src/api.js)) stopped the UI from retrying unrecoverable feature `503`s or misreporting `502` OOMs as cold boots.

---

## 6. Interview-Ready STAR Takeaways

### 1. Stopping `502` OOM Crashes in `512 MB` RAM
- **Situation:** Deploying multiple ONNX CNNs + XGBoost onto Render's `512 MB` free tier caused `v1` **Angle sweep** and **Compare models** endpoints to silently crash the worker (`502 Bad Gateway`) while primary classification still worked.
- **Task:** Keep single-chip (`v3-lite`/`v3`), sweep, and compare diagnostics reliable on the same `512 MB` container without removing features.
- **Action:** Profiled session residency and implemented `LOW_MEMORY_MODE=1` across [`ort_utils.py`](../backend/ort_utils.py), [`inference_v3.py`](../backend/inference_v3.py), and [`routers/predict.py`](../backend/routers/predict.py): disabled ORT CPU memory arenas/patterns, capped threads (`1`) and concurrency (`MAX_CONCURRENT_INFERENCE=1`), serialized dynamic session swapping under `_MODEL_SWAP_LOCK`, capped sequential sweeps (`<=11` steps, `batch_size=1`), and called Linux `libc.so.6` `malloc_trim(0)` on unload.
- **Result:** Eliminated `502` OOM crashes across `v3-lite`, `/angle-sweep`, and `/compare` inside `512 MB` RAM, guarded permanently by mock and real-ONNX swap tests in [`test_predict_v3.py`](../backend/tests/test_predict_v3.py).

### 2. Exposing & Eliminating Incidence-Angle Orbit Leakage
- **Situation:** Baseline ResNet50 (`v1`) fused satellite look angle (`inc_angle`) with imagery, achieving deceptively high validation confidence by memorizing orbit schedules rather than physical radar signatures.
- **Task:** Replace the shortcut model with an orbit-invariant architecture and prove the risk empirically to users and evaluators.
- **Action:** Built the `v3-lite` / `v3` stack excluding `inc_angle` from every CNN tensor and all `58` GLCM/clutter/morph descriptors ([`feature_extraction.py`](../backend/preprocessing/feature_extraction.py)), evaluated strictly with angle-grouped 5-fold `fold_coarse` nested CV (`N = 1,604`), layered asymmetric **Mondrian conformal sets** (`conformal.py`), and exposed `v1`'s `/angle-sweep` sensitivity curve in `/app`.
- **Result:** Achieved **`91.83%`** nested-CV accuracy (`0.19976` log-loss, `0.97637` AUC), **`97.29%`** selective accuracy at `82.92%` coverage, and **`98.14%`** empirical iceberg conformal coverage while exposing `v1` angle drift (`64.4% -> 77.0%`) interactively.

### 3. Cutting Free-Tier Inference Latency ~4×–5.5× Safely
- **Situation:** On Render's `0.1 vCPU`, running 8-view D4 TTA across `7` ONNX sessions for every `v3-lite` click took several seconds and overloaded repeat public demos.
- **Task:** Cut live response times without breaking conformal escalation thresholds or poisoning SQLite audit tracking.
- **Action:** Added `V3_LITE_TTA_VIEWS=1` canonical slicing under `LOW_MEMORY_MODE=1` (preserving 8-view TTA on `v3` and local runs) plus two-tier bounded LRU caching (`32`-entry server `SHA-256` in [`inference_cache.py`](../backend/inference_cache.py), `48`-entry client float64 bit-hash in [`api.js`](../frontend/src/api.js)), keeping `log_prediction()` outside the cache wrapper.
- **Result:** Reduced `v3-lite` CNN passes `8×` (`~4×–5.5×` lower cold latency) and delivered `0 ms` client / `~100 ms` repeat server responses while verifying every synthetic preset preserved clear accuracy (`93.7%–99.3%`) and `{Ship, Iceberg}` marginal escalation (`57.8%`).

### 4. Fixing Cross-Origin Privacy Blocks & Silent UI Bugs
- **Situation:** Public visitors on strict privacy browsers (Brave Shields) saw blocked cross-origin `onrender.com` calls, `/api/samples/*` fired `404` + HTML fallback errors, `/` loaded `Recharts` unnecessarily, and live Eigen-CAM stats showed `0.0%` with clipped text.
- **Task:** Harden public UX, network reliability, bundle size, and explainability telemetry without adding paid infrastructure.
- **Action:** Added same-origin `/api/*` & `/health` rewrites + OWASP headers in [`vercel.json`](../frontend/vercel.json), hydrated `samples_available` to short-circuit synthetic demos cleanly, code-split routes via `React.lazy()` + `manualChunks`, centered ConvNeXt SVD channels using `L2` energy sign alignment (`explain_v3.py`), and fixed grid `min-w-0` wrapping (`ExplainV3Panel.jsx`).
- **Result:** Zero third-party CORS/shield blocks or sample `404` waterfalls, landing entry JS reduced to **`85.47 kB`** (`26.23 kB` gzip) with `444.60 kB` charts deferred to `/analytics`, and live Eigen-CAM stats accurately rendered (`24.7%–36.6%` focus, `31.0%–40.3%` mean activation).

---

## 7. What I Would Do Differently Next Time

1. **Profile Peak RSS & `0.1 vCPU` Latency Before Finalizing the Ensemble:** I built and trained the 6-model `v3` stack + Keras Grad-CAM first and retrofitted `LOW_MEMORY_MODE=1`, FP16 weight conversion, session swapping, and `V3_LITE_TTA_VIEWS=1` afterward. Benchmarking target container RSS/CPU budgets upfront would have pushed me straight to native 4-model FP16 ONNX + Eigen-CAM from day one.
2. **Collect True Open-Ocean Negative Crops for Open-Set OOD Rejection:** Because Statoil/C-CORE contains only centered targets (`Ship` or `Iceberg`), SAR Vision operates under a closed-world binary assumption. Next time I would include verified pure-clutter, coastline, and non-target radar patches from Sentinel-1 SAFE scenes (`scripts/fetch_cdse_sentinel1.py`) to add an explicit out-of-distribution rejection gate alongside Mondrian sets.
3. **Wire Headless Browser Visual Assertions Into CI Earlier:** `pytest` caught backend regressions continuously, yet CSS label clipping (`Mean activation`) and `0.0%` client-side reduction bugs only showed up during visual screenshots. Adding a lightweight Playwright DOM + bounding-box assertion test in CI would catch visual telemetry regressions automatically.
4. **Separate Heavy Batch Jobs Behind an Async Queue If Traffic Grows:** Currently `MAX_CONCURRENT_INFERENCE=1` serializes inference safely inside a single Uvicorn process to stay under `512 MB` RAM. If moving beyond a portfolio tier (`50`-chip batches under concurrent users), decoupling batch scoring via an async worker queue (e.g., Redis/Celery or cloud tasks) with progress polling would prevent head-of-line blocking on single-chip predictions.
5. **Single-Source Dynamic Metadata Across Docs & Badges:** Maintaining test counts (`154` vs `155`) and bundle metrics manually across `README.md` and UI pages creates doc drift over rapid commits—wiring CI scripts to check or generate benchmark/test count consistency automatically prevents stale badges.
