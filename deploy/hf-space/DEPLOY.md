# Deploying SAR Classifier Backend to Hugging Face Spaces

This guide provides exact step-by-step instructions for staging and deploying the FastAPI inference engine to a **Hugging Face Docker Space**.

---

## Why a Space-Specific Dockerfile Exists

The repository provides a dedicated Space Dockerfile at `deploy/hf-space/Dockerfile` instead of modifying the primary `backend/Dockerfile` for the following verified reasons:

1. **User ID (UID 1000)**: Hugging Face Spaces strictly requires Docker containers to run as a non-root user with **UID 1000** (`useradd -m -u 1000 user`). The primary `backend/Dockerfile` uses an unprivileged system user (`appuser` with UID < 1000) for standard host and docker-compose security.
2. **Writable Directory Permissions (`/app/data`)**: Because Hugging Face executes the container under UID 1000, any directory requiring write access (specifically `/app/data` for SQLite prediction logging) must be explicitly owned by UID 1000 (`chown -R user:user /app`).
3. **Application Port Binding (`7860`)**: Hugging Face Spaces maps internal port `7860` to external HTTPS traffic (configured via `app_port: 7860` in the Space `README.md` YAML front matter). The primary `backend/Dockerfile` listens on port `8000`.
4. **Proxy Header Rewriting**: Hugging Face Spaces serves containers behind a reverse proxy. Uvicorn must be launched with `--proxy-headers` and `--forwarded-allow-ips "*"` so client rate limits track real visitor IPs (`X-Forwarded-For`) rather than Hugging Face's internal gateway IP.

Leaving `backend/Dockerfile` unchanged ensures local Docker builds and future Docker Compose stacks continue functioning on port `8000` without disruption.

---

## Production Environment Variables

Configure these environment variables in your deployment dashboards:

### Backend Variables (Set in Hugging Face Space Settings → Variables)

| Variable | Recommended Production Value | Description |
|---|---|---|
| `ALLOWED_ORIGINS` | `https://sar-classifier-app.vercel.app` | Comma-separated list of allowed frontend origins (your deployed Vercel domain, without trailing slash). Never use wildcard `*` in production. |
| `HISTORY_ENABLED` | `false` | Disables public multi-tenant SQLite history logging (`GET /api/history` returns 404), preventing public demo visitors from viewing each other's inference history. |
| `LOG_LEVEL` | `INFO` | Structured stdout logging level (`INFO`, `WARNING`, `ERROR`). |
| `FORWARDED_ALLOW_IPS` | `*` | Enables Uvicorn to trust proxy headers from Hugging Face's reverse proxy for per-visitor rate limiting. |

### Frontend Variables (Set in Vercel Project Settings → Environment Variables)

| Variable | Recommended Production Value | Description |
|---|---|---|
| `VITE_API_BASE_URL` | `https://<hf-username>-<space-name>.hf.space/api` | Full URL to the Hugging Face Space backend ending in `/api` (direct HTTPS Space endpoint). |

> [!IMPORTANT]
> **Deployment Order & Mutual URLs**:
> There is a mutual URL dependency between frontend and backend:
> 1. Deploy the Hugging Face Space first to obtain its live direct domain (`https://<hf-username>-<space-name>.hf.space`).
> 2. Deploy the frontend to Vercel with `VITE_API_BASE_URL=https://<hf-username>-<space-name>.hf.space/api`.
> 3. Once the Vercel URL is assigned (e.g. `https://sar-classifier-app.vercel.app`), return to Hugging Face Space Settings and configure `ALLOWED_ORIGINS=https://sar-classifier-app.vercel.app`.
> 4. Restart the Space container to apply the CORS origin setting.

---

## Step-by-Step Staging & Deployment

Do **NOT** initialize Git inside this workspace or commit credentials. Follow these terminal commands to stage the deployment in a clean sibling directory outside this repository.

### Step 1: Create a Clean Staging Directory Outside This Repo

Open a terminal and create an isolated folder outside the repository (for example, in your sibling projects directory):

```bash
# Navigate to the parent directory of this repo
cd ..

# Create and enter the staging directory
mkdir sar-classifier-space
cd sar-classifier-space
```

### Step 2: Copy Required Backend Source Files & Models

Copy the backend application code, lockfile, model checkpoints, and Space staging assets into `sar-classifier-space`:

**On Linux / macOS:**
```bash
# Set path to the main repository
REPO_DIR="../sar-classifier-app"

# Copy backend application source
cp -r "$REPO_DIR/backend/routers" .
cp -r "$REPO_DIR/backend/preprocessing" .
mkdir -p data
cp "$REPO_DIR/backend/main.py" .
cp "$REPO_DIR/backend/inference.py" .
cp "$REPO_DIR/backend/inference_v2.py" .
cp "$REPO_DIR/backend/inference_v3.py" .
cp "$REPO_DIR/backend/gradcam.py" .
cp "$REPO_DIR/backend/xgb_inference.py" .
cp "$REPO_DIR/backend/xgboost_service.py" .
cp "$REPO_DIR/backend/history.py" .
cp "$REPO_DIR/backend/limiter.py" .
cp "$REPO_DIR/backend/logging_config.py" .
cp "$REPO_DIR/backend/schemas.py" .
cp "$REPO_DIR/backend/requirements.lock" .
cp "$REPO_DIR/backend/requirements.txt" .
cp "$REPO_DIR/backend/.dockerignore" .

# Copy model artifacts (v1, v2, v3 + angle-free XGBoost)
mkdir -p models
cp "$REPO_DIR/backend/models/sar_classifier.onnx" models/
cp "$REPO_DIR/backend/models/v2_config.json" models/
cp "$REPO_DIR/backend/models/sar_effv2s_v2.onnx" models/
cp "$REPO_DIR/backend/models/sar_small_cnn_v2.onnx" models/
cp "$REPO_DIR/backend/models/v3_config.json" models/
cp "$REPO_DIR/backend/models/xgb_baseline_v3.json" models/
cp "$REPO_DIR/backend/models/xgb_metadata_v3.json" models/
cp "$REPO_DIR/backend/models/sar_densenet121_crop45_v3.onnx" models/
cp "$REPO_DIR/backend/models/sar_small_cnn_raw_v3_fold"*.onnx models/
# Tracked as 53.2 MB FP16w in main repo (and via Git LFS on HF Spaces); omit only if preferring v2 fallback:
cp "$REPO_DIR/backend/models/sar_convnext_tiny_v3.onnx" models/
# Optional: copy Keras model if Grad-CAM explainability is desired on v1
cp "$REPO_DIR/backend/models/best_resnet_fusion.keras" models/

# Copy Space configuration files from deploy/hf-space/
cp "$REPO_DIR/deploy/hf-space/Dockerfile" ./Dockerfile
cp "$REPO_DIR/deploy/hf-space/README.md" ./README.md
cp "$REPO_DIR/deploy/hf-space/.gitattributes" ./.gitattributes
```

**On Windows (PowerShell):**
```powershell
$REPO_DIR = "..\sar-classifier-app"

Copy-Item -Recurse "$REPO_DIR\backend\routers" .
Copy-Item -Recurse "$REPO_DIR\backend\preprocessing" .
New-Item -ItemType Directory -Force -Path data
Copy-Item "$REPO_DIR\backend\main.py" .
Copy-Item "$REPO_DIR\backend\inference.py" .
Copy-Item "$REPO_DIR\backend\inference_v2.py" .
Copy-Item "$REPO_DIR\backend\inference_v3.py" .
Copy-Item "$REPO_DIR\backend\gradcam.py" .
Copy-Item "$REPO_DIR\backend\xgb_inference.py" .
Copy-Item "$REPO_DIR\backend\xgboost_service.py" .
Copy-Item "$REPO_DIR\backend\history.py" .
Copy-Item "$REPO_DIR\backend\limiter.py" .
Copy-Item "$REPO_DIR\backend\logging_config.py" .
Copy-Item "$REPO_DIR\backend\schemas.py" .
Copy-Item "$REPO_DIR\backend\requirements.lock" .
Copy-Item "$REPO_DIR\backend\requirements.txt" .
Copy-Item "$REPO_DIR\backend\.dockerignore" .

New-Item -ItemType Directory -Force -Path models
Copy-Item "$REPO_DIR\backend\models\sar_classifier.onnx" models\
Copy-Item "$REPO_DIR\backend\models\v2_config.json" models\
Copy-Item "$REPO_DIR\backend\models\sar_effv2s_v2.onnx" models\
Copy-Item "$REPO_DIR\backend\models\sar_small_cnn_v2.onnx" models\
Copy-Item "$REPO_DIR\backend\models\v3_config.json" models\
Copy-Item "$REPO_DIR\backend\models\xgb_baseline_v3.json" models\
Copy-Item "$REPO_DIR\backend\models\xgb_metadata_v3.json" models\
Copy-Item "$REPO_DIR\backend\models\sar_densenet121_crop45_v3.onnx" models\
Copy-Item "$REPO_DIR\backend\models\sar_small_cnn_raw_v3_fold*.onnx" models\
# Tracked as 53.2 MB FP16w in main repo (and via Git LFS on HF Spaces); omit only if preferring v2 fallback:
Copy-Item "$REPO_DIR\backend\models\sar_convnext_tiny_v3.onnx" models\
# Optional: copy Keras model if Grad-CAM explainability is desired on v1
Copy-Item "$REPO_DIR\backend\models\best_resnet_fusion.keras" models\

Copy-Item "$REPO_DIR\deploy\hf-space\Dockerfile" .\Dockerfile
Copy-Item "$REPO_DIR\deploy\hf-space\README.md" .\README.md
Copy-Item "$REPO_DIR\deploy\hf-space\.gitattributes" .\.gitattributes
```

### Step 3: Initialize Git LFS & Repository

In `sar-classifier-space`:

```bash
# 1. Initialize Git repository
git init

# 2. Install Git LFS hooks in the staging repo
git lfs install

# 3. Verify .gitattributes tracks model weights
git add .gitattributes
git add models/*.onnx models/*.keras
git status
# The *.onnx (and *.keras) files should be tracked via Git LFS
```

### Step 4: Create Hugging Face Space & Add Remote

1. Go to [Hugging Face](https://huggingface.co/new-space).
2. Create a new Space:
   - **Space name**: e.g., `sar-classifier-backend`
   - **License**: MIT or Apache 2.0
   - **SDK**: Select **Docker** (Blank)
   - **Visibility**: Public or Private
3. Copy the Space Git remote URL: `https://huggingface.co/spaces/<your-username>/<space-name>`
4. Add the remote in your terminal:

```bash
git remote add space https://huggingface.co/spaces/<your-username>/<space-name>
```

### Step 5: Commit and Push

```bash
# Stage all files
git add .

# Create deployment commit
git commit -m "Deploy SAR Classifier backend to Hugging Face Spaces"

# Push to Hugging Face Space (main branch)
git push --set-upstream space main
```

> [!NOTE]
> When prompted for Git credentials by Hugging Face:
> - **Username**: Your Hugging Face username.
> - **Password**: A Hugging Face **User Access Token** with `write` permission (generated at https://huggingface.co/settings/tokens). Do not write this token into any file.

Once pushed, Hugging Face will automatically build the Docker container and start the service on port 7860. You can monitor the build logs directly in the Space "Logs" tab.
