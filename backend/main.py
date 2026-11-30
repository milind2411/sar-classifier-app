"""
SAR Vessel/Iceberg Classifier API — FastAPI entrypoint.

Run locally with:
    uvicorn main:app --reload --port 8000

Then visit http://localhost:8000/docs for interactive API docs.
"""

import asyncio
import gc
import os
import sys
from contextlib import asynccontextmanager

# Avoid OpenBLAS multi-thread virtual-memory exhaustion during startup on low-commit Windows hosts
# unless the caller explicitly configured OPENBLAS_NUM_THREADS.
if sys.platform == "win32":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from logging_config import setup_logging, get_logger
from routers import predict as predict_router
from routers import samples as samples_router
from routers import scene as scene_router
from gradcam import GradCamService
from inference import SARClassifier
from inference_v2 import SARClassifierV2
from inference_v3 import SARClassifierV3
from limiter import limiter
from ort_utils import get_model_swap_lock, is_low_memory_mode, release_memory
from schemas import HealthResponse

# Initialize structured logging to stdout
setup_logging()
logger = get_logger("main")


def _prewarm_gradcam():
    """Background task to load TensorFlow and Keras model without blocking startup."""
    try:
        GradCamService._ensure_loaded()
        logger.info("[Grad-CAM] Background pre-warming finished.")
    except ImportError:
        logger.info("Grad-CAM disabled: TensorFlow runtime not installed (use /api/predict/explain-v3)")
    except FileNotFoundError:
        logger.info("Grad-CAM disabled: model file not found")
    except Exception as e:
        logger.error("[Grad-CAM] Background pre-warming failed: %s", e, exc_info=True)


def _prewarm_v2():
    """Load the v2 ONNX ensemble in the background. A missing file only disables v2."""
    try:
        SARClassifierV2.load()
        logger.info("[v2] ensemble loaded")
    except FileNotFoundError:
        logger.info("v2 ensemble disabled: model files not found")
    except Exception as e:
        logger.error("[v2] loading failed: %s", e, exc_info=True)


def _prewarm_v3():
    """Load the v3 hybrid ensemble in the background when v3 artifacts are available."""
    try:
        SARClassifierV3.load()
        logger.info("[v3] ensemble loaded")
    except FileNotFoundError:
        logger.info("v3 ensemble disabled: model files not found")
    except Exception as e:
        logger.error("[v3] loading failed: %s", e, exc_info=True)


def _prewarm_models():
    """Serialize ONNX and TensorFlow pre-warming to prevent concurrent startup memory spikes."""
    with get_model_swap_lock():
        if is_low_memory_mode():
            try:
                SARClassifierV3.load(lite=True)
                logger.info("[v3-lite] ensemble loaded (low-memory startup)")
            except FileNotFoundError:
                logger.info("v3-lite ensemble disabled: model files not found")
            except Exception as e:
                logger.error("[v3-lite] loading failed: %s", e, exc_info=True)
            release_memory()
            return
        _prewarm_v2()
        _prewarm_v3()
        _prewarm_gradcam()
        gc.collect()
        release_memory()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Pre-warm ONNX models first, then Grad-CAM sequentially in a background thread
    loop = asyncio.get_event_loop()
    loop.run_in_executor(None, _prewarm_models)
    yield


app = FastAPI(
    title="SAR Vessel/Iceberg Classifier API",
    description="Dual-branch ResNet50 SAR classifier — ship vs iceberg detection from Sentinel-1 chips.",
    version="1.0.0",
    lifespan=lifespan,
)

def _custom_rate_limit_handler(request: Request, exc: RateLimitExceeded):
    """Log rate limit rejections as WARNING with endpoint details (anonymized/no raw IP)."""
    logger.warning("Rate limit exceeded on endpoint: %s (limit: %s)", request.url.path, exc.detail)
    response = _rate_limit_exceeded_handler(request, exc)
    return JSONResponse(
        status_code=429,
        content={"detail": f"Rate limit exceeded: {exc.detail}"},
        headers=dict(response.headers),
    )


async def _custom_validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Sanitize validation error messages to:
    1. Avoid echoing massive band arrays (e.g. 5625 floats) back in the response.
    2. Prevent Starlette JSONResponse crashes (ValueError) on non-compliant floats (NaN/Inf) in 'input'.
    3. Return clean, descriptive 422 error details.
    """
    sanitized_errors = []
    for error in exc.errors():
        err_dict = {k: v for k, v in error.items() if k != "input"}
        sanitized_errors.append(err_dict)
    encoded = jsonable_encoder(sanitized_errors)
    logger.warning("Validation error on %s %s: %s", request.method, request.url.path, encoded)
    return JSONResponse(status_code=422, content={"detail": encoded})

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _custom_rate_limit_handler)
app.add_exception_handler(RequestValidationError, _custom_validation_exception_handler)
app.add_middleware(SlowAPIMiddleware)


class DynamicProxyHeadersMiddleware:
    """
    ASGI middleware that dynamically checks the FORWARDED_ALLOW_IPS environment variable.
    When FORWARDED_ALLOW_IPS is set (e.g. '*' or a comma-separated list of trusted proxy IPs/CIDRs),
    uvicorn's ProxyHeadersMiddleware processes X-Forwarded-For and X-Forwarded-Proto headers to rewrite
    scope['client'] and scope['scheme'].
    When FORWARDED_ALLOW_IPS is unset or empty (the default), no forwarded headers are trusted,
    leaving client address rewriting disabled to prevent header spoofing and keep local behavior unchanged.
    """

    def __init__(self, app):
        self.app = app
        self._cached_env = None
        self._middleware = None

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            return await self.app(scope, receive, send)

        env_val = os.getenv("FORWARDED_ALLOW_IPS", "").strip()
        if not env_val:
            return await self.app(scope, receive, send)

        if env_val != self._cached_env:
            self._cached_env = env_val
            from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

            trusted = [h.strip() for h in env_val.split(",") if h.strip()] if env_val != "*" else "*"
            self._middleware = ProxyHeadersMiddleware(self.app, trusted_hosts=trusted)

        return await self._middleware(scope, receive, send)


app.add_middleware(DynamicProxyHeadersMiddleware)


@app.middleware("http")
async def log_errors_middleware(request: Request, call_next):
    """Capture and log 4xx client errors as WARNING and 5xx server errors as ERROR."""
    response = await call_next(request)
    if response.status_code >= 500:
        logger.error("HTTP %d server error on %s %s", response.status_code, request.method, request.url.path)
    elif response.status_code >= 400 and response.status_code != 429:
        logger.warning("HTTP %d client error on %s %s", response.status_code, request.method, request.url.path)
    return response


# CORS: Configurable via ALLOWED_ORIGINS env var (comma-separated list of origins).
# Defaults to standard local development frontend ports (Vite 5173, React 3000).
# In production, set ALLOWED_ORIGINS to the real deployed frontend domain(s).
raw_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:5173,http://localhost:3000")
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(predict_router.router, prefix="/api", tags=["prediction"])
app.include_router(samples_router.router, prefix="/api", tags=["datasets"])
app.include_router(scene_router.router, prefix="/api", tags=["scene"])


@app.get("/health", response_model=HealthResponse, tags=["meta"])
@app.get("/api/health", response_model=HealthResponse, tags=["meta"])
def health():
    return {
        "status": "ok",
        "default_model": predict_router.resolve_default_model(),
        "v3_available": SARClassifierV3.is_available(),
        "samples_available": samples_router.are_samples_available(),
        "models_loaded": {
            "v1": SARClassifier._session is not None,
            "v2": SARClassifierV2._sessions is not None,
            "v3": SARClassifierV3._sessions is not None,
        },
    }
