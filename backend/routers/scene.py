"""
Full-Scene Ingestion & CFAR Prescreener Router — Phase 22
==========================================================

Endpoints:
    POST /api/scene/ingest   — Upload a full SAR scene (.npz or .json),
                               run CA-CFAR prescreening, extract 75×75 chips,
                               and return a SceneManifest with detected targets.

Scene payload format (either .npz or JSON with these keys):
    band_1      : float32 2-D array — HH backscatter (linearised power), shape (H, W)
    band_2      : float32 2-D array — HV backscatter (linearised power), shape (H, W)
    inc_angle   : float — scene incidence angle in degrees

Limits:
    - Maximum file size: 50 MB (large scenes may be several megabytes)
    - Maximum scene dimension: 4000 × 4000 px
    - Maximum targets returned: 100 (CFAR + NMS)
"""

from __future__ import annotations

import io
import json
import os
import pathlib
import uuid

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from schemas import SceneManifest, CFARTarget
from preprocessing.cfar_prescreener import cfar_prescreener, generate_tiles
from logging_config import get_logger, safe_log_filename

logger = get_logger("router.scene")

router = APIRouter()

MAX_SCENE_BYTES = 50 * 1024 * 1024   # 50 MB
MAX_SCENE_DIM = 4000                  # pixels per axis
MIN_SCENE_DIM = 75                    # at least one chip-sized


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _load_scene_arrays(contents: bytes, ext: str) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Parse raw file bytes into (band_1 2-D, band_2 2-D, inc_angle).

    Supports:
        .npz  — NumPy archive; keys must be 'band_1', 'band_2', 'inc_angle'.
                band_1 / band_2 may be stored as flat (H*W,) or 2-D (H, W).
        .json — JSON object with the same keys (band_1/band_2 as nested lists).

    Raises:
        HTTPException 400/422 for any parse or validation failure.
    """
    if ext == ".npz":
        try:
            with np.load(io.BytesIO(contents), allow_pickle=False) as npz:
                data = {k: npz[k] for k in npz.files}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse .npz: {exc}")
    else:  # .json
        try:
            data = json.loads(contents.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to parse JSON: {exc}")

    for key in ("band_1", "band_2", "inc_angle"):
        if key not in data:
            raise HTTPException(status_code=422, detail=f"Missing required field: '{key}'")

    try:
        inc_angle = float(data["inc_angle"]) if not hasattr(data["inc_angle"], "__len__") \
            else float(np.asarray(data["inc_angle"]).flat[0])
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Invalid inc_angle: {exc}")

    if not (0.0 <= inc_angle <= 90.0):
        raise HTTPException(
            status_code=422,
            detail=f"inc_angle {inc_angle} out of range [0, 90] degrees",
        )

    def _to_2d(arr_raw, name: str) -> np.ndarray:
        try:
            arr = np.asarray(arr_raw, dtype=np.float32)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid {name}: {exc}")

        if arr.ndim == 1:
            side = int(arr.size ** 0.5 + 0.5)
            if side * side != arr.size:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"{name} is 1-D with {arr.size} elements, which is not a perfect square. "
                        "Provide a 2-D array or a flat square array."
                    ),
                )
            arr = arr.reshape(side, side)

        if arr.ndim != 2:
            raise HTTPException(
                status_code=422,
                detail=f"{name} must be 2-D, got shape {arr.shape}",
            )
        return arr

    b1 = _to_2d(data["band_1"], "band_1")
    b2 = _to_2d(data["band_2"], "band_2")

    if b1.shape != b2.shape:
        raise HTTPException(
            status_code=422,
            detail=f"band_1 shape {b1.shape} ≠ band_2 shape {b2.shape}",
        )

    H, W = b1.shape
    if H < MIN_SCENE_DIM or W < MIN_SCENE_DIM:
        raise HTTPException(
            status_code=422,
            detail=f"Scene ({H}×{W}) is too small; minimum is {MIN_SCENE_DIM}×{MIN_SCENE_DIM} px.",
        )
    if H > MAX_SCENE_DIM or W > MAX_SCENE_DIM:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Scene ({H}×{W}) exceeds maximum allowed dimension of "
                f"{MAX_SCENE_DIM}×{MAX_SCENE_DIM} px."
            ),
        )

    return b1, b2, inc_angle


# ─── Endpoint ─────────────────────────────────────────────────────────────────

@router.post(
    "/scene/ingest",
    response_model=SceneManifest,
    summary="Full-Scene Ingestion & CFAR Prescreening",
    description=(
        "Upload a full Sentinel-1 SAR scene (.npz or .json) and receive a manifest "
        "of CFAR-detected targets with extracted 75×75 chip arrays ready for "
        "classification.\n\n"
        "**Parameters (query)**:\n"
        "- `tile_size` (int, default 75): chip extraction size\n"
        "- `overlap` (float 0–0.99, default 0.5): sliding-window tile overlap\n"
        "- `guard_size` (int, default 3): CA-CFAR guard half-window\n"
        "- `train_size` (int, default 8): CA-CFAR training half-window\n"
        "- `threshold_factor` (float, default 14.0): detection threshold above "
        "clutter in dB\n"
        "- `min_snr_db` (float, default 3.0): minimum CFAR SNR to retain a detection\n"
        "- `max_targets` (int, default 100): maximum targets returned\n"
    ),
    tags=["scene"],
)
async def ingest_scene(
    file: UploadFile = File(..., description="Full SAR scene as .npz or .json"),
    tile_size: int = 75,
    overlap: float = 0.5,
    guard_size: int = 3,
    train_size: int = 8,
    threshold_factor: float = 14.0,
    min_snr_db: float = 3.0,
    max_targets: int = 100,
):
    # ── Validate file extension ──────────────────────────────────────────────
    raw_name = os.path.basename((file.filename or "").replace("\\", "/"))
    safe_filename = safe_log_filename(file.filename)
    ext = pathlib.Path(raw_name).suffix.lower()
    if ext not in (".npz", ".json"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Supported: .npz, .json",
        )

    # ── Validate query parameters ────────────────────────────────────────────
    if tile_size != 75:
        raise HTTPException(status_code=422, detail="tile_size must be 75 (model input size)")
    if not (0.0 <= overlap < 1.0):
        raise HTTPException(status_code=422, detail="overlap must be in [0, 1)")
    if guard_size < 1 or train_size < 1:
        raise HTTPException(status_code=422, detail="guard_size and train_size must be ≥ 1")
    if threshold_factor <= 0:
        raise HTTPException(status_code=422, detail="threshold_factor must be > 0")
    if max_targets < 1 or max_targets > 200:
        raise HTTPException(status_code=422, detail="max_targets must be in [1, 200]")

    # ── Size check before buffering ──────────────────────────────────────────
    file_size = file.size
    if file_size is None:
        file.file.seek(0, 2)
        file_size = file.file.tell()
        file.file.seek(0)
    if file_size > MAX_SCENE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                f"File size {file_size:,} bytes exceeds maximum allowed "
                f"{MAX_SCENE_BYTES:,} bytes (50 MB)."
            ),
        )

    # ── Read payload ─────────────────────────────────────────────────────────
    try:
        contents = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read upload: {exc}")

    logger.info(
        "Scene ingestion request: file='%s' ext='%s' size=%d bytes",
        safe_filename, ext, len(contents),
    )

    # ── Parse arrays & run CFAR off event loop ───────────────────────────────
    band1, band2, inc_angle = await run_in_threadpool(_load_scene_arrays, contents, ext)
    scene_rows, scene_cols = band1.shape
    logger.info("Scene loaded: %d×%d px, inc_angle=%.2f°", scene_rows, scene_cols, inc_angle)

    try:
        raw_targets = await run_in_threadpool(
            cfar_prescreener,
            scene_band1=band1,
            scene_band2=band2,
            tile_size=tile_size,
            overlap=overlap,
            guard_size=guard_size,
            train_size=train_size,
            threshold_factor=threshold_factor,
            min_snr_db=min_snr_db,
            max_targets=max_targets,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("CFAR prescreening failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"CFAR prescreening failed: {exc}")

    logger.info("CFAR detected %d targets in scene '%s'", len(raw_targets), safe_filename)

    # ── Assemble scene manifest ──────────────────────────────────────────────
    scene_id = str(uuid.uuid4())
    targets = [
        CFARTarget(
            target_id=f"T{idx + 1:03d}",
            inc_angle=inc_angle,
            **t,
        )
        for idx, t in enumerate(raw_targets)
    ]

    manifest = SceneManifest(
        scene_id=scene_id,
        scene_rows=scene_rows,
        scene_cols=scene_cols,
        tile_size=tile_size,
        overlap=overlap,
        cfar_guard_size=guard_size,
        cfar_train_size=train_size,
        cfar_threshold_factor=threshold_factor,
        num_detections=len(raw_targets),
        targets=targets,
    )

    logger.info(
        "Scene manifest assembled: scene_id=%s, %d targets",
        scene_id, len(targets),
    )
    return manifest
