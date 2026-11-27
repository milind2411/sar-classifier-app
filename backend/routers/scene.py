"""
Full-Scene Ingestion & CFAR Prescreener Router
==============================================

Endpoints:
    POST /api/scene/ingest  (and alias /api/scene/detect)
        Upload a dual-polarization SAR scene (.npz, .json, or GeoTIFF .tif/.tiff),
        run CA-CFAR prescreening (with bright-ship sidelobe suppression & optional
        land masking), extract 75×75 chips, and return SceneManifest metadata.
"""

from __future__ import annotations

import io
import json
import math
import os
import pathlib
from typing import Optional
import uuid

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from schemas import SceneManifest, CFARTarget
from preprocessing.cfar_prescreener import _linear_to_db, detect_targets
from logging_config import get_logger, safe_log_filename

logger = get_logger("router.scene")

router = APIRouter()

MAX_SCENE_BYTES = 50 * 1024 * 1024   # 50 MB
MAX_SCENE_DIM = 4000                  # pixels per axis
MIN_SCENE_DIM = 75                    # at least one chip-sized


def _parse_geotiff_georef_from_tags(
    tags, height: int, width: int
) -> tuple[float, Optional[list[float]], Optional[str]]:
    """
    Extract ground pixel spacing (meters), bounding box, and CRS string from
    standard GeoTIFF IFD tags without requiring GDAL/rasterio.
    """
    model_type = None
    crs_label = None
    geokey_tag = tags.get(34735)
    if geokey_tag is not None:
        try:
            keys = list(geokey_tag.value)
            if len(keys) >= 4:
                num_keys = int(keys[3])
                for k_idx in range(num_keys):
                    offset = 4 + k_idx * 4
                    if offset + 3 >= len(keys):
                        break
                    key_id, _loc, _cnt, val_off = keys[offset : offset + 4]
                    if key_id == 1024:
                        model_type = int(val_off)
                    elif key_id in (3072, 2048) and int(val_off) not in (0, 32767):
                        crs_label = f"EPSG:{int(val_off)}"
        except Exception:
            pass

    sx = sy = None
    scale_tag = tags.get(33550)
    if scale_tag is not None:
        try:
            vals = list(scale_tag.value)
            if len(vals) >= 2 and vals[0] > 0 and vals[1] > 0:
                sx = float(vals[0])
                sy = float(vals[1])
        except Exception:
            pass

    tie_vals = None
    tie_tag = tags.get(33922)
    if tie_tag is not None:
        try:
            tv = list(tie_tag.value)
            if len(tv) >= 6:
                tie_vals = tuple(float(v) for v in tv[:6])
        except Exception:
            pass

    xform_vals = None
    xform_tag = tags.get(34264)
    if xform_tag is not None:
        try:
            xf = list(xform_tag.value)
            if len(xf) >= 8:
                xform_vals = xf
                if sx is None:
                    sx = math.hypot(float(xf[0]), float(xf[4]))
                if sy is None:
                    sy = math.hypot(float(xf[1]), float(xf[5]))
        except Exception:
            pass

    bounds: Optional[list[float]] = None
    center_lat = 45.0
    if sx is not None and sy is not None:
        if tie_vals is not None:
            i0, j0, _k0, x0, y0, _z0 = tie_vals
            x_min = x0 - i0 * sx
            y_max = y0 + j0 * sy
            x_max = x_min + width * sx
            y_min = y_max - height * sy
            bounds = [round(x_min, 6), round(y_min, 6), round(x_max, 6), round(y_max, 6)]
            center_lat = 0.5 * (y_min + y_max)
        elif xform_vals is not None:
            x_origin = float(xform_vals[3])
            y_origin = float(xform_vals[7])
            x_max = x_origin + width * float(xform_vals[0])
            y_other = y_origin + height * float(xform_vals[5])
            bounds = [
                round(min(x_origin, x_max), 6),
                round(min(y_origin, y_other), 6),
                round(max(x_origin, x_max), 6),
                round(max(y_origin, y_other), 6),
            ]
            center_lat = 0.5 * (bounds[1] + bounds[3])

    pixel_spacing_m = 10.0
    if sx is not None and sy is not None:
        is_geographic = (
            model_type == 2
            or (
                model_type != 1
                and sx < 0.05
                and sy < 0.05
                and (bounds is None or (abs(bounds[0]) <= 180.0 and abs(bounds[3]) <= 90.0))
            )
        )
        if is_geographic:
            m_per_deg_lat = 111132.9
            m_per_deg_lon = max(1000.0, 111320.0 * math.cos(math.radians(center_lat)))
            pixel_spacing_m = 0.5 * (abs(sx) * m_per_deg_lon + abs(sy) * m_per_deg_lat)
        else:
            pixel_spacing_m = 0.5 * (abs(sx) + abs(sy))

    return round(float(pixel_spacing_m), 3), bounds, crs_label


def _extract_geotiff_bands(raw_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normalize a loaded multi-band TIFF numpy array into two 2-D float32 bands."""
    if raw_arr.ndim != 3:
        raise HTTPException(
            status_code=422,
            detail=f"GeoTIFF must contain 2 bands (HH and HV), got array shape {raw_arr.shape}.",
        )
    if raw_arr.shape[0] in (2, 3, 4) and raw_arr.shape[0] < raw_arr.shape[1]:
        b1, b2 = raw_arr[0], raw_arr[1]
    elif raw_arr.shape[-1] in (2, 3, 4) and raw_arr.shape[-1] < raw_arr.shape[0]:
        b1, b2 = raw_arr[..., 0], raw_arr[..., 1]
    else:
        raise HTTPException(
            status_code=422,
            detail=f"Unsupported GeoTIFF band axis layout: {raw_arr.shape}.",
        )
    return np.asarray(b1, dtype=np.float32), np.asarray(b2, dtype=np.float32)


def _load_geotiff_arrays(
    contents: bytes, default_inc_angle: float
) -> tuple[np.ndarray, np.ndarray, float, Optional[np.ndarray], float, Optional[list[float]], Optional[str]]:
    """
    Decode a dual-band GeoTIFF via `tifffile` (or `rasterio` optional fallback),
    converting linear non-negative DN/intensity safely to dB.
    """
    inc_angle = float(default_inc_angle)
    pixel_spacing_m = 10.0
    bounds: Optional[list[float]] = None
    crs_label: Optional[str] = None

    try:
        import tifffile

        with tifffile.TiffFile(io.BytesIO(contents)) as tif:
            page0 = tif.pages[0]
            if len(tif.pages) >= 2 and tif.pages[0].ndim == 2 and tif.pages[1].ndim == 2:
                b1 = np.asarray(tif.pages[0].asarray(), dtype=np.float32)
                b2 = np.asarray(tif.pages[1].asarray(), dtype=np.float32)
            else:
                arr = tif.asarray()
                b1, b2 = _extract_geotiff_bands(arr)

            pixel_spacing_m, bounds, crs_label = _parse_geotiff_georef_from_tags(
                page0.tags, b1.shape[0], b1.shape[1]
            )
            desc_tag = page0.tags.get(270)
            if desc_tag is not None and isinstance(desc_tag.value, str) and desc_tag.value.strip().startswith("{"):
                try:
                    meta = json.loads(desc_tag.value)
                    if "inc_angle" in meta:
                        inc_angle = float(meta["inc_angle"])
                except Exception:
                    pass
    except ImportError:
        try:
            import rasterio

            with rasterio.MemoryFile(contents) as mem:
                with mem.open() as src:
                    if src.count < 2:
                        raise HTTPException(
                            status_code=422,
                            detail=f"GeoTIFF must contain at least 2 bands, got {src.count}.",
                        )
                    b1 = src.read(1).astype(np.float32)
                    b2 = src.read(2).astype(np.float32)
                    res_x, res_y = src.res
                    bounds = [round(float(v), 6) for v in src.bounds]
                    crs_label = str(src.crs) if src.crs else None
                    if src.crs and src.crs.is_geographic:
                        center_lat = 0.5 * (src.bounds.bottom + src.bounds.top)
                        m_lon = max(1000.0, 111320.0 * math.cos(math.radians(center_lat)))
                        pixel_spacing_m = round(0.5 * (abs(res_x) * m_lon + abs(res_y) * 111132.9), 3)
                    else:
                        pixel_spacing_m = round(0.5 * (abs(res_x) + abs(res_y)), 3)
        except ImportError as exc:
            raise HTTPException(
                status_code=503,
                detail="GeoTIFF support requires 'tifffile' or 'rasterio' on the server.",
            ) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to parse GeoTIFF: {exc}")

    # Convert linear DN / non-negative intensity safely to dB for both CFAR and classifiers.
    finite_b1 = b1[np.isfinite(b1)]
    finite_b2 = b2[np.isfinite(b2)]
    if finite_b1.size > 0 and float(finite_b1.min()) >= 0.0:
        b1 = _linear_to_db(b1).astype(np.float32)
    if finite_b2.size > 0 and float(finite_b2.min()) >= 0.0:
        b2 = _linear_to_db(b2).astype(np.float32)

    return b1, b2, inc_angle, None, pixel_spacing_m, bounds, crs_label


def _load_scene_arrays(
    contents: bytes, ext: str, default_inc_angle: float = 39.0
) -> tuple[np.ndarray, np.ndarray, float, Optional[np.ndarray], float, Optional[list[float]], Optional[str], bool]:
    """
    Parse raw file bytes into (band_1, band_2, inc_angle, land_mask, pixel_spacing_m, bounds, crs, input_is_db).
    """
    if ext in (".tif", ".tiff"):
        b1, b2, inc_angle, land_mask, px_m, bounds, crs = _load_geotiff_arrays(
            contents, default_inc_angle
        )
        input_is_db = True
    else:
        if ext == ".npz":
            try:
                with np.load(io.BytesIO(contents), allow_pickle=False) as npz:
                    data = {k: npz[k] for k in npz.files}
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Failed to parse .npz: {exc}")
        else:
            try:
                data = json.loads(contents.decode("utf-8"))
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Failed to parse JSON: {exc}")

        for key in ("band_1", "band_2", "inc_angle"):
            if key not in data:
                raise HTTPException(status_code=422, detail=f"Missing required field: '{key}'")

        try:
            inc_angle = (
                float(data["inc_angle"])
                if not hasattr(data["inc_angle"], "__len__")
                else float(np.asarray(data["inc_angle"]).flat[0])
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid inc_angle: {exc}")

        def _to_2d(arr_raw, name: str, dtype=np.float32) -> np.ndarray:
            try:
                arr = np.asarray(arr_raw, dtype=dtype)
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
        land_mask = _to_2d(data["land_mask"], "land_mask", dtype=bool) if "land_mask" in data else None
        px_m = float(data["pixel_spacing_m"]) if "pixel_spacing_m" in data else 10.0
        bounds = None
        crs = None
        input_is_db = False

    if not (0.0 <= inc_angle <= 90.0):
        raise HTTPException(
            status_code=422,
            detail=f"inc_angle {inc_angle} out of range [0, 90] degrees",
        )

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

    return b1, b2, inc_angle, land_mask, px_m, bounds, crs, input_is_db


@router.post(
    "/scene/ingest",
    response_model=SceneManifest,
    summary="Full-Scene Ingestion & CFAR Prescreening",
    tags=["scene"],
)
@router.post(
    "/scene/detect",
    response_model=SceneManifest,
    summary="Full-Scene Ingestion & CFAR Prescreening (GeoTIFF alias)",
    tags=["scene"],
)
async def ingest_scene(
    file: UploadFile = File(..., description="Full SAR scene as .npz, .json, .tif, or .tiff"),
    tile_size: int = 75,
    overlap: float = 0.5,
    guard_size: int = 3,
    train_size: int = 8,
    threshold_factor: float = 14.0,
    min_snr_db: float = 3.0,
    max_targets: int = 100,
    suppress_sidelobes: bool = True,
    inc_angle: float = 39.0,
):
    raw_name = os.path.basename((file.filename or "").replace("\\", "/"))
    safe_filename = safe_log_filename(file.filename)
    ext = pathlib.Path(raw_name).suffix.lower()
    if ext not in (".npz", ".json", ".tif", ".tiff"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{ext}'. Supported: .npz, .json, .tif, .tiff",
        )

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

    try:
        contents = await file.read()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to read upload: {exc}")

    logger.info(
        "Scene ingestion request: file='%s' ext='%s' size=%d bytes",
        safe_filename, ext, len(contents),
    )

    band1, band2, resolved_angle, land_mask, pixel_spacing_m, scene_bounds, crs_label, input_is_db = (
        await run_in_threadpool(_load_scene_arrays, contents, ext, inc_angle)
    )
    scene_rows, scene_cols = band1.shape
    logger.info(
        "Scene loaded: %d×%d px, px_spacing=%.2fm, inc_angle=%.2f°, is_db=%s",
        scene_rows, scene_cols, pixel_spacing_m, resolved_angle, input_is_db,
    )

    try:
        raw_targets = await run_in_threadpool(
            detect_targets,
            scene_band1=band1,
            scene_band2=band2,
            tile_size=tile_size,
            overlap=overlap,
            guard_size=guard_size,
            train_size=train_size,
            threshold_factor=threshold_factor,
            min_snr_db=min_snr_db,
            max_targets=max_targets,
            suppress_sidelobes=suppress_sidelobes,
            land_mask=land_mask,
            pixel_spacing_m=pixel_spacing_m,
            input_is_db=input_is_db,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("CFAR prescreening failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"CFAR prescreening failed: {exc}")

    scene_id = str(uuid.uuid4())
    targets = [
        CFARTarget(
            target_id=f"T{idx + 1:03d}",
            inc_angle=resolved_angle,
            **t,
        )
        for idx, t in enumerate(raw_targets)
    ]

    return SceneManifest(
        scene_id=scene_id,
        scene_rows=scene_rows,
        scene_cols=scene_cols,
        pixel_spacing_m=pixel_spacing_m,
        scene_bounds=scene_bounds,
        crs=crs_label,
        tile_size=tile_size,
        overlap=overlap,
        cfar_guard_size=guard_size,
        cfar_train_size=train_size,
        cfar_threshold_factor=threshold_factor,
        num_detections=len(raw_targets),
        targets=targets,
    )
