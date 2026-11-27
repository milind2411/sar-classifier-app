"""
CFAR Prescreener for Full-Scene SAR Ingestion
==============================================

Implements Cell-Averaging CFAR (CA-CFAR) clutter-anomaly prescreening on a 2-D
SAR raster with bright-ship sidelobe suppression and optional coastal land
masking before deep classification.

Pipeline:
    1. Sliding-window tile generator  →  (row, col, chip_rows, chip_cols)
    2. Optional coastal land masking  →  land pixels set to NaN & excluded
    3. Per-pixel CA-CFAR detection    →  binary detection map
    4. Sidelobe cross-arm suppression →  suppress decaying ±15 px arms < peak - 12 dB
    5. Cluster centroid & metric extraction
    6. Non-maximum suppression & 75×75 chip extraction
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import label, uniform_filter

logger = logging.getLogger(__name__)

CHIP_SIZE = 75  # Must match sar_preprocessing.CHIP_SIZE


@dataclass
class SceneTile:
    """A single sliding-window tile position within the full scene."""

    row: int
    col: int
    chip_rows: int = CHIP_SIZE
    chip_cols: int = CHIP_SIZE


@dataclass
class CFARDetection:
    """A raw CA-CFAR detection before chip extraction and deduplication."""

    row: int
    col: int
    center_row: int
    center_col: int
    cfar_snr_db: float
    area_px: int = 0
    estimated_length_m: Optional[float] = None
    estimated_area_m2: Optional[float] = None


def generate_tiles(
    scene_rows: int,
    scene_cols: int,
    tile_size: int = CHIP_SIZE,
    overlap: float = 0.5,
) -> List[SceneTile]:
    """Generate non-boundary-exceeding sliding-window tile positions across the scene."""
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")

    stride = max(1, int(tile_size * (1.0 - overlap)))
    tiles: List[SceneTile] = []

    rows = range(0, max(1, scene_rows - tile_size + 1), stride)
    cols = range(0, max(1, scene_cols - tile_size + 1), stride)

    for r in rows:
        for c in cols:
            tiles.append(SceneTile(row=r, col=c))

    return tiles


def _linear_to_db(arr: np.ndarray) -> np.ndarray:
    """Convert linear backscatter power to dB, preserving NaNs and clipping floor to -50 dB."""
    arr_f = np.asarray(arr, dtype=np.float64)
    nan_mask = np.isnan(arr_f)
    with np.errstate(divide="ignore", invalid="ignore"):
        safe = np.where(nan_mask, 1.0, np.abs(arr_f) + 1e-10)
        db = 10.0 * np.log10(safe)
    db = np.clip(db, -50.0, None)
    if nan_mask.any():
        db = np.where(nan_mask, np.nan, db)
    return db


def _ca_cfar_with_clutter(
    power_db: np.ndarray,
    guard_size: int = 3,
    train_size: int = 8,
    threshold_factor: float = 14.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute NaN-safe Cell-Averaging CFAR detection map and local clutter mean (dB).

    Land-masked / NaN pixels are excluded via normalized convolution so land
    returns neither contaminate nearby ocean clutter rings nor trigger detections.
    """
    outer = 2 * (guard_size + train_size) + 1
    inner = 2 * guard_size + 1

    valid = np.isfinite(power_db)
    vals = np.where(valid, power_db, 0.0).astype(np.float64)
    weights = valid.astype(np.float64)

    outer_sum = uniform_filter(vals, size=outer, mode="reflect") * (outer ** 2)
    inner_sum = uniform_filter(vals, size=inner, mode="reflect") * (inner ** 2)

    if valid.all():
        train_pixels = float(max(outer ** 2 - inner ** 2, 1))
        clutter_mean = (outer_sum - inner_sum) / train_pixels
        detection_map = power_db > (clutter_mean + threshold_factor)
    else:
        outer_cnt = uniform_filter(weights, size=outer, mode="reflect") * (outer ** 2)
        inner_cnt = uniform_filter(weights, size=inner, mode="reflect") * (inner ** 2)
        train_cnt = outer_cnt - inner_cnt
        safe_cnt = np.maximum(train_cnt, 1e-6)
        clutter_mean = np.where(
            train_cnt >= 1.0,
            (outer_sum - inner_sum) / safe_cnt,
            -50.0,
        )
        detection_map = valid & (train_cnt >= 1.0) & (power_db > (clutter_mean + threshold_factor))

    return detection_map.astype(bool), clutter_mean


def _ca_cfar_map(
    power_db: np.ndarray,
    guard_size: int = 3,
    train_size: int = 8,
    threshold_factor: float = 14.0,
) -> np.ndarray:
    """Backward-compatible wrapper returning only the boolean CA-CFAR detection map."""
    det_map, _ = _ca_cfar_with_clutter(power_db, guard_size, train_size, threshold_factor)
    return det_map


def _suppress_cross_sidelobes(
    detection_map: np.ndarray,
    power_db: np.ndarray,
    clutter_mean_db: np.ndarray,
    peak_excess_db: float = 25.0,
    drop_below_peak_db: float = 12.0,
    arm_half_length: int = 15,
    cross_half_width: int = 2,
) -> np.ndarray:
    """
    Suppress bright-ship SAR range/azimuth sidelobes before connected-component extraction.

    For each ultra-bright metallic peak (`power_db > local_clutter_dB + 25 dB`), walks along
    the four cross-axis arms within `±15 px` and clears secondary detections whose amplitude
    falls monotonically below `peak_dB - 12 dB`.
    """
    clean_map = detection_map.copy()
    ultra_mask = clean_map & np.isfinite(power_db) & (power_db > (clutter_mean_db + peak_excess_db))
    if not ultra_mask.any():
        return clean_map

    rows_u, cols_u = np.where(ultra_mask)
    order = np.argsort(power_db[rows_u, cols_u])[::-1]
    h, w = clean_map.shape

    for idx in order:
        pr = int(rows_u[idx])
        pc = int(cols_u[idx])
        if not clean_map[pr, pc]:
            continue

        peak_db = float(power_db[pr, pc])
        cutoff_db = peak_db - drop_below_peak_db

        # Horizontal arms along azimuth/range row strips (|dr| <= cross_half_width)
        for dr in range(-cross_half_width, cross_half_width + 1):
            rr = pr + dr
            if not (0 <= rr < h):
                continue
            for step_c in (-1, 1):
                envelope_db = peak_db
                for dist in range(1, arm_half_length + 1):
                    cc = pc + step_c * dist
                    if not (0 <= cc < w):
                        break
                    if not clean_map[rr, cc]:
                        continue
                    amp = float(power_db[rr, cc])
                    if amp >= cutoff_db:
                        envelope_db = amp
                        continue
                    if amp <= envelope_db + 0.25:
                        clean_map[rr, cc] = False
                        envelope_db = amp
                    else:
                        break

        # Vertical arms along orthogonal column strips (|dc| <= cross_half_width)
        for dc in range(-cross_half_width, cross_half_width + 1):
            cc = pc + dc
            if not (0 <= cc < w):
                continue
            for step_r in (-1, 1):
                envelope_db = peak_db
                for dist in range(1, arm_half_length + 1):
                    rr = pr + step_r * dist
                    if not (0 <= rr < h):
                        break
                    if not clean_map[rr, cc]:
                        continue
                    amp = float(power_db[rr, cc])
                    if amp >= cutoff_db:
                        envelope_db = amp
                        continue
                    if amp <= envelope_db + 0.25:
                        clean_map[rr, cc] = False
                        envelope_db = amp
                    else:
                        break

    return clean_map


def _extract_centroids(
    detection_map: np.ndarray,
    power_db: np.ndarray,
    min_cluster_area: int = 4,
    pixel_spacing_m: float = 10.0,
) -> List[Tuple[int, int, float, int, float, float]]:
    """
    Label connected components and return per-cluster peak position, local SNR, and physical extent.

    Returns list of (center_row, center_col, cfar_snr_db, area_px, est_length_m, est_area_m2).
    """
    labeled, num_features = label(detection_map)
    if num_features == 0:
        return []

    valid_power = np.isfinite(power_db)
    centroids: List[Tuple[int, int, float, int, float, float]] = []

    for cluster_id in range(1, num_features + 1):
        mask = (labeled == cluster_id) & valid_power
        area = int(mask.sum())
        if area < min_cluster_area:
            continue

        rows_idx, cols_idx = np.where(mask)
        peak_idx = int(np.argmax(power_db[mask]))
        center_row = int(rows_idx[peak_idx])
        center_col = int(cols_idx[peak_idx])
        peak_power = float(power_db[center_row, center_col])

        r_min, r_max = max(0, center_row - 15), min(detection_map.shape[0], center_row + 15)
        c_min, c_max = max(0, center_col - 15), min(detection_map.shape[1], center_col + 15)
        region = power_db[r_min:r_max, c_min:c_max]
        ring_mask = (~mask[r_min:r_max, c_min:c_max]) & valid_power[r_min:r_max, c_min:c_max]
        clutter_mean = float(region[ring_mask].mean()) if ring_mask.any() else -40.0
        cfar_snr_db = round(peak_power - clutter_mean, 2)

        bbox_h = int(rows_idx.max() - rows_idx.min() + 1)
        bbox_w = int(cols_idx.max() - cols_idx.min() + 1)
        est_length_m = round(float(max(bbox_h, bbox_w) * pixel_spacing_m), 1)
        est_area_m2 = round(float(area * (pixel_spacing_m ** 2)), 1)

        centroids.append((center_row, center_col, cfar_snr_db, area, est_length_m, est_area_m2))

    return centroids


def _nms_detections(
    detections: List[CFARDetection],
    min_spacing: int = CHIP_SIZE,
) -> List[CFARDetection]:
    """Greedy non-maximum suppression keeping highest-SNR targets separated by min_spacing."""
    sorted_dets = sorted(detections, key=lambda d: d.cfar_snr_db, reverse=True)
    kept: List[CFARDetection] = []
    for det in sorted_dets:
        if all(
            ((det.center_row - kd.center_row) ** 2 + (det.center_col - kd.center_col) ** 2) ** 0.5
            >= min_spacing
            for kd in kept
        ):
            kept.append(det)
    return kept


def detect_targets(
    scene_band1: np.ndarray,
    scene_band2: np.ndarray,
    tile_size: int = CHIP_SIZE,
    overlap: float = 0.5,
    guard_size: int = 3,
    train_size: int = 8,
    threshold_factor: float = 14.0,
    min_snr_db: float = 3.0,
    max_targets: int = 100,
    suppress_sidelobes: bool = True,
    land_mask: Optional[np.ndarray] = None,
    pixel_spacing_m: float = 10.0,
    input_is_db: bool = False,
) -> List[dict]:
    """
    Full CA-CFAR prescreening pipeline for a 2-D dual-polarization SAR scene.

    Supports linear power or calibrated dB rasters, bright-ship sidelobe
    suppression along ±15 px cross axes, optional binary land masking (`NaN`
    exclusion), and physical target size estimation using `pixel_spacing_m`.
    """
    if scene_band1.shape != scene_band2.shape:
        raise ValueError(
            f"Band shape mismatch: band_1={scene_band1.shape} vs band_2={scene_band2.shape}"
        )
    if scene_band1.ndim != 2:
        raise ValueError(f"Expected 2-D raster, got shape {scene_band1.shape}")

    scene_rows, scene_cols = scene_band1.shape
    if scene_rows < tile_size or scene_cols < tile_size:
        raise ValueError(
            f"Scene ({scene_rows}×{scene_cols}) is smaller than tile_size={tile_size}. "
            "Minimum scene dimensions must both be ≥ tile_size."
        )

    b1_work = np.asarray(scene_band1, dtype=np.float32)
    b2_work = np.asarray(scene_band2, dtype=np.float32)

    if land_mask is not None:
        land_arr = np.asarray(land_mask, dtype=bool)
        if land_arr.shape != b1_work.shape:
            raise ValueError(
                f"land_mask shape {land_arr.shape} does not match scene shape {b1_work.shape}"
            )
        b1_masked = np.where(land_arr, np.nan, b1_work)
    else:
        land_arr = None
        b1_masked = b1_work

    power_db = (
        np.where(np.isnan(b1_masked), np.nan, b1_masked.astype(np.float64))
        if input_is_db
        else _linear_to_db(b1_masked)
    )

    detection_map, clutter_mean = _ca_cfar_with_clutter(
        power_db, guard_size=guard_size, train_size=train_size, threshold_factor=threshold_factor
    )
    if land_arr is not None:
        detection_map = detection_map & (~land_arr)

    if suppress_sidelobes:
        detection_map = _suppress_cross_sidelobes(detection_map, power_db, clutter_mean)

    logger.info("CFAR flagged %d pixels after masking/sidelobe suppression", int(detection_map.sum()))

    centroids = _extract_centroids(
        detection_map, power_db, pixel_spacing_m=float(pixel_spacing_m)
    )

    half = tile_size // 2
    raw_detections: List[CFARDetection] = []
    for center_row, center_col, cfar_snr_db, area_px, est_len_m, est_area_m2 in centroids:
        if cfar_snr_db < min_snr_db:
            continue
        r0 = max(0, min(center_row - half, scene_rows - tile_size))
        c0 = max(0, min(center_col - half, scene_cols - tile_size))
        raw_detections.append(
            CFARDetection(
                row=r0,
                col=c0,
                center_row=center_row,
                center_col=center_col,
                cfar_snr_db=cfar_snr_db,
                area_px=area_px,
                estimated_length_m=est_len_m,
                estimated_area_m2=est_area_m2,
            )
        )

    deduped = _nms_detections(raw_detections, min_spacing=tile_size)[:max_targets]

    results = []
    for det in deduped:
        r0, c0 = det.row, det.col
        chip_b1 = np.nan_to_num(b1_work[r0 : r0 + tile_size, c0 : c0 + tile_size], nan=-50.0)
        chip_b2 = np.nan_to_num(b2_work[r0 : r0 + tile_size, c0 : c0 + tile_size], nan=-50.0)

        results.append(
            {
                "row": r0,
                "col": c0,
                "center_row": det.center_row,
                "center_col": det.center_col,
                "chip_rows": tile_size,
                "chip_cols": tile_size,
                "cfar_snr_db": det.cfar_snr_db,
                "area_px": det.area_px,
                "estimated_length_m": det.estimated_length_m,
                "estimated_area_m2": det.estimated_area_m2,
                "band_1": chip_b1.flatten().tolist(),
                "band_2": chip_b2.flatten().tolist(),
            }
        )

    return results


cfar_prescreener = detect_targets
