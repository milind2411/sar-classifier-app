"""
CFAR Prescreener for Full-Scene SAR Ingestion
==============================================

Implements Cell-Averaging CFAR (CA-CFAR) clutter-anomaly prescreening
on a 2-D SAR raster to identify candidate target tiles before deep
classification.

Pipeline:
    1. Sliding-window tile generator  →  (row, col, chip_rows, chip_cols)
    2. Per-pixel CA-CFAR detection    →  binary detection map
    3. Cluster centroid extraction    →  candidate target centres
    4. 75×75 chip extraction          →  flattened band arrays ready for
                                         SARClassifier.predict()
    5. Non-maximum suppression        →  deduplicated target list

References:
    Nathanson, F.E. (1990). Radar Design Principles (2nd ed.). McGraw-Hill.
    Richards, M.A. (2014). Fundamentals of Radar Signal Processing. McGraw-Hill.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import label, uniform_filter

logger = logging.getLogger(__name__)

CHIP_SIZE = 75  # Must match sar_preprocessing.CHIP_SIZE


# ─── Data Classes ────────────────────────────────────────────────────────────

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
    row: int         # top-left row of the extracted chip
    col: int         # top-left col of the extracted chip
    center_row: int  # centre pixel row in the full scene
    center_col: int  # centre pixel col in the full scene
    cfar_snr_db: float


# ─── Sliding-Window Tile Generator ───────────────────────────────────────────

def generate_tiles(
    scene_rows: int,
    scene_cols: int,
    tile_size: int = CHIP_SIZE,
    overlap: float = 0.5,
) -> List[SceneTile]:
    """
    Generate a list of non-boundary-exceeding tile positions covering the
    entire scene with the requested fractional overlap.

    Args:
        scene_rows: Height of the full raster in pixels.
        scene_cols: Width of the full raster in pixels.
        tile_size: Square chip edge length (default 75 px, matches model).
        overlap: Fractional tile overlap in [0, 1). 0.5 → 50% overlap.

    Returns:
        List of SceneTile objects.
    """
    if not (0.0 <= overlap < 1.0):
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")

    stride = max(1, int(tile_size * (1.0 - overlap)))
    tiles: List[SceneTile] = []

    rows = range(0, max(1, scene_rows - tile_size + 1), stride)
    cols = range(0, max(1, scene_cols - tile_size + 1), stride)

    for r in rows:
        for c in cols:
            tiles.append(SceneTile(row=r, col=c))

    logger.debug(
        "Generated %d tiles (scene=%dx%d, tile=%dpx, overlap=%.0f%%)",
        len(tiles), scene_rows, scene_cols, tile_size, overlap * 100,
    )
    return tiles


# ─── CA-CFAR Detection ───────────────────────────────────────────────────────

def _ca_cfar_map(
    power_db: np.ndarray,
    guard_size: int = 3,
    train_size: int = 8,
    threshold_factor: float = 14.0,
) -> np.ndarray:
    """
    Cell-Averaging CFAR applied pixel-by-pixel across a 2-D power (dB) map.

    The clutter estimate at each cell under test (CUT) is the mean power
    of the training window (annular region) surrounding the guard window.
    A pixel is flagged when:
        P_cut > clutter_mean + threshold_factor  (all in dB)

    Args:
        power_db:         2-D array of power values in dB.
        guard_size:       Half-size of the guard window (protects from target
                          contamination of the clutter estimate).
        train_size:       Half-size of the outer training window.
        threshold_factor: Detection threshold above estimated clutter (dB).
                          Typical CA-CFAR values: 10–20 dB for Pfa ~ 1e-4.

    Returns:
        Boolean 2-D detection map (True where target is detected).
    """
    outer = 2 * (guard_size + train_size) + 1
    inner = 2 * guard_size + 1

    # Mean power in the outer (guard + train) window
    outer_sum = uniform_filter(power_db, size=outer, mode="reflect") * (outer ** 2)
    # Mean power in the guard window only
    inner_sum = uniform_filter(power_db, size=inner, mode="reflect") * (inner ** 2)

    train_pixels = outer ** 2 - inner ** 2
    train_pixels = max(train_pixels, 1)
    clutter_mean = (outer_sum - inner_sum) / train_pixels

    detection_map = power_db > (clutter_mean + threshold_factor)
    return detection_map.astype(bool)


def _linear_to_db(arr: np.ndarray) -> np.ndarray:
    """Convert linear backscatter power to dB, clipping to a floor of -50 dB."""
    with np.errstate(divide="ignore", invalid="ignore"):
        db = 10.0 * np.log10(np.abs(arr) + 1e-10)
    return np.clip(db, -50.0, None)


# ─── Cluster Centroid Extraction ─────────────────────────────────────────────

def _extract_centroids(
    detection_map: np.ndarray,
    scene_band1: np.ndarray,
    min_cluster_area: int = 4,
) -> List[Tuple[int, int, float]]:
    """
    Label connected components in the binary detection map, compute centroids,
    and return the pixel with the maximum power within each cluster.

    Returns:
        List of (center_row, center_col, peak_power_db).
    """
    labeled, num_features = label(detection_map)
    if num_features == 0:
        return []

    power_db = _linear_to_db(scene_band1)
    centroids = []

    for cluster_id in range(1, num_features + 1):
        mask = labeled == cluster_id
        area = int(mask.sum())
        if area < min_cluster_area:
            continue

        rows_idx, cols_idx = np.where(mask)
        peak_idx = np.argmax(power_db[mask])
        center_row = int(rows_idx[peak_idx])
        center_col = int(cols_idx[peak_idx])
        peak_power = float(power_db[center_row, center_col])

        # Estimate clutter mean from a ring around the cluster
        r_min, r_max = max(0, center_row - 15), min(detection_map.shape[0], center_row + 15)
        c_min, c_max = max(0, center_col - 15), min(detection_map.shape[1], center_col + 15)
        region = power_db[r_min:r_max, c_min:c_max]
        ring_mask = ~mask[r_min:r_max, c_min:c_max]
        clutter_mean = float(region[ring_mask].mean()) if ring_mask.any() else -40.0
        cfar_snr_db = round(peak_power - clutter_mean, 2)

        centroids.append((center_row, center_col, cfar_snr_db))

    return centroids


# ─── Non-Maximum Suppression ─────────────────────────────────────────────────

def _nms_detections(
    detections: List[CFARDetection],
    min_spacing: int = CHIP_SIZE,
) -> List[CFARDetection]:
    """
    Non-maximum suppression: greedily retain the highest-SNR detection and
    suppress any detection whose centre is within min_spacing pixels of it.

    Args:
        detections:   List of raw CFAR detections (unsorted).
        min_spacing:  Minimum centre-to-centre separation in pixels.

    Returns:
        Deduplicated list of detections, sorted by cfar_snr_db descending.
    """
    sorted_dets = sorted(detections, key=lambda d: d.cfar_snr_db, reverse=True)
    kept: List[CFARDetection] = []
    for det in sorted_dets:
        too_close = False
        for kd in kept:
            dist = ((det.center_row - kd.center_row) ** 2 +
                    (det.center_col - kd.center_col) ** 2) ** 0.5
            if dist < min_spacing:
                too_close = True
                break
        if not too_close:
            kept.append(det)
    return kept


# ─── Public API ──────────────────────────────────────────────────────────────

def cfar_prescreener(
    scene_band1: np.ndarray,
    scene_band2: np.ndarray,
    tile_size: int = CHIP_SIZE,
    overlap: float = 0.5,
    guard_size: int = 3,
    train_size: int = 8,
    threshold_factor: float = 14.0,
    min_snr_db: float = 3.0,
    max_targets: int = 100,
) -> List[dict]:
    """
    Full CA-CFAR prescreening pipeline for a 2-D SAR scene.

    Accepts two 2-D numpy arrays (HH and HV backscatter) and returns a list
    of detected target chip dicts suitable for serialisation to CFARTarget.

    Args:
        scene_band1:      2-D float32 array — HH band (linear power).
        scene_band2:      2-D float32 array — HV band (linear power).
        tile_size:        Chip extraction size in pixels (default 75).
        overlap:          Sliding-window overlap fraction.
        guard_size:       CA-CFAR guard window half-size.
        train_size:       CA-CFAR training window half-size.
        threshold_factor: CA-CFAR detection threshold above clutter (dB).
        min_snr_db:       Minimum CFAR SNR for a detection to survive.
        max_targets:      Hard cap on returned detections (after NMS).

    Returns:
        List of dicts, each keyed to match CFARTarget fields (minus target_id
        and inc_angle which are filled by the caller).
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

    logger.info(
        "CFAR prescreening scene %d×%d  (tile=%d, overlap=%.0f%%, T=%.1f dB)",
        scene_rows, scene_cols, tile_size, overlap * 100, threshold_factor,
    )

    # 1. CFAR detection on the HH band (higher SNR for vessel detection)
    power_db = _linear_to_db(scene_band1)
    detection_map = _ca_cfar_map(power_db, guard_size, train_size, threshold_factor)
    logger.info("CFAR flagged %d pixels before clustering", detection_map.sum())

    # 2. Cluster into candidate target centres
    centroids = _extract_centroids(detection_map, scene_band1)
    logger.info("Extracted %d cluster centroids", len(centroids))

    # 3. Build raw detections (with half-tile boundary safety)
    half = tile_size // 2
    raw_detections: List[CFARDetection] = []
    for center_row, center_col, cfar_snr_db in centroids:
        if cfar_snr_db < min_snr_db:
            continue
        r0 = center_row - half
        c0 = center_col - half
        # Clamp to scene boundaries
        r0 = max(0, min(r0, scene_rows - tile_size))
        c0 = max(0, min(c0, scene_cols - tile_size))
        raw_detections.append(
            CFARDetection(
                row=r0, col=c0,
                center_row=center_row, center_col=center_col,
                cfar_snr_db=cfar_snr_db,
            )
        )

    # 4. Non-maximum suppression
    deduped = _nms_detections(raw_detections, min_spacing=tile_size)
    deduped = deduped[:max_targets]
    logger.info("NMS retained %d detections (cap=%d)", len(deduped), max_targets)

    # 5. Extract 75×75 chips
    results = []
    for det in deduped:
        r0, c0 = det.row, det.col
        chip_b1 = scene_band1[r0: r0 + tile_size, c0: c0 + tile_size]
        chip_b2 = scene_band2[r0: r0 + tile_size, c0: c0 + tile_size]

        results.append({
            "row": r0,
            "col": c0,
            "center_row": det.center_row,
            "center_col": det.center_col,
            "chip_rows": tile_size,
            "chip_cols": tile_size,
            "cfar_snr_db": det.cfar_snr_db,
            "band_1": chip_b1.flatten().tolist(),
            "band_2": chip_b2.flatten().tolist(),
        })

    return results
