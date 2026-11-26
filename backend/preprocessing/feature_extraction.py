"""
Angle-free feature extraction pipeline for classical SAR baseline and v3 stacking.

Extracts 58 texture, clutter, radiometry, and morphology descriptors from raw Sentinel-1 chips:
- 24 GLCM Haralick features (`contrast`, `homogeneity`, `energy`, `correlation` at d in [1, 2])
  on 5x5 Lee-filtered HH, HV, and (HH - HV) using (1, 99) percentile 16-level quantization.
- 24 statistical & clutter descriptors (`mean`, `std`, `max`, `min`, `skew`, `kurt`,
  `peak_to_mean`, `center_delta`) on 5x5 Lee-filtered HH, HV, and (HH - HV).
- 10 raw dB radiometry & target morphology features (`morph_area`, `morph_eccentricity`,
  `morph_axis_ratio`, `morph_solidity`, `raw_pbr_hh`, `raw_pbr_hv`, `raw_tcr_db`,
  `center_log_lin_power`, `lee7_atten_hh_db`, `raw_pol_peak_diff`).

Strictly excludes satellite incidence angle (`inc_angle`) from all outputs.
"""

import math
from typing import Dict, List, Optional
import numpy as np
from scipy.ndimage import label as nd_label

from preprocessing.preprocessing_v2 import lee_filter_v2
from preprocessing.sar_preprocessing import CHIP_SIZE, lee_filter

N_LEVELS = 16
GLCM_OFFSET_SETS = (
    (1, [(0, 1), (-1, 1), (-1, 0), (-1, -1)]),
    (2, [(0, 2), (-1, 1), (-2, 0), (-1, -1)]),  # skimage integer offsets for d=2 across 0, 45, 90, 135 deg
)
I_INDICES, J_INDICES = np.indices((N_LEVELS, N_LEVELS))
DIFF_SQ = (I_INDICES - J_INDICES) ** 2
HOMO_DENOM = 1.0 + DIFF_SQ
CONNECTIVITY_8 = np.ones((3, 3), dtype=int)
CENTER_15_SLICE = (slice(30, 45), slice(30, 45))
CENTER_25_SLICE = (slice(25, 50), slice(25, 50))

CLUTTER_MASK = np.ones((CHIP_SIZE, CHIP_SIZE), dtype=bool)
CLUTTER_MASK[CENTER_25_SLICE] = False
CENTER_25_MASK = ~CLUTTER_MASK


def _quantize_band(img: np.ndarray, n_levels: int = N_LEVELS) -> np.ndarray:
    """Quantize continuous SAR dB channel into [0, n_levels-1] clipped at (1, 99) percentiles."""
    lo, hi = np.percentile(img, (1.0, 99.0))
    if hi > lo:
        scaled = (img - lo) / (hi - lo + 1e-6) * (n_levels - 1)
        return np.clip(scaled.astype(np.int32), 0, n_levels - 1)
    return np.zeros_like(img, dtype=np.int32)


def _compute_glcm_channel(img: np.ndarray, prefix: str) -> Dict[str, float]:
    """Compute 8 orientation-averaged GLCM features ordered identically to xgb_metadata_v3.json."""
    q = _quantize_band(img)
    h, w = q.shape
    per_distance = {}

    for dist, directions in GLCM_OFFSET_SETS:
        contrasts, homos, energies, correlations = [], [], [], []
        for dr, dc in directions:
            r1s, r1e = max(0, -dr), h - max(0, dr)
            c1s, c1e = max(0, -dc), w - max(0, dc)
            p1 = q[r1s:r1e, c1s:c1e].ravel()
            p2 = q[r1s + dr : r1e + dr, c1s + dc : c1e + dc].ravel()

            mat = (
                np.bincount(p1 * N_LEVELS + p2, minlength=N_LEVELS * N_LEVELS)
                .astype(np.float64)
                .reshape(N_LEVELS, N_LEVELS)
            )
            mat = mat + mat.T
            total = mat.sum()
            p = mat / total if total > 0 else np.zeros_like(mat)

            contrasts.append(float(np.sum(DIFF_SQ * p)))
            homos.append(float(np.sum(p / HOMO_DENOM)))
            energies.append(float(np.sqrt(np.sum(p ** 2))))

            mu_i = float(np.sum(I_INDICES * p))
            mu_j = float(np.sum(J_INDICES * p))
            sigma_i = float(np.sqrt(np.sum((I_INDICES - mu_i) ** 2 * p)))
            sigma_j = float(np.sqrt(np.sum((J_INDICES - mu_j) ** 2 * p)))
            if sigma_i * sigma_j > 1e-9:
                corr = float(np.sum((I_INDICES - mu_i) * (J_INDICES - mu_j) * p) / (sigma_i * sigma_j))
            else:
                corr = 0.0
            correlations.append(corr)

        per_distance[dist] = {
            "contrast": float(np.mean(contrasts)),
            "homogeneity": float(np.mean(homos)),
            "energy": float(np.mean(energies)),
            "correlation": float(np.mean(correlations)),
        }

    ordered: Dict[str, float] = {}
    for metric in ("contrast", "homogeneity", "energy", "correlation"):
        for dist, _ in GLCM_OFFSET_SETS:
            ordered[f"glcm_{prefix}_{metric}_d{dist}"] = per_distance[dist][metric]
    return ordered


def _compute_stats_channel(img: np.ndarray, prefix: str) -> Dict[str, float]:
    """Compute 8 first-order statistical and clutter contrast metrics for a filtered channel."""
    flat = img.ravel().astype(np.float64)
    mean_val = float(np.mean(flat))
    std_val = float(np.std(flat))
    max_val = float(np.max(flat))
    min_val = float(np.min(flat))

    if std_val > 1e-6:
        z = (flat - mean_val) / std_val
        skewness = float(np.mean(z ** 3))
        kurtosis = float(np.mean(z ** 4) - 3.0)
    else:
        skewness = 0.0
        kurtosis = 0.0

    peak_to_mean = float(max_val - mean_val)
    center_delta = float(np.mean(img[CENTER_25_SLICE]) - np.mean(img[CLUTTER_MASK]))

    return {
        f"{prefix}_mean": mean_val,
        f"{prefix}_std": std_val,
        f"{prefix}_max": max_val,
        f"{prefix}_min": min_val,
        f"{prefix}_skew": skewness,
        f"{prefix}_kurt": kurtosis,
        f"{prefix}_peak_to_mean": peak_to_mean,
        f"{prefix}_center_delta": center_delta,
    }


def _convex_hull_area(pts: np.ndarray) -> float:
    """Compute exact 2D convex-hull polygon area in memory without SciPy temp-file I/O."""
    ordered = pts[np.lexsort((pts[:, 1], pts[:, 0]))]
    if len(ordered) < 3:
        return 0.0

    def _cross(o, a, b) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower = []
    for p in ordered:
        while len(lower) >= 2 and _cross(lower[-2], lower[-1], p) <= 0.0:
            lower.pop()
        lower.append(p)
    upper = []
    for p in reversed(ordered):
        while len(upper) >= 2 and _cross(upper[-2], upper[-1], p) <= 0.0:
            upper.pop()
        upper.append(p)
    hull = np.asarray(lower[:-1] + upper[:-1], dtype=np.float64)
    if len(hull) < 3:
        return 0.0
    x, y = hull[:, 0], hull[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _compute_raw_morphology_and_radiometry(hh_raw: np.ndarray, hv_raw: np.ndarray) -> Dict[str, float]:
    """Compute 10 angle-free raw dB morphology, contrast, linear power, and 7x7 Lee loss features."""
    hh_clutter = hh_raw[CLUTTER_MASK]
    hv_clutter = hv_raw[CLUTTER_MASK]
    threshold_db = float(np.mean(hh_clutter) + 3.0 * np.std(hh_clutter))
    labeled, _ = nd_label(hh_raw > threshold_db, structure=CONNECTIVITY_8)
    center_ids = np.unique(labeled[CENTER_25_MASK])
    center_ids = center_ids[center_ids > 0]

    if center_ids.size == 0:
        area, eccentricity, axis_ratio, solidity = 0.0, 0.0, 1.0, 0.0
    else:
        best_cid = max(center_ids, key=lambda cid: int(np.sum(labeled == cid)))
        rr, cc = np.where(labeled == best_cid)
        n_px = len(rr)
        area = float(n_px)
        if n_px == 1:
            eccentricity, axis_ratio, solidity = 0.0, 1.0, 1.0
        else:
            r_mean = float(np.mean(rr))
            c_mean = float(np.mean(cc))
            mu_rr = float(np.mean((rr - r_mean) ** 2)) + 1.0 / 12.0
            mu_cc = float(np.mean((cc - c_mean) ** 2)) + 1.0 / 12.0
            mu_rc = float(np.mean((rr - r_mean) * (cc - c_mean)))
            common = math.sqrt(4.0 * mu_rc * mu_rc + (mu_rr - mu_cc) ** 2)
            lam_major = max(0.5 * (mu_rr + mu_cc + common), 1e-9)
            lam_minor = max(0.5 * (mu_rr + mu_cc - common), 1e-9)
            eccentricity = math.sqrt(max(0.0, 1.0 - lam_minor / lam_major))
            axis_ratio = min(math.sqrt(lam_major / lam_minor), 50.0)

            corners = np.vstack([
                np.column_stack([rr - 0.5, cc - 0.5]),
                np.column_stack([rr - 0.5, cc + 0.5]),
                np.column_stack([rr + 0.5, cc - 0.5]),
                np.column_stack([rr + 0.5, cc + 0.5]),
            ])
            hull_area = _convex_hull_area(corners)
            solidity = min(1.0, area / max(hull_area, area))

    hh_peak = float(np.max(hh_raw))
    hv_peak = float(np.max(hv_raw))
    p_hh = np.power(10.0, np.clip(hh_raw, -60.0, 60.0) / 10.0, dtype=np.float64)
    p_hh_clutter = float(np.mean(p_hh[CLUTTER_MASK])) + 1e-9
    raw_tcr_db = float(10.0 * np.log10(max(1e-6, float(np.max(p_hh)) / p_hh_clutter)))
    center_log_lin_power = float(np.log10(1.0 + float(np.sum(p_hh[CENTER_15_SLICE]))))
    lee7_hh = lee_filter_v2(hh_raw)

    return {
        "morph_area": area,
        "morph_eccentricity": eccentricity,
        "morph_axis_ratio": axis_ratio,
        "morph_solidity": solidity,
        "raw_pbr_hh": hh_peak - float(np.mean(hh_clutter)),
        "raw_pbr_hv": hv_peak - float(np.mean(hv_clutter)),
        "raw_tcr_db": raw_tcr_db,
        "center_log_lin_power": center_log_lin_power,
        "lee7_atten_hh_db": hh_peak - float(np.max(lee7_hh)),
        "raw_pol_peak_diff": hh_peak - hv_peak,
    }


def extract_features_dict(
    band_1: List[float],
    band_2: List[float],
    inc_angle: Optional[float] = None,
) -> Dict[str, float]:
    """
    Extract all 58 strictly angle-free features as an ordered dictionary.
    `inc_angle` is accepted only for backward signature compatibility and is ignored.
    """
    _ = inc_angle
    b1_raw = np.asarray(band_1, dtype=np.float32).reshape(CHIP_SIZE, CHIP_SIZE)
    b2_raw = np.asarray(band_2, dtype=np.float32).reshape(CHIP_SIZE, CHIP_SIZE)

    f_b1 = lee_filter(b1_raw)
    f_b2 = lee_filter(b2_raw)
    f_diff = f_b1 - f_b2

    features: Dict[str, float] = {}
    features.update(_compute_glcm_channel(f_b1, "hh"))
    features.update(_compute_stats_channel(f_b1, "hh"))
    features.update(_compute_glcm_channel(f_b2, "hv"))
    features.update(_compute_stats_channel(f_b2, "hv"))
    features.update(_compute_glcm_channel(f_diff, "diff"))
    features.update(_compute_stats_channel(f_diff, "diff"))
    features.update(_compute_raw_morphology_and_radiometry(b1_raw, b2_raw))

    return features


def get_feature_names() -> List[str]:
    """Return ordered list of all 58 angle-free feature names."""
    dummy = [0.0] * (CHIP_SIZE * CHIP_SIZE)
    return list(extract_features_dict(dummy, dummy).keys())


def extract_features_vector(
    band_1: List[float],
    band_2: List[float],
    inc_angle: Optional[float] = None,
) -> np.ndarray:
    """Extract all 58 features as a flattened float32 array of shape (58,)."""
    feats = extract_features_dict(band_1, band_2, inc_angle)
    return np.array(list(feats.values()), dtype=np.float32)
