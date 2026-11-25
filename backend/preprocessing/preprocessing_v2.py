"""
Preprocessing for the v2 models (EfficientNetV2-S + small CNN, image-only).

IMPORTANT - this is deliberately NOT the v1 pipeline in sar_preprocessing.py:
  * v1: Lee 5x5, per-sample min-max normalization to [0, 1], plus an incidence-angle input.
  * v2: Lee 7x7 (eps 1e-8), NO per-sample normalization, no angle. The dataset-level
        standardization and the resize to 128 px are baked INTO the exported ONNX graph.
The v2 models were trained and cross-validated on exactly this input, so the numbers reported for
them only hold if inference uses exactly this function. Do not "unify" it with v1.

Pipeline: raw HH/HV bands (dB) -> Lee filter -> [HH, HV, HH-HV] stack (75, 75, 3)
          -> 8 orientation views (4 rotations x optional flip) for test-time augmentation.
"""

import numpy as np
from scipy.ndimage import uniform_filter

CHIP_SIZE = 75
LEE_SIZE = 7
LEE_EPS = 1e-8


def lee_filter_v2(img: np.ndarray, size: int = LEE_SIZE) -> np.ndarray:
    """Same formula as v1 (noise variance = global variance of the raw band) with the v2 window and epsilon."""
    mean = uniform_filter(img, size)
    var = uniform_filter(img ** 2, size) - mean ** 2
    overall_var = np.var(img)
    weight = var / (var + overall_var + LEE_EPS)
    return mean + weight * (img - mean)


def build_composite_v2(raw_band_1, raw_band_2) -> np.ndarray:
    """Two flattened raw bands (length 5625 each) -> (75, 75, 3) float32: [HH_lee, HV_lee, HH_lee - HV_lee]."""
    hh = lee_filter_v2(np.asarray(raw_band_1, dtype=np.float32).reshape(CHIP_SIZE, CHIP_SIZE))
    hv = lee_filter_v2(np.asarray(raw_band_2, dtype=np.float32).reshape(CHIP_SIZE, CHIP_SIZE))
    return np.stack([hh, hv, hh - hv], axis=-1).astype(np.float32)


def tta_views(chip: np.ndarray) -> np.ndarray:
    """The 8 flip/rotation views of one (75, 75, 3) chip, stacked as (8, 75, 75, 3).
    Same set as the training-time test-time augmentation: 4 rotations, each with and without a left-right flip."""
    views = []
    for k in range(4):
        rotated = np.rot90(chip, k, axes=(0, 1))
        views.append(rotated)
        views.append(rotated[:, ::-1, :])
    return np.ascontiguousarray(np.stack(views), dtype=np.float32)


def process_chip_v2(raw_band_1, raw_band_2) -> np.ndarray:
    """Full pipeline: raw bands -> (8, 75, 75, 3) batch ready for the v2 ONNX sessions."""
    return tta_views(build_composite_v2(raw_band_1, raw_band_2))
