"""
Pure-NumPy Mondrian (class-conditional) split conformal prediction for Sentinel-1 ATR.

Separates calibration residuals by true class (Ship=0, Iceberg=1) so the high-consequence
Iceberg class maintains strict finite-sample recall coverage (default alpha_ice=0.02 ->
>=98% empirical iceberg inclusion) independent of Ship error rate (alpha_ship=0.05).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np

DEFAULT_ALPHA_ICEBERG = 0.02
DEFAULT_ALPHA_SHIP = 0.05


def _finite_sample_quantile(scores: np.ndarray, alpha: float) -> float:
    """
    Compute finite-sample Mondrian quantile using ceil((n_c + 1) * (1 - alpha_c)) / n_c.
    Matches the exact conformal order statistic ensuring P(Y in C(X) | Y=c) >= 1 - alpha_c.
    """
    arr = np.sort(np.asarray(scores, dtype=np.float64).reshape(-1))
    n_c = arr.size
    if n_c == 0:
        raise ValueError("Cannot compute conformal quantile for an empty class cohort")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")

    level = math.ceil((n_c + 1) * (1.0 - alpha)) / n_c
    level_clamped = min(1.0, max(0.0, level))
    idx = min(n_c - 1, max(0, math.ceil(n_c * level_clamped) - 1))
    return float(arr[idx])


def fit_mondrian_conformal(
    oof_probs: np.ndarray,
    y_true: np.ndarray,
    alpha_iceberg: float = DEFAULT_ALPHA_ICEBERG,
    alpha_ship: float = DEFAULT_ALPHA_SHIP,
) -> Dict[str, Any]:
    """
    Calibrate class-conditional conformal quantiles and measure OOF empirical coverage.

    Nonconformity scores:
      - True Icebergs (y=1): s_ice  = 1 - p_ice
      - True Ships    (y=0): s_ship = p_ice
    """
    probs = np.asarray(oof_probs, dtype=np.float64).reshape(-1)
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    if probs.shape[0] != y.shape[0]:
        raise ValueError(f"Length mismatch: probs={probs.shape[0]} vs y={y.shape[0]}")

    ice_mask = y == 1
    ship_mask = y == 0
    s_ice = 1.0 - probs[ice_mask]
    s_ship = probs[ship_mask]

    q_ice = _finite_sample_quantile(s_ice, alpha_iceberg)
    q_ship = _finite_sample_quantile(s_ship, alpha_ship)

    inc_ice = (1.0 - probs) <= q_ice
    inc_ship = probs <= q_ship

    cov_ice = float(np.mean(inc_ice[ice_mask])) if np.any(ice_mask) else 0.0
    cov_ship = float(np.mean(inc_ship[ship_mask])) if np.any(ship_mask) else 0.0
    cov_total = float(np.mean(np.where(ice_mask, inc_ice, inc_ship)))
    set_sizes = inc_ice.astype(int) + inc_ship.astype(int)

    return {
        "method": "mondrian_split_conformal",
        "alpha_iceberg": float(alpha_iceberg),
        "alpha_ship": float(alpha_ship),
        "q_iceberg": round(q_ice, 6),
        "q_ship": round(q_ship, 6),
        "n_iceberg": int(np.sum(ice_mask)),
        "n_ship": int(np.sum(ship_mask)),
        "empirical_coverage": {
            "iceberg": round(cov_ice, 5),
            "ship": round(cov_ship, 5),
            "overall": round(cov_total, 5),
            "singleton_rate": round(float(np.mean(set_sizes == 1)), 5),
            "ambiguous_rate": round(float(np.mean(set_sizes != 1)), 5),
            "avg_set_size": round(float(np.mean(set_sizes)), 4),
        },
    }


def compute_conformal_prediction_set(
    prob_iceberg: float,
    q_iceberg: float,
    q_ship: float,
    alpha_iceberg: float = DEFAULT_ALPHA_ICEBERG,
    alpha_ship: float = DEFAULT_ALPHA_SHIP,
) -> Dict[str, Any]:
    """Evaluate class-conditional conformal prediction set for a single scalar probability."""
    p = float(prob_iceberg)
    include_ship = p <= float(q_ship)
    include_iceberg = (1.0 - p) <= float(q_iceberg)

    prediction_set: List[str] = []
    if include_ship:
        prediction_set.append("Ship")
    if include_iceberg:
        prediction_set.append("Iceberg")

    return {
        "prediction_set": prediction_set,
        "alpha_iceberg": float(alpha_iceberg),
        "alpha_ship": float(alpha_ship),
        "is_ambiguous": len(prediction_set) != 1,
        "q_iceberg": float(q_iceberg),
        "q_ship": float(q_ship),
    }
