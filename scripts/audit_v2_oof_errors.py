"""
Diagnostic audit for v2 SAR Ship vs. Iceberg misclassifications on Statoil/C-CORE train.json.

Reuses backend/preprocessing/preprocessing_v2.py (7x7 Lee filter + 8-view D4 TTA),
backend/inference_v2.py (logit-scale temperature calibration), and
backend/preprocessing/radar_telemetry.py (linear-domain TCR dB & clutter-annulus ENL).

Usage:
  # True out-of-fold probabilities (.npy array aligned with train.json):
  python scripts/audit_v2_oof_errors.py --train-json local_data/train.json --oof-npy path/to/oof.npy

  # Shipped ONNX fallback (prints explicit in-sample warning):
  python scripts/audit_v2_oof_errors.py --train-json local_data/train.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import onnxruntime as ort
from scipy.ndimage import label

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from inference_v2 import CLIP, _logit, _sigmoid  # noqa: E402
from preprocessing.preprocessing_v2 import (  # noqa: E402
    CHIP_SIZE,
    lee_filter_v2,
    process_chip_v2,
)
from preprocessing.radar_telemetry import compute_radar_quality_metrics  # noqa: E402

CONNECTIVITY_8 = np.ones((3, 3), dtype=int)


def _build_masks() -> tuple[np.ndarray, np.ndarray]:
    """Return boolean (clutter_mask, center_mask) matching radar_telemetry.py (outside vs inside 25x25)."""
    clutter_mask = np.ones((CHIP_SIZE, CHIP_SIZE), dtype=bool)
    half = CHIP_SIZE // 2
    clutter_mask[half - 12 : half + 13, half - 12 : half + 13] = False
    return clutter_mask, ~clutter_mask


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit v2 SAR ensemble misclassifications and 7x7 Lee peak attenuation on train.json."
    )
    parser.add_argument(
        "--train-json",
        type=Path,
        default=REPO_ROOT / "local_data" / "train.json",
        help="Path to Statoil/C-CORE train.json (default: local_data/train.json).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "backend" / "models",
        help="Directory containing sar_effv2s_v2.onnx, sar_small_cnn_v2.onnx, and v2_config.json.",
    )
    parser.add_argument(
        "--oof-npy",
        type=Path,
        default=None,
        help="Optional path to aligned out-of-fold P(iceberg) .npy vector (shape N).",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=REPO_ROOT / "audit_v2_errors.csv",
        help="Output CSV path for the top 30 highest log-loss errors (default: audit_v2_errors.csv).",
    )
    return parser.parse_args()


def _load_oof_probs(oof_npy_path: Path, expected_count: int) -> np.ndarray:
    """Load precomputed out-of-fold P(iceberg) probabilities and validate alignment length."""
    if not oof_npy_path.exists():
        raise FileNotFoundError(f"OOF probability file not found: {oof_npy_path}")
    probs = np.asarray(np.load(oof_npy_path), dtype=np.float64).reshape(-1)
    if probs.shape[0] != expected_count:
        raise ValueError(
            f"OOF array length mismatch: got {probs.shape[0]} entries, expected {expected_count}."
        )
    return np.clip(probs, CLIP, 1.0 - CLIP)


def _predict_insample_onnx(records: List[Dict[str, Any]], models_dir: Path) -> np.ndarray:
    """Evaluate shipped v2 ONNX models with 7x7 Lee filter, 8-view D4 TTA, and saved temperatures."""
    config_path = models_dir / "v2_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"v2_config.json not found in {models_dir}")
    config = json.loads(config_path.read_text(encoding="utf-8"))

    sessions: Dict[str, tuple[ort.InferenceSession, str]] = {}
    for name, filename in config["models"].items():
        model_path = models_dir / filename
        if not model_path.exists():
            raise FileNotFoundError(f"Expected ONNX model missing: {model_path}")
        sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        sessions[name] = (sess, sess.get_inputs()[0].name)

    probs_out = np.empty(len(records), dtype=np.float64)
    temperatures = config["temperatures"]
    for idx, rec in enumerate(records):
        views = process_chip_v2(rec["band_1"], rec["band_2"])
        cal_logits = []
        for name, (sess, input_name) in sessions.items():
            view_probs = np.asarray(sess.run(None, {input_name: views})[0], dtype=np.float64).reshape(-1)
            p_tta = float(np.clip(view_probs.mean(), CLIP, 1.0 - CLIP))
            cal_logits.append(float(_logit(p_tta) / temperatures[name]))
        probs_out[idx] = float(np.clip(_sigmoid(np.mean(cal_logits)), CLIP, 1.0 - CLIP))
        if (idx + 1) % 400 == 0 or (idx + 1) == len(records):
            print(f"  ONNX inference progress: {idx + 1}/{len(records)} chips", flush=True)
    return probs_out


def _classify_error_type(y_true: int, y_pred: int) -> str:
    """Map (y_true, y_pred) pair to required error category label."""
    if y_true == y_pred:
        return "correct"
    return "ship_as_iceberg_FP" if y_true == 0 else "iceberg_as_ship_FN"


def _compute_target_footprint_px(
    hh_raw: np.ndarray,
    clutter_mask: np.ndarray,
    center_mask: np.ndarray,
) -> tuple[int, float, float]:
    """Return (largest center-intersecting component area > mean+3*std, clutter_mean_db, clutter_std_db)."""
    clutter_db = hh_raw[clutter_mask]
    clutter_mean = float(np.mean(clutter_db))
    clutter_std = float(np.std(clutter_db))
    threshold_db = clutter_mean + 3.0 * clutter_std
    labeled, _ = label(hh_raw > threshold_db, structure=CONNECTIVITY_8)
    center_ids = np.unique(labeled[center_mask])
    center_ids = center_ids[center_ids > 0]
    area = max((int(np.sum(labeled == cid)) for cid in center_ids), default=0)
    return area, clutter_mean, clutter_std


def _analyze_chip(
    rec: Dict[str, Any],
    prob_iceberg: float,
    clutter_mask: np.ndarray,
    center_mask: np.ndarray,
) -> Dict[str, Any]:
    """Compute per-chip error, telemetry, footprint, and raw-vs-Lee7 attenuation metrics."""
    y_true = int(rec["is_iceberg"])
    y_pred = 1 if prob_iceberg >= 0.5 else 0
    p = float(np.clip(prob_iceberg, CLIP, 1.0 - CLIP))
    log_loss = float(-(y_true * np.log(p) + (1 - y_true) * np.log(1.0 - p)))

    hh_raw = np.asarray(rec["band_1"], dtype=np.float32).reshape(CHIP_SIZE, CHIP_SIZE)
    hv_raw = np.asarray(rec["band_2"], dtype=np.float32).reshape(CHIP_SIZE, CHIP_SIZE)
    hh_lee7 = lee_filter_v2(hh_raw)
    hv_lee7 = lee_filter_v2(hv_raw)

    telemetry = compute_radar_quality_metrics(rec["band_1"], rec["band_2"])
    footprint_px, clutter_mean_raw, clutter_std_raw = _compute_target_footprint_px(
        hh_raw, clutter_mask, center_mask
    )

    hh_raw_peak = float(np.max(hh_raw))
    hv_raw_peak = float(np.max(hv_raw))
    hh_lee7_peak = float(np.max(hh_lee7))
    hv_lee7_peak = float(np.max(hv_lee7))
    hh_peak_loss = hh_raw_peak - hh_lee7_peak
    hv_peak_loss = hv_raw_peak - hv_lee7_peak

    margin_raw = hh_raw_peak - clutter_mean_raw
    margin_lee7 = hh_lee7_peak - float(np.mean(hh_lee7[clutter_mask]))
    margin_loss_frac = (margin_raw - margin_lee7) / max(margin_raw, 1e-3)

    inc_raw = rec.get("inc_angle")
    inc_str = "" if inc_raw in (None, "na") else f"{float(inc_raw):.2f}"

    return {
        "id": rec["id"],
        "is_iceberg": y_true,
        "true_label": "iceberg" if y_true == 1 else "ship",
        "inc_angle": inc_str,
        "prob_iceberg": round(p, 6),
        "pred_label": y_pred,
        "error_category": _classify_error_type(y_true, y_pred),
        "log_loss": round(log_loss, 6),
        "tcr_db": float(telemetry["target_to_clutter_ratio_db"]),
        "enl_raw": float(telemetry["enl_raw"]),
        "enl_filtered": float(telemetry["enl_filtered"]),
        "target_footprint_px": footprint_px,
        "hh_clutter_mean_db": round(clutter_mean_raw, 3),
        "hh_clutter_std_db": round(clutter_std_raw, 3),
        "hh_raw_peak_db": round(hh_raw_peak, 3),
        "hh_lee7_peak_db": round(hh_lee7_peak, 3),
        "hh_peak_loss_db": round(hh_peak_loss, 3),
        "hv_raw_peak_db": round(hv_raw_peak, 3),
        "hv_lee7_peak_db": round(hv_lee7_peak, 3),
        "hv_peak_loss_db": round(hv_peak_loss, 3),
        "hh_margin_raw_db": round(margin_raw, 3),
        "hh_margin_lee7_db": round(margin_lee7, 3),
        "hh_margin_loss_frac": round(margin_loss_frac, 4),
    }


def _group_stats(rows: List[Dict[str, Any]], key: str) -> tuple[float, float]:
    vals = np.array([r[key] for r in rows], dtype=np.float64)
    return float(np.mean(vals)), float(np.median(vals))


def _print_grouped_summary(rows: List[Dict[str, Any]], prob_source_label: str) -> None:
    """Print overall metrics and Correct/Missed breakdown across ships and icebergs."""
    y_true = np.array([r["is_iceberg"] for r in rows], dtype=int)
    y_pred = np.array([r["pred_label"] for r in rows], dtype=int)
    acc = float(np.mean(y_true == y_pred))
    mean_loss = float(np.mean([r["log_loss"] for r in rows]))
    fp_cnt = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn_cnt = int(np.sum((y_true == 1) & (y_pred == 0)))

    print(f"\n=== v2 Audit Summary ({prob_source_label}) ===")
    print(
        f"N={len(rows)} | Accuracy={acc * 100:.2f}% ({len(rows) - fp_cnt - fn_cnt}/{len(rows)}) "
        f"| LogLoss={mean_loss:.4f} | Errors={fp_cnt + fn_cnt} (FP ship->iceberg={fp_cnt}, FN iceberg->ship={fn_cnt})"
    )

    groups = [
        ("Correct Ships", [r for r in rows if r["is_iceberg"] == 0 and r["pred_label"] == 0]),
        ("Missed Ships (FP)", [r for r in rows if r["error_category"] == "ship_as_iceberg_FP"]),
        ("Correct Icebergs", [r for r in rows if r["is_iceberg"] == 1 and r["pred_label"] == 1]),
        ("Missed Icebergs (FN)", [r for r in rows if r["error_category"] == "iceberg_as_ship_FN"]),
    ]

    header = (
        f"{'Group':<22} {'N':>4} {'AreaPx(mean/med)':>16} {'TCR_dB':>7} {'ENL_raw':>8} "
        f"{'HH_raw':>7} {'HH_lee7':>8} {'LossHH':>7} {'HV_raw':>7} {'HV_lee7':>8} {'LossHV':>7}"
    )
    print("\n" + header)
    print("-" * len(header))
    for label_str, subset in groups:
        if not subset:
            print(f"{label_str:<22} {0:>4}  (no samples)")
            continue
        area_mean, area_med = _group_stats(subset, "target_footprint_px")
        tcr_mean, _ = _group_stats(subset, "tcr_db")
        enl_mean, _ = _group_stats(subset, "enl_raw")
        hh_r, _ = _group_stats(subset, "hh_raw_peak_db")
        hh_l, _ = _group_stats(subset, "hh_lee7_peak_db")
        hh_d, _ = _group_stats(subset, "hh_peak_loss_db")
        hv_r, _ = _group_stats(subset, "hv_raw_peak_db")
        hv_l, _ = _group_stats(subset, "hv_lee7_peak_db")
        hv_d, _ = _group_stats(subset, "hv_peak_loss_db")
        area_fmt = f"{area_mean:5.1f}/{area_med:5.1f}"
        print(
            f"{label_str:<22} {len(subset):>4} {area_fmt:>16} {tcr_mean:>7.2f} {enl_mean:>8.2f} "
            f"{hh_r:>7.2f} {hh_l:>8.2f} {hh_d:>7.3f} {hv_r:>7.2f} {hv_l:>8.2f} {hv_d:>7.3f}"
        )


def _print_small_ship_lee_verdict(rows: List[Dict[str, Any]]) -> None:
    """Compare 7x7 Lee attenuation across ship sizes and error cohorts and print concrete verdict."""
    ships = [r for r in rows if r["is_iceberg"] == 0]
    icebergs = [r for r in rows if r["is_iceberg"] == 1]
    correct_ships = [r for r in ships if r["pred_label"] == 0]
    missed_ships = [r for r in ships if r["pred_label"] == 1]

    ship_areas = np.array([r["target_footprint_px"] for r in ships], dtype=np.float64)
    q25 = float(np.percentile(ship_areas, 25))
    q50 = float(np.percentile(ship_areas, 50))
    small_ships = [r for r in ships if r["target_footprint_px"] <= q25]
    large_ships = [r for r in ships if r["target_footprint_px"] > q25]

    sm_loss_hh, sm_med_hh = _group_stats(small_ships, "hh_peak_loss_db")
    lg_loss_hh, lg_med_hh = _group_stats(large_ships, "hh_peak_loss_db")
    sm_loss_hv, _ = _group_stats(small_ships, "hv_peak_loss_db")
    lg_loss_hv, _ = _group_stats(large_ships, "hv_peak_loss_db")
    sm_frac, _ = _group_stats(small_ships, "hh_margin_loss_frac")
    lg_frac, _ = _group_stats(large_ships, "hh_margin_loss_frac")
    sm_tcr, _ = _group_stats(small_ships, "tcr_db")
    lg_tcr, _ = _group_stats(large_ships, "tcr_db")
    sm_mr, _ = _group_stats(small_ships, "hh_margin_raw_db")
    lg_mr, _ = _group_stats(large_ships, "hh_margin_raw_db")
    ice_loss_hh, _ = _group_stats(icebergs, "hh_peak_loss_db")
    ice_frac, _ = _group_stats(icebergs, "hh_margin_loss_frac")

    print("\n=== Small-Ship 7x7 Lee Attenuation Stratification (Ships split at Q25/Q50) ===")
    print(f"Ship footprint quartiles: Q25={q25:.1f} px, Q50(median)={q50:.1f} px")
    print(
        f"  Small ships (area <= {q25:.1f} px, n={len(small_ships)}): "
        f"TCR={sm_tcr:.2f} dB, margin_raw={sm_mr:.2f} dB, "
        f"HH_loss={sm_loss_hh:.3f} dB (med {sm_med_hh:.3f}), HV_loss={sm_loss_hv:.3f} dB, "
        f"margin_lost={sm_frac * 100:.1f}%"
    )
    print(
        f"  Larger ships (area > {q25:.1f} px, n={len(large_ships)}): "
        f"TCR={lg_tcr:.2f} dB, margin_raw={lg_mr:.2f} dB, "
        f"HH_loss={lg_loss_hh:.3f} dB (med {lg_med_hh:.3f}), HV_loss={lg_loss_hv:.3f} dB, "
        f"margin_lost={lg_frac * 100:.1f}%"
    )
    if missed_ships and correct_ships:
        ms_area, _ = _group_stats(missed_ships, "target_footprint_px")
        cs_area, _ = _group_stats(correct_ships, "target_footprint_px")
        ms_tcr, _ = _group_stats(missed_ships, "tcr_db")
        cs_tcr, _ = _group_stats(correct_ships, "tcr_db")
        ms_loss, _ = _group_stats(missed_ships, "hh_peak_loss_db")
        cs_loss, _ = _group_stats(correct_ships, "hh_peak_loss_db")
        ms_frac, _ = _group_stats(missed_ships, "hh_margin_loss_frac")
        cs_frac, _ = _group_stats(correct_ships, "hh_margin_loss_frac")
        print(
            f"  Missed ships (n={len(missed_ships)}) vs Correct ships (n={len(correct_ships)}): "
            f"area {ms_area:.1f} vs {cs_area:.1f} px, TCR {ms_tcr:.2f} vs {cs_tcr:.2f} dB, "
            f"HH_loss {ms_loss:.3f} vs {cs_loss:.3f} dB, margin_lost {ms_frac * 100:.1f}% vs {cs_frac * 100:.1f}%"
        )

    abs_higher = sm_loss_hh > lg_loss_hh
    rel_higher = sm_frac > max(lg_frac, ice_frac)
    abs_note = (
        f"small Q25 ships lose more raw dB ({sm_loss_hh:.3f} vs {lg_loss_hh:.3f} dB)"
        if abs_higher
        else f"7x7 Lee removes less raw dB on small Q25 ships ({sm_loss_hh:.3f} dB) than on larger ships ({lg_loss_hh:.3f} dB) or icebergs ({ice_loss_hh:.3f} dB)"
    )
    print("\nVERDICT:")
    print(f"  1. Absolute dB peak attenuation: {'YES' if abs_higher else 'NO'} — {abs_note}.")
    print(
        f"  2. Relative SNR / peak-margin erosion: {'YES' if rel_higher else 'NO'} — because small ships "
        f"start with smaller footprints and lower peak contrast (margin_raw={sm_mr:.2f} vs {lg_mr:.2f} dB, "
        f"TCR={sm_tcr:.2f} vs {lg_tcr:.2f} dB), 7x7 Lee erodes {sm_frac * 100:.1f}% of their raw peak-above-clutter "
        f"margin vs {lg_frac * 100:.1f}% for larger ships (and {ice_frac * 100:.1f}% for icebergs)."
    )


def _export_top_errors_csv(rows: List[Dict[str, Any]], out_csv_path: Path, limit: int = 30) -> int:
    """Write top `limit` highest log-loss misclassified chips to CSV and return row count written."""
    errors = sorted(
        (r for r in rows if r["error_category"] != "correct"),
        key=lambda r: r["log_loss"],
        reverse=True,
    )[:limit]
    fieldnames = [
        "id",
        "is_iceberg",
        "true_label",
        "pred_label",
        "error_category",
        "prob_iceberg",
        "log_loss",
        "inc_angle",
        "target_footprint_px",
        "tcr_db",
        "enl_raw",
        "enl_filtered",
        "hh_raw_peak_db",
        "hh_lee7_peak_db",
        "hh_peak_loss_db",
        "hv_raw_peak_db",
        "hv_lee7_peak_db",
        "hv_peak_loss_db",
        "hh_margin_raw_db",
        "hh_margin_lee7_db",
        "hh_margin_loss_frac",
    ]
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with out_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(errors)
    return len(errors)


def main() -> int:
    args = _parse_args()
    if not args.train_json.exists():
        print(f"ERROR: train.json not found at {args.train_json}", file=sys.stderr)
        return 1

    print(f"Loading dataset: {args.train_json}")
    with args.train_json.open("r", encoding="utf-8") as f:
        records: List[Dict[str, Any]] = json.load(f)

    if args.oof_npy is not None:
        probs = _load_oof_probs(args.oof_npy, expected_count=len(records))
        prob_source = f"true OOF probabilities from {args.oof_npy}"
        print(f"Loaded true out-of-fold probabilities ({len(probs)} chips) from {args.oof_npy}.")
    else:
        print(
            "WARNING: --oof-npy not provided. Running shipped ONNX models (sar_effv2s_v2.onnx + "
            "sar_small_cnn_v2.onnx) across train.json; metrics below are IN-SAMPLE inspection only "
            "and underestimate generalization error.",
            file=sys.stderr,
        )
        probs = _predict_insample_onnx(records, args.models_dir)
        prob_source = f"IN-SAMPLE shipped ONNX ensemble from {args.models_dir}"

    clutter_mask, center_mask = _build_masks()
    rows = [
        _analyze_chip(rec, float(prob), clutter_mask, center_mask)
        for rec, prob in zip(records, probs)
    ]

    _print_grouped_summary(rows, prob_source_label=prob_source)
    _print_small_ship_lee_verdict(rows)

    written = _export_top_errors_csv(rows, args.out_csv, limit=30)
    print(f"\nExported top {written} highest-loss misclassifications to: {args.out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
