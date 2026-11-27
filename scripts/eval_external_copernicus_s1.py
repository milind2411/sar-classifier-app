#!/usr/bin/env python3
"""
Cross-Dataset Zero-Shot Generalization Audit on Real Arctic Sentinel-1 Scenes.

Cross-references:
  1. Real Arctic Sentinel-1 IW/EW GRD dual-polarization GeoTIFF scenes via the
     Copernicus Data Space Ecosystem (CDSE) STAC v1 API (`https://stac.dataspace.copernicus.eu/v1`), and
  2. Independent operational iceberg vector observations from the Copernicus Marine Service
     Arctic SAR Iceberg product (`SEAICE_ARC_SEAICE_L4_NRT_OBSERVATIONS_011_007`, via
     `copernicusmarine` Python API or local DMI ESRI Shapefile / GeoJSON exports).

Extracts 75x75 dual-polarization (`HH`, `HV` in dB) chips around verified iceberg points
and open-ocean / vessel reference points, evaluates the frozen `v3` and `v3-lite` ONNX stacks
zero-shot (no retraining), and outputs a structured JSON audit report covering OOD recall,
Mondrian conformal coverage, Expected Calibration Error (ECE), and temperature calibration shift.

Usage:
    # Query live CDSE STAC + Copernicus Marine labels (requires CMEMS login & downloaded S1 GeoTIFFs)
    python scripts/eval_external_copernicus_s1.py \\
        --bbox -54.5 64.0 -48.0 70.0 \\
        --start 2025-05-01 --end 2025-05-10 \\
        --scene-tiff path/to/arctic_s1_grd_hh_hv.tif \\
        --cmems-download-dir local_data/cmems_icebergs \\
        --output local_data/v3_eval/copernicus_arctic_audit.json

    # Self-contained offline validation (synthetic Arctic GeoTIFF + vector points, real ONNX stacks)
    python scripts/eval_external_copernicus_s1.py --dry-run-synthetic
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import struct
import sys
from typing import Any, Dict, List, Optional, Tuple
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for p in (str(BACKEND_DIR), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from inference_v3 import SARClassifierV3  # noqa: E402
from routers.scene import _load_geotiff_arrays  # noqa: E402

CMEMS_ICEBERG_PRODUCT_ID = "SEAICE_ARC_SEAICE_L4_NRT_OBSERVATIONS_011_007"
DEFAULT_CMEMS_DATASET_ID = "cmems_sat-si_arc_berg-point_nrt_iw_d"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "local_data" / "v3_eval" / "copernicus_arctic_audit.json"
CHIP_SIZE = 75


# ─── Geospatial Label Readers & Coordinate Mapping ──────────────────────────

def _read_point_shapefile_bytes(data: bytes) -> List[Tuple[float, float]]:
    """
    Minimal pure-stdlib parser for ESRI Point / Polygon centroid records from raw `.shp` bytes
    so DMI Sentinel-1 Arctic iceberg shapefiles parse cleanly without GDAL/geopandas.
    """
    if len(data) < 100:
        return []
    pos = 100
    pts: List[Tuple[float, float]] = []
    while pos + 8 <= len(data):
        _rec_num, content_words = struct.unpack(">ii", data[pos : pos + 8])
        pos += 8
        rec_bytes = content_words * 2
        if pos + rec_bytes > len(data) or rec_bytes < 4:
            break
        shape_type = struct.unpack("<i", data[pos : pos + 4])[0]
        if shape_type in (1, 11, 21) and rec_bytes >= 20:  # Point / PointZ / PointM
            x, y = struct.unpack("<dd", data[pos + 4 : pos + 20])
            pts.append((float(x), float(y)))
        elif shape_type in (3, 5, 13, 15, 23, 25) and rec_bytes >= 36:  # Polyline/Polygon bbox centroid
            xmin, ymin, xmax, ymax = struct.unpack("<dddd", data[pos + 4 : pos + 36])
            pts.append((0.5 * (xmin + xmax), 0.5 * (ymin + ymax)))
        pos += rec_bytes
    return pts


def _read_point_shapefile_stdlib(shp_path: Path) -> List[Tuple[float, float]]:
    """Read ESRI `.shp` file from disk via stdlib byte parser."""
    return _read_point_shapefile_bytes(shp_path.read_bytes())


def load_cmems_iceberg_points(
    cmems_dir: Optional[Path] = None,
    labels_file: Optional[Path] = None,
    bbox: Optional[List[float]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    fetch_live: bool = False,
    cmems_dataset_id: str = DEFAULT_CMEMS_DATASET_ID,
) -> List[Dict[str, Any]]:
    """
    Load verified iceberg locations (and optional vessel/ocean negative references) from
    Copernicus Marine `SEAICE_ARC_SEAICE_L4_NRT_OBSERVATIONS_011_007` shapefiles (including `.zip`),
    GeoJSON, or JSON exports.
    """
    _ = end_date  # copernicusmarine.get() selects static shapefile archives via filename `filter`
    records: List[Dict[str, Any]] = []

    if fetch_live and cmems_dir is not None:
        try:
            import copernicusmarine
        except ImportError as exc:
            raise ImportError(
                "Install `copernicusmarine` (`pip install copernicusmarine`) to download "
                f"{CMEMS_ICEBERG_PRODUCT_ID} automatically."
            ) from exc

        cmems_dir.mkdir(parents=True, exist_ok=True)
        get_kwargs: Dict[str, Any] = {
            "dataset_id": cmems_dataset_id,
            "output_directory": str(cmems_dir),
        }
        if start_date:
            yyyymm = start_date[:7].replace("-", "")
            if yyyymm:
                get_kwargs["filter"] = f"*{yyyymm}*"
        copernicusmarine.get(**get_kwargs)

    if labels_file is not None and labels_file.exists():
        suffix = labels_file.suffix.lower()
        if suffix in (".json", ".geojson"):
            payload = json.loads(labels_file.read_text(encoding="utf-8"))
            feats = payload.get("features", payload if isinstance(payload, list) else [])
            for f in feats:
                if "geometry" in f:
                    coords = f["geometry"]["coordinates"]
                    if isinstance(coords[0], list):
                        flat = coords[0] if not isinstance(coords[0][0], list) else coords[0][0]
                        lon = float(np.mean([p[0] for p in flat]))
                        lat = float(np.mean([p[1] for p in flat]))
                    else:
                        lon, lat = float(coords[0]), float(coords[1])
                    props = f.get("properties", {})
                    lbl = int(props.get("is_iceberg", 1))
                    records.append({"x": lon, "y": lat, "is_iceberg": lbl})
                elif "x" in f and "y" in f:
                    records.append({"x": float(f["x"]), "y": float(f["y"]), "is_iceberg": int(f.get("is_iceberg", 1))})
        elif suffix == ".shp":
            for x, y in _read_point_shapefile_stdlib(labels_file):
                records.append({"x": x, "y": y, "is_iceberg": 1})
        elif suffix == ".zip":
            with zipfile.ZipFile(labels_file, "r") as zf:
                for member in sorted(zf.namelist()):
                    if member.lower().endswith(".shp"):
                        for x, y in _read_point_shapefile_bytes(zf.read(member)):
                            records.append({"x": x, "y": y, "is_iceberg": 1})

    if cmems_dir is not None and cmems_dir.exists() and not records:
        shp_files = sorted(cmems_dir.rglob("*.shp"))
        if shp_files:
            for shp_path in shp_files:
                for x, y in _read_point_shapefile_stdlib(shp_path):
                    records.append({"x": x, "y": y, "is_iceberg": 1})
        else:
            for zip_path in sorted(cmems_dir.rglob("*.zip")):
                with zipfile.ZipFile(zip_path, "r") as zf:
                    for member in sorted(zf.namelist()):
                        if member.lower().endswith(".shp"):
                            for x, y in _read_point_shapefile_bytes(zf.read(member)):
                                records.append({"x": x, "y": y, "is_iceberg": 1})

    if bbox and len(bbox) == 4:
        w, s, e, n = bbox
        records = [
            r
            for r in records
            if not (abs(r["x"]) <= 180.0 and abs(r["y"]) <= 90.0)
            or (w <= r["x"] <= e and s <= r["y"] <= n)
        ]

    return records


def extract_chips_around_points(
    band1_db: np.ndarray,
    band2_db: np.ndarray,
    bounds: Optional[List[float]],
    points: List[Dict[str, Any]],
    chip_size: int = CHIP_SIZE,
    scene_crs: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    """
    Extract centered 75x75 dual-pol dB chips for geolocated points inside GeoTIFF bounds.
    Reprojects geographic EPSG:4326 points into projected `scene_crs` via `pyproj` when needed.
    """
    h, w = band1_db.shape
    half = chip_size // 2
    chips: List[Dict[str, Any]] = []
    labels: List[int] = []

    is_projected = bool(scene_crs and scene_crs.strip().upper() != "EPSG:4326")
    transformer = None

    for pt in points:
        if "row" in pt and "col" in pt:
            r_center, c_center = int(pt["row"]), int(pt["col"])
        elif bounds is not None and len(bounds) == 4:
            px, py = float(pt["x"]), float(pt["y"])
            if is_projected and abs(px) <= 180.0 and abs(py) <= 90.0:
                if transformer is None:
                    try:
                        import pyproj
                    except ImportError as exc:
                        raise ImportError(
                            f"Install `pyproj` (`pip install pyproj`) to reproject EPSG:4326 label "
                            f"coordinates into projected scene CRS '{scene_crs}'."
                        ) from exc
                    transformer = pyproj.Transformer.from_crs("EPSG:4326", scene_crs, always_xy=True)
                px, py = transformer.transform(px, py)

            xmin, ymin, xmax, ymax = bounds
            if not (xmin <= px <= xmax and ymin <= py <= ymax):
                continue
            c_center = max(0, min(w - 1, int(math.floor((px - xmin) / max(xmax - xmin, 1e-9) * w))))
            r_center = max(0, min(h - 1, int(math.floor((ymax - py) / max(ymax - ymin, 1e-9) * h))))
        else:
            continue

        r0 = r_center - half
        c0 = c_center - half
        if r0 < 0 or c0 < 0 or r0 + chip_size > h or c0 + chip_size > w:
            continue

        c1 = band1_db[r0 : r0 + chip_size, c0 : c0 + chip_size]
        c2 = band2_db[r0 : r0 + chip_size, c0 : c0 + chip_size]
        if not (np.isfinite(c1).all() and np.isfinite(c2).all()):
            continue

        chips.append(
            {
                "band_1": c1.flatten().tolist(),
                "band_2": c2.flatten().tolist(),
                "is_iceberg": int(pt.get("is_iceberg", 1)),
                "center_row": r_center,
                "center_col": c_center,
            }
        )
        labels.append(int(pt.get("is_iceberg", 1)))

    return chips, np.array(labels, dtype=np.int64)


# ─── OOD Metrics, ECE, Calibration Shift & Conformal Evaluation ─────────────

def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error on predicted confidence `max(p, 1 - p)`."""
    if len(y) == 0:
        return 0.0
    conf = np.maximum(probs, 1.0 - probs)
    acc = ((probs >= 0.5).astype(int) == y).astype(np.float64)
    edges = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if mask.any():
            ece += (float(mask.sum()) / len(y)) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return round(float(ece), 5)


def evaluate_frozen_model_zero_shot(
    chips: List[Dict[str, Any]], variant: str = "v3"
) -> Dict[str, Any]:
    """Run frozen ONNX stack (`v3` or `v3-lite`) zero-shot and summarize OOD + conformal metrics."""
    y = np.array([c["is_iceberg"] for c in chips], dtype=np.int64)
    probs = np.zeros(len(chips), dtype=np.float64)
    preds = np.zeros(len(chips), dtype=np.int64)

    conformal_covered = 0
    conformal_ice_covered = 0
    conformal_singleton = 0
    conformal_ambiguous = 0

    for idx, chip in enumerate(chips):
        out = (
            SARClassifierV3.predict_lite(chip["band_1"], chip["band_2"])
            if variant == "v3-lite"
            else SARClassifierV3.predict(chip["band_1"], chip["band_2"])
        )
        probs[idx] = float(out["probability_iceberg"])
        preds[idx] = 1 if out["predicted_class"] == "iceberg" else 0
        conf_block = out.get("conformal") or {}
        pset = conf_block.get("prediction_set", [])
        true_str = "Iceberg" if y[idx] == 1 else "Ship"
        if true_str in pset:
            conformal_covered += 1
            if y[idx] == 1:
                conformal_ice_covered += 1
        if len(pset) == 1:
            conformal_singleton += 1
        if conf_block.get("is_ambiguous"):
            conformal_ambiguous += 1

    n = max(1, len(y))
    ice_mask = y == 1
    ship_mask = y == 0
    p_clip = np.clip(probs, 1e-7, 1.0 - 1e-7)
    ood_logloss = float(-np.mean(y * np.log(p_clip) + (1 - y) * np.log(1 - p_clip)))
    brier = float(np.mean((probs - y) ** 2))

    # Fit scalar temperature shift only when both positive (iceberg) and negative (ship) classes exist
    if ice_mask.any() and ship_mask.any():
        from scipy.optimize import minimize_scalar

        logits = np.log(p_clip / (1.0 - p_clip))
        temp_fit: Optional[float] = round(
            float(
                minimize_scalar(
                    lambda t: float(
                        -np.mean(
                            y * np.log(np.clip(1.0 / (1.0 + np.exp(-logits / t)), 1e-7, 1 - 1e-7))
                            + (1 - y) * np.log(1 - np.clip(1.0 / (1.0 + np.exp(-logits / t)), 1e-7, 1 - 1e-7))
                        )
                    ),
                    bounds=(0.25, 5.0),
                    method="bounded",
                ).x
            ),
            4,
        )
        temp_note = None
    else:
        temp_fit = None
        temp_note = "requires_both_classes"

    v3_cfg = json.loads((BACKEND_DIR / "models" / "v3_config.json").read_text(encoding="utf-8"))
    id_metrics = (
        v3_cfg.get("v3_lite", {}).get("nested_cv_metrics", {})
        if variant == "v3-lite"
        else v3_cfg.get("nested_cv_metrics", {})
    )
    id_logloss = id_metrics.get("full_logloss")

    return {
        "model": variant,
        "num_chips": int(len(y)),
        "num_icebergs": int(ice_mask.sum()),
        "num_reference_negatives": int(ship_mask.sum()),
        "overall_accuracy": round(float(np.mean(preds == y)), 5),
        "iceberg_recall": round(float(np.mean(preds[ice_mask] == 1)), 5) if ice_mask.any() else None,
        "ship_specificity": round(float(np.mean(preds[ship_mask] == 0)), 5) if ship_mask.any() else None,
        "ood_logloss": round(ood_logloss, 5),
        "id_nested_cv_logloss": id_logloss,
        "logloss_calibration_shift": round(ood_logloss - float(id_logloss), 5) if id_logloss is not None else None,
        "ood_fitted_temperature_shift": temp_fit,
        "temperature_shift_note": temp_note,
        "brier_score": round(brier, 5),
        "ece_10bin": compute_ece(probs, y, n_bins=10),
        "mondrian_conformal": {
            "overall_coverage": round(conformal_covered / n, 5),
            "iceberg_coverage": round(conformal_ice_covered / int(ice_mask.sum()), 5) if ice_mask.any() else None,
            "singleton_rate": round(conformal_singleton / n, 5),
            "ambiguous_rate": round(conformal_ambiguous / n, 5),
        },
    }


def _generate_synthetic_arctic_fixture() -> Tuple[bytes, List[Dict[str, Any]]]:
    """Create an in-memory 2-band Arctic S1 GeoTIFF + matched iceberg/vessel coordinates for dry-run checks."""
    import io
    import tifffile

    rng = np.random.default_rng(123)
    h, w = 260, 260
    # Typical open-ocean C-band clutter around -24 dB HH, -30 dB HV in linear intensity
    hh_db = rng.normal(-24.0, 2.2, (h, w)).astype(np.float32)
    hv_db = rng.normal(-30.0, 1.8, (h, w)).astype(np.float32)

    # Inject 3 extended glacial icebergs (high HV volumetric scatter) + 3 bright specular ships (high HH/HV delta)
    pixel_specs = [
        (70, 80, 1),
        (120, 160, 1),
        (180, 90, 1),
        (75, 180, 0),
        (130, 60, 0),
        (185, 170, 0),
    ]
    points = []
    for r, c, lbl in pixel_specs:
        if lbl == 1:
            hh_db[r - 4 : r + 5, c - 4 : c + 5] += 13.0
            hv_db[r - 4 : r + 5, c - 4 : c + 5] += 12.5
        else:
            hh_db[r - 1 : r + 2, c - 1 : c + 2] += 18.0
            hv_db[r - 1 : r + 2, c - 1 : c + 2] += 7.0
        # Store projected UTM coordinates so GeoTIFF bounds -> pixel mapping is exercised directly
        points.append({"x": 500000.0 + c * 10.0, "y": 7703000.0 - r * 10.0, "is_iceberg": lbl})

    hh_lin = np.power(10.0, hh_db / 10.0).astype(np.float32)
    hv_lin = np.power(10.0, hv_db / 10.0).astype(np.float32)
    buf = io.BytesIO()
    extratags = [
        (33550, "d", 3, (10.0, 10.0, 0.0), True),
        (33922, "d", 6, (0.0, 0.0, 0.0, 500000.0, 7703000.0, 0.0), True),
        (34735, "H", 8, (1, 1, 0, 1, 3072, 0, 1, 32622), True),
    ]
    tifffile.imwrite(buf, np.stack([hh_lin, hv_lin], axis=0), photometric="minisblack", extratags=extratags)
    return buf.getvalue(), points


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Zero-shot cross-dataset Arctic Sentinel-1 generalization audit against Copernicus Marine 011_007."
    )
    parser.add_argument("--scene-tiff", type=Path, default=None, help="Local dual-band Sentinel-1 IW/EW GeoTIFF.")
    parser.add_argument("--labels-file", type=Path, default=None, help="DMI iceberg .shp, .zip, or .geojson file.")
    parser.add_argument("--cmems-download-dir", type=Path, default=None, help="Directory for Copernicus Marine product files.")
    parser.add_argument(
        "--cmems-dataset-id",
        default=DEFAULT_CMEMS_DATASET_ID,
        help="CMEMS dataset ID within product 011_007 (default IW: 'cmems_sat-si_arc_berg-point_nrt_iw_d'; use 'cmems_sat-si_arc_berg-point_nrt_ew_d' for EW scenes).",
    )
    parser.add_argument("--fetch-cmems", action="store_true", help="Invoke copernicusmarine.get() on product 011_007.")
    parser.add_argument("--query-stac", action="store_true", help="Include matching CDSE STAC v1 scene metadata in report.")
    parser.add_argument("--bbox", nargs=4, type=float, default=[-54.5, 64.0, -48.0, 70.0])
    parser.add_argument("--start", default="2025-05-01")
    parser.add_argument("--end", default="2025-05-10")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--dry-run-synthetic", action="store_true", help="Verify end-to-end pipeline with synthetic Arctic GeoTIFF.")
    args = parser.parse_args(argv)

    stac_items = []
    if args.query_stac:
        from fetch_cdse_sentinel1 import search_sentinel1_grd, summarize_features

        stac_items = summarize_features(
            search_sentinel1_grd(bbox=args.bbox, start_date=args.start, end_date=args.end, limit=5)
        )

    if args.dry_run_synthetic:
        tif_bytes, points = _generate_synthetic_arctic_fixture()
        b1_db, b2_db, _ang, _mask, px_m, bounds, crs = _load_geotiff_arrays(tif_bytes, default_inc_angle=39.0)
        mode = "synthetic_dry_run"
    else:
        if args.scene_tiff is None or not args.scene_tiff.exists():
            raise FileNotFoundError(
                "Provide `--scene-tiff path/to/s1_grd.tif` (or run with `--dry-run-synthetic`)."
            )
        tif_bytes = args.scene_tiff.read_bytes()
        b1_db, b2_db, _ang, _mask, px_m, bounds, crs = _load_geotiff_arrays(tif_bytes, default_inc_angle=39.0)
        points = load_cmems_iceberg_points(
            cmems_dir=args.cmems_download_dir,
            labels_file=args.labels_file,
            bbox=args.bbox,
            start_date=args.start,
            end_date=args.end,
            fetch_live=args.fetch_cmems,
            cmems_dataset_id=args.cmems_dataset_id,
        )
        mode = "real_copernicus_s1_audit"

    if not points:
        raise RuntimeError(
            f"No iceberg/reference coordinates loaded (product={CMEMS_ICEBERG_PRODUCT_ID}). "
            "Supply `--labels-file` or `--cmems-download-dir --fetch-cmems`."
        )

    median_hh_db = round(float(np.nanmedian(b1_db)), 3)
    median_hv_db = round(float(np.nanmedian(b2_db)), 3)
    radiometry_warnings: List[str] = []
    if not (-35.0 <= median_hh_db <= -5.0):
        radiometry_warnings.append(
            f"median_hh_db ({median_hh_db:.2f} dB) outside open-ocean C-band range [-35.0, -5.0] dB; verify GRD sigma0 calibration vs uncalibrated DN."
        )
    if px_m is None:
        radiometry_warnings.append(
            "pixel_spacing_m missing from GeoTIFF metadata; cannot verify alignment with [7.5, 15.0] m/px Statoil IW training scale."
        )
    elif not (7.5 <= float(px_m) <= 15.0):
        radiometry_warnings.append(
            f"pixel_spacing_m ({float(px_m):.2f} m/px) outside [7.5, 15.0] m/px Statoil IW training scale; spatial resolution mismatch."
        )

    chips, _ = extract_chips_around_points(
        b1_db, b2_db, bounds, points, chip_size=CHIP_SIZE, scene_crs=crs
    )
    if not chips:
        raise RuntimeError("No valid interior 75x75 chips fell inside scene boundaries.")

    v3_report = evaluate_frozen_model_zero_shot(chips, variant="v3")
    v3_lite_report = evaluate_frozen_model_zero_shot(chips, variant="v3-lite")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_mode": mode,
        "cmems_product_id": CMEMS_ICEBERG_PRODUCT_ID,
        "cmems_dataset_id": args.cmems_dataset_id,
        "cdse_stac_endpoint": "https://stac.dataspace.copernicus.eu/v1",
        "scene_metadata": {
            "shape_px": [int(b1_db.shape[0]), int(b1_db.shape[1])],
            "pixel_spacing_m": px_m,
            "bounds": bounds,
            "crs": crs,
            "median_hh_db": median_hh_db,
            "median_hv_db": median_hv_db,
            "radiometry_warnings": radiometry_warnings,
        },
        "stac_matched_products": stac_items,
        "evaluations": {
            "v3": v3_report,
            "v3-lite": v3_lite_report,
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved zero-shot audit report -> {args.output}")
    print(json.dumps(report["evaluations"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
