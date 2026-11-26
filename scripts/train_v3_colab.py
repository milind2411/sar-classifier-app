# Self-contained Google Colab v3 training script (generated from scripts/train_v3_colab.ipynb).
# Upload train_v3_colab.ipynb via File -> Upload notebook in Colab, OR run this .py directly.


# %% [markdown]
# # v3 SAR Ship vs. Iceberg Colab Training Pipeline
#
# This self-contained Google Colab notebook trains and cross-validates the **v3** Sentinel-1 Ship vs. Iceberg classification ensemble on the Statoil/C-CORE dataset (`train.json`, N=1,604).
#
# ### Key Design Upgrades Over v2
# - **Eliminates v2's `7x7` Lee peak erosion** on vision models by using unfiltered raw dB (`[HH, HV, (HH+HV)/2]`) for `small_cnn_raw` and `convnext_tiny`, plus a raw-dB + nonlinear linear-power hybrid (`[HH_dB, HV_dB, log1p((10^(HH/10)+10^(HV/10))*100)]`) for `densenet121`.
# - **Enriches classical GBDT diversity (`xgb_angle_free`)** with **58 strictly angle-free features**: 48 canonical `5x5` Lee GLCM + clutter moments plus 10 raw dB target morphology & radiometry features (footprint area, eccentricity, axis ratio, solidity, raw HH/HV peak-to-background ratio, linear TCR dB, log center linear power, `7x7` Lee attenuation loss, raw pol peak diff).
# - **Zero-leakage validation & calibration**: Deterministic `0.5°` coarse angle-grouped 5-fold CV (`StratifiedGroupKFold`, `"na"` isolated as group `-1`), strict `inc_angle` exclusion from all models/post-processing, fold-only `(mean, std)` normalization baked directly into exported NHWC-input ONNX graphs, and nested 5-fold temperature scaling + L2 `LogisticRegression(C=0.5)` stacking + inner-CV selective confidence thresholding (`>= 97.0%` target accuracy).
#
# > **Colab Setup**: Before running, select a GPU runtime (**Runtime -> Change runtime type -> T4 / L4 / A100 GPU**) for fast training of `convnext_tiny` and `densenet121`.

# %%
import importlib.util
import os
import random
import subprocess
import sys
from pathlib import Path

# Check which required packages are already present before installing (Colab pre-installs torch, scipy, sklearn, xgboost, matplotlib)
REQUIRED_PACKAGES = {
    "numpy": "numpy",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "xgboost": "xgboost",
    "matplotlib": "matplotlib",
    "torch": "torch",
    "timm": "timm",
    "onnx": "onnx",
    "onnxscript": "onnxscript",
    "onnxruntime": "onnxruntime",
}
missing = [pip_name for mod, pip_name in REQUIRED_PACKAGES.items() if importlib.util.find_spec(mod) is None]
if missing:
    print(f"Installing missing Colab dependencies: {missing}")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
else:
    print("All required dependencies are already installed.")

import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
import xgboost as xgb

SEED = 42


def seed_everything(seed: int = SEED) -> None:
    """Pin RNG seeds across Python, NumPy, and PyTorch for reproducible fold execution."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(SEED)
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ARTIFACTS_DIR = Path("v3_artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
print(
    f"PyTorch {torch.__version__} | timm {timm.__version__} | xgboost {xgb.__version__} "
    f"| onnx {onnx.__version__} | ort {ort.__version__} | Device: {DEVICE} ({gpu_name})"
)
print(f"Artifacts output directory: {ARTIFACTS_DIR.resolve()}")

# %% [markdown]
# > **Preflight Check**: Verify above that `Device: cuda` is active before launching multi-fold training (CPU-only execution on `convnext_tiny` and `densenet121` will be slow).
#
# ---
#
# ## 1. Dataset Discovery, Integrity Audit & Exploratory Visuals
#
# The cell below locates Statoil/C-CORE `train.json` (`N=1,604`), verifies record counts and array lengths (`5,625 = 75x75` per band), checks for `NaN`/`Inf` values or duplicate chip IDs, and visualizes class balance, missing `"na"` incidence-angle clusters, and raw HH peak vs. target footprint structure.
#
# **Anti-leakage quarantine**: `inc_angle` is loaded *only* for exploratory diagnostics and the deterministic `0.5°` fold grouping in Section 2, then excluded from every downstream feature matrix, dataset loader, model input, loss, and post-processor.

# %%
import json
from scipy.ndimage import label as nd_label


def find_or_upload_train_json() -> Path:
    """Locate Statoil/C-CORE train.json locally, on mounted Google Drive, or via Colab upload."""
    candidates = [
        Path("train.json"),
        Path("local_data/train.json"),
        Path("/content/train.json"),
        Path("/kaggle/input/statoil-iceberg-classifier-challenge/train.json"),
    ]
    for path in candidates:
        if path.exists():
            return path

    if "google.colab" in sys.modules:
        drive_root = Path("/content/drive")
        my_drive = drive_root / "MyDrive"
        if not my_drive.exists():
            from google.colab import drive
            print("Mounting Google Drive to search for train.json...")
            drive.mount(str(drive_root))
        if my_drive.exists():
            matches = sorted(my_drive.rglob("train.json"))
            if matches:
                print(f"Found train.json on Google Drive: {matches[0]}")
                return matches[0]

        from google.colab import files
        print("train.json not found locally or in Google Drive. Prompting Colab file upload...")
        uploaded = files.upload()
        for fname in uploaded:
            if fname.endswith(".json"):
                return Path(fname)

    raise FileNotFoundError(
        "Could not locate train.json. Place it in ./train.json, ./local_data/train.json, "
        "/content/train.json, or upload it via Colab."
    )


TRAIN_JSON_PATH = find_or_upload_train_json()
print(f"Loading dataset from: {TRAIN_JSON_PATH}")
with TRAIN_JSON_PATH.open("r", encoding="utf-8") as f:
    raw_records = json.load(f)

N_CHIPS = len(raw_records)
chip_ids = [str(r["id"]) for r in raw_records]
assert len(set(chip_ids)) == N_CHIPS, "Duplicate chip IDs detected in train.json!"

y_all = np.array([int(r["is_iceberg"]) for r in raw_records], dtype=np.int64)
raw_bands = np.empty((N_CHIPS, 75, 75, 2), dtype=np.float32)
inc_angles_split_only = []
missing_angle_mask = np.zeros(N_CHIPS, dtype=bool)

for idx, rec in enumerate(raw_records):
    b1 = np.asarray(rec["band_1"], dtype=np.float32)
    b2 = np.asarray(rec["band_2"], dtype=np.float32)
    if b1.shape != (5625,) or b2.shape != (5625,):
        raise ValueError(f"Chip {rec['id']} has invalid shape: band_1={b1.shape}, band_2={b2.shape}")
    raw_bands[idx, :, :, 0] = b1.reshape(75, 75)
    raw_bands[idx, :, :, 1] = b2.reshape(75, 75)

    ang = rec.get("inc_angle", "na")
    if ang in (None, "na", "") or (isinstance(ang, float) and np.isnan(ang)):
        inc_angles_split_only.append(None)
        missing_angle_mask[idx] = True
    else:
        inc_angles_split_only.append(float(ang))

nan_count = int(np.isnan(raw_bands).sum())
inf_count = int(np.isinf(raw_bands).sum())
n_ships = int(np.sum(y_all == 0))
n_icebergs = int(np.sum(y_all == 1))
n_na = int(missing_angle_mask.sum())
na_iceberg_rate = float(np.mean(y_all[missing_angle_mask])) if n_na > 0 else 0.0

print(
    f"Dataset integrity verified: N={N_CHIPS} | Ships={n_ships} ({100*n_ships/N_CHIPS:.1f}%) "
    f"| Icebergs={n_icebergs} ({100*n_icebergs/N_CHIPS:.1f}%)"
)
print(
    f"Array check: shape={raw_bands.shape}, dtype={raw_bands.dtype}, NaNs={nan_count}, Infs={inf_count} "
    f"| HH range=[{raw_bands[...,0].min():.2f}, {raw_bands[...,0].max():.2f}] dB, "
    f"HV range=[{raw_bands[...,1].min():.2f}, {raw_bands[...,1].max():.2f}] dB"
)
print(
    f"Missing inc_angle ('na'): {n_na}/{N_CHIPS} chips ({100*n_na/N_CHIPS:.1f}%), "
    f"iceberg fraction among 'na'={na_iceberg_rate*100:.1f}% (confirming why 'na' must be grouped & excluded from features)"
)

# EDA diagnostics: class balance, angle clusters, and raw HH peak vs target footprint
clutter_mask = np.ones((75, 75), dtype=bool)
clutter_mask[25:50, 25:50] = False
center_mask = ~clutter_mask
struct8 = np.ones((3, 3), dtype=int)

hh_peaks = raw_bands[:, :, :, 0].max(axis=(1, 2))
footprints = np.zeros(N_CHIPS, dtype=np.int32)
for i in range(N_CHIPS):
    hh = raw_bands[i, :, :, 0]
    thr = float(np.mean(hh[clutter_mask]) + 3.0 * np.std(hh[clutter_mask]))
    lbl, _ = nd_label(hh > thr, structure=struct8)
    cids = np.unique(lbl[center_mask])
    cids = cids[cids > 0]
    footprints[i] = max((int(np.sum(lbl == cid)) for cid in cids), default=0)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
axes[0].bar(["Ship (0)", "Iceberg (1)"], [n_ships, n_icebergs], color=["#2563eb", "#059669"])
axes[0].set_title("Class Distribution (N=1,604)")
axes[0].set_ylabel("Chips")
for i, cnt in enumerate([n_ships, n_icebergs]):
    axes[0].text(i, cnt + 15, str(cnt), ha="center", fontweight="bold")

valid_ship_ang = [a for a, yv in zip(inc_angles_split_only, y_all) if a is not None and yv == 0]
valid_ice_ang = [a for a, yv in zip(inc_angles_split_only, y_all) if a is not None and yv == 1]
axes[1].hist([valid_ship_ang, valid_ice_ang], bins=24, stacked=True, color=["#2563eb", "#059669"], label=["Ship", "Iceberg"])
axes[1].set_title(f"Incidence Angle Distribution ('na' quarantined: {n_na})")
axes[1].set_xlabel("inc_angle (deg, split grouping only)")
axes[1].set_ylabel("Chips")
axes[1].legend()

ship_sel = y_all == 0
ice_sel = y_all == 1
axes[2].scatter(footprints[ship_sel], hh_peaks[ship_sel], s=14, alpha=0.5, color="#2563eb", label="Ship (0)")
axes[2].scatter(footprints[ice_sel], hh_peaks[ice_sel], s=14, alpha=0.5, color="#059669", label="Iceberg (1)")
axes[2].set_title("Raw HH Peak dB vs. Center Footprint")
axes[2].set_xlabel("Raw HH Target Area > mean+3std (px)")
axes[2].set_ylabel("Raw HH Peak (dB)")
axes[2].legend()

plt.tight_layout()
plt.show()

# %% [markdown]
# > **EDA Takeaway**: In Statoil/C-CORE `train.json`, `"na"` incidence-angle rows come from distinct orbital acquisitions (see Section 1's printed class breakdown), and numeric angles cluster along narrow satellite strips. Any CV split that scatters identical angle clusters across train and validation leaks acquisition metadata. Small-footprint low-HH ships also overlap icebergs cleanly on peak intensity alone, underscoring the value of raw dB spatial morphology + linear-power channels.
#
# ---
#
# ## 2. Deterministic Coarse Angle-Grouped 5-Fold CV Splits
#
# We discretize numeric `inc_angle` into `0.5°` bins (`group = int(round(angle / 0.5))`) and assign `"na"` to isolated group `-1`, then run `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` and persist exact train/validation indices to `v3_artifacts/cv_folds.json`. Every model (`xgb_angle_free`, `small_cnn_raw`, `convnext_tiny`, `densenet121`) and the nested meta-learner share these exact splits. Once splits are generated, `inc_angles_split_only` is deleted from memory.

# %%
from sklearn.model_selection import StratifiedGroupKFold

N_SPLITS = 5
coarse_groups = np.array(
    [-1 if ang is None else int(round(ang / 0.5)) for ang in inc_angles_split_only],
    dtype=np.int32,
)
sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

folds_meta = []
fold_of_sample = np.full(N_CHIPS, -1, dtype=np.int32)

print(f"{'Fold':>4} | {'Train':>5} | {'Val':>5} | {'Val Pos%':>8} | {'Val Groups':>10} | {'Includes NA(-1)':>15}")
print("-" * 64)
for fold_idx, (train_idx, val_idx) in enumerate(sgkf.split(np.zeros(N_CHIPS), y_all, groups=coarse_groups)):
    train_groups = set(coarse_groups[train_idx].tolist())
    val_groups = set(coarse_groups[val_idx].tolist())
    assert train_groups.isdisjoint(val_groups), f"Fold {fold_idx} leaks coarse angle groups!"

    fold_of_sample[val_idx] = fold_idx
    val_pos_rate = float(np.mean(y_all[val_idx]))
    has_na = -1 in val_groups

    folds_meta.append({
        "fold": int(fold_idx),
        "train_idx": [int(i) for i in train_idx],
        "val_idx": [int(i) for i in val_idx],
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "val_pos_rate": round(val_pos_rate, 4),
        "val_groups": sorted(int(g) for g in val_groups),
    })
    print(
        f"{fold_idx:>4} | {len(train_idx):>5} | {len(val_idx):>5} | {val_pos_rate*100:>7.2f}% | "
        f"{len(val_groups):>10} | {str(has_na):>15}"
    )

assert np.all((fold_of_sample >= 0) & (fold_of_sample < N_SPLITS)), "Not all chips assigned to a fold!"
assert sum(m["n_val"] for m in folds_meta) == N_CHIPS, "Validation splits do not sum to N!"

cv_folds_payload = {
    "n_samples": N_CHIPS,
    "n_splits": N_SPLITS,
    "random_state": SEED,
    "grouping_rule": "int(round(inc_angle / 0.5)), with 'na' isolated as group -1",
    "fold_of_sample": [int(f) for f in fold_of_sample],
    "folds": folds_meta,
}
cv_folds_path = ARTIFACTS_DIR / "cv_folds.json"
cv_folds_path.write_text(json.dumps(cv_folds_payload, indent=2), encoding="utf-8")
print(f"\nSaved deterministic leak-free CV splits -> {cv_folds_path}")

# Quarantine & erase raw angle vector so no downstream model can ever reference it
del inc_angles_split_only, coarse_groups, missing_angle_mask

# %% [markdown]
# > **Split Check**: Every fold above must show `Train Groups ∩ Val Groups = ∅`, all `"na"` rows isolated in a single fold (`Includes NA(-1) == True` once), and well-balanced validation class rates (~47% icebergs).
#
# ---
#
# ## 3. Model 1: 58-Feature Angle-Free XGBoost (`xgb_angle_free`)
#
# We extract **58 strictly angle-free features** per chip (`"inc_angle"` omitted everywhere):
# - **24 GLCM Haralick features** (`contrast`, `homogeneity`, `energy`, `correlation` across `d ∈ {1, 2}` and 4 orientations) on `5x5` Lee-filtered `HH`, `HV`, and `HH - HV`.
# - **24 first-order clutter moments** (`mean`, `std`, `max`, `min`, `skewness`, `kurtosis`, `peak_to_mean`, `center_energy_ratio`) on `5x5` Lee-filtered `HH`, `HV`, and `HH - HV`.
# - **10 raw dB radiometry & morphology features**: target connected-component area (`> clutter_mean + 3*std`), eccentricity, major/minor axis ratio, convex-hull solidity, raw HH peak-to-background ratio (dB), raw HV peak-to-background ratio (dB), linear-domain `TCR (dB)`, `log1p` center `15x15` total linear power, `7x7` Lee peak attenuation loss (dB), and raw polarization peak difference (`HH_peak - HV_peak`).
#
# We train 5-fold regularized XGBoost with validation early stopping (saving OOF raw margins to `v3_artifacts/oof_gbdt_logits.npy`) and export a full-dataset model (`xgb_baseline_v3.json` + `xgb_metadata_v3.json`) trained for the median CV-selected tree count.

# %%
import math
from scipy.ndimage import uniform_filter
from scipy.spatial import ConvexHull
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

N_LEVELS = 16
GLCM_DISTANCES = [1, 2]
GLCM_DIRECTIONS = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
CENTER_15_SLICE = (slice(30, 45), slice(30, 45))
I_IDX, J_IDX = np.indices((N_LEVELS, N_LEVELS))
DIFF_SQ = (I_IDX - J_IDX) ** 2
HOMO_DENOM = 1.0 + DIFF_SQ


def lee_filter(img: np.ndarray, size: int = 5, eps: float = 1e-6) -> np.ndarray:
    """Adaptive Lee speckle filter reusing global image variance as noise variance."""
    mean = uniform_filter(img, size)
    var = uniform_filter(img ** 2, size) - mean ** 2
    overall_var = np.var(img)
    weight = var / (var + overall_var + eps)
    return mean + weight * (img - mean)


def _compute_glcm_channel(img: np.ndarray, prefix: str) -> dict:
    mn, mx = float(np.min(img)), float(np.max(img))
    if mx > mn:
        q = np.clip(((img - mn) / (mx - mn + 1e-6) * (N_LEVELS - 1)).astype(np.int32), 0, N_LEVELS - 1)
    else:
        q = np.zeros_like(img, dtype=np.int32)
    h, w = q.shape
    feats = {}
    for d in GLCM_DISTANCES:
        contrasts, homos, energies, correlations = [], [], [], []
        for dr, dc in GLCM_DIRECTIONS:
            r_dr, c_dc = dr * d, dc * d
            r1s, r1e = max(0, -r_dr), h - max(0, r_dr)
            c1s, c1e = max(0, -c_dc), w - max(0, c_dc)
            p1 = q[r1s:r1e, c1s:c1e].ravel()
            p2 = q[r1s + r_dr : r1e + r_dr, c1s + c_dc : c1e + c_dc].ravel()
            mat = np.bincount(p1 * N_LEVELS + p2, minlength=N_LEVELS * N_LEVELS).astype(np.float64).reshape(N_LEVELS, N_LEVELS)
            mat = mat + mat.T
            total = mat.sum()
            p = mat / total if total > 0 else np.zeros_like(mat)
            contrasts.append(float(np.sum(DIFF_SQ * p)))
            homos.append(float(np.sum(p / HOMO_DENOM)))
            energies.append(float(np.sum(p ** 2)))
            mu_i, mu_j = float(np.sum(I_IDX * p)), float(np.sum(J_IDX * p))
            sig_i = float(np.sqrt(np.sum((I_IDX - mu_i) ** 2 * p)))
            sig_j = float(np.sqrt(np.sum((J_IDX - mu_j) ** 2 * p)))
            corr = float(np.sum((I_IDX - mu_i) * (J_IDX - mu_j) * p) / (sig_i * sig_j)) if sig_i * sig_j > 1e-9 else 0.0
            correlations.append(corr)
        feats[f"{prefix}_glcm_contrast_d{d}"] = float(np.mean(contrasts))
        feats[f"{prefix}_glcm_homogeneity_d{d}"] = float(np.mean(homos))
        feats[f"{prefix}_glcm_energy_d{d}"] = float(np.mean(energies))
        feats[f"{prefix}_glcm_correlation_d{d}"] = float(np.mean(correlations))
    return feats


def _compute_stats_channel(img: np.ndarray, prefix: str) -> dict:
    flat = img.ravel().astype(np.float64)
    mean_val, std_val = float(np.mean(flat)), float(np.std(flat))
    max_val, min_val = float(np.max(flat)), float(np.min(flat))
    if std_val > 1e-6:
        z = (flat - mean_val) / std_val
        skewness, kurtosis = float(np.mean(z ** 3)), float(np.mean(z ** 4) - 3.0)
    else:
        skewness, kurtosis = 0.0, 0.0
    peak_to_mean = float(max_val / (abs(mean_val) + 1e-6))
    center_crop = img[CENTER_15_SLICE].ravel().astype(np.float64)
    center_ratio = float(np.sum(center_crop ** 2) / (np.sum(flat ** 2) + 1e-6))
    return {
        f"{prefix}_mean": mean_val,
        f"{prefix}_std": std_val,
        f"{prefix}_max": max_val,
        f"{prefix}_min": min_val,
        f"{prefix}_skewness": skewness,
        f"{prefix}_kurtosis": kurtosis,
        f"{prefix}_peak_to_mean": peak_to_mean,
        f"{prefix}_center_energy_ratio": center_ratio,
    }


def _compute_raw_morphology_and_radiometry(hh_raw: np.ndarray, hv_raw: np.ndarray) -> dict:
    """Compute the 10 angle-free raw dB morphology, contrast, power, and Lee-loss features."""
    hh_clutter = hh_raw[clutter_mask]
    hv_clutter = hv_raw[clutter_mask]
    thr = float(np.mean(hh_clutter) + 3.0 * np.std(hh_clutter))
    labeled, _ = nd_label(hh_raw > thr, structure=struct8)
    cids = np.unique(labeled[center_mask])
    cids = cids[cids > 0]

    if len(cids) == 0:
        area, eccentricity, axis_ratio, solidity = 0.0, 0.0, 1.0, 0.0
    else:
        best_cid = max(cids, key=lambda cid: int(np.sum(labeled == cid)))
        rr, cc = np.where(labeled == best_cid)
        n_px = len(rr)
        area = float(n_px)
        if n_px == 1:
            eccentricity, axis_ratio, solidity = 0.0, 1.0, 1.0
        else:
            mu_rr = float(np.mean((rr - rr.mean()) ** 2)) + 1.0 / 12.0
            mu_cc = float(np.mean((cc - cc.mean()) ** 2)) + 1.0 / 12.0
            mu_rc = float(np.mean((rr - rr.mean()) * (cc - cc.mean())))
            common = math.sqrt(4.0 * mu_rc * mu_rc + (mu_rr - mu_cc) ** 2)
            lam_maj = max(0.5 * (mu_rr + mu_cc + common), 1e-9)
            lam_min = max(0.5 * (mu_rr + mu_cc - common), 1e-9)
            eccentricity = math.sqrt(max(0.0, 1.0 - lam_min / lam_maj))
            axis_ratio = min(math.sqrt(lam_maj / lam_min), 50.0)
            # Pixel-corner expansion guarantees well-defined non-zero 2D convex hull area
            corners = np.vstack([
                np.column_stack([rr - 0.5, cc - 0.5]),
                np.column_stack([rr - 0.5, cc + 0.5]),
                np.column_stack([rr + 0.5, cc - 0.5]),
                np.column_stack([rr + 0.5, cc + 0.5]),
            ])
            hull_area = float(ConvexHull(corners).volume)
            solidity = min(1.0, area / max(hull_area, area))

    hh_peak = float(np.max(hh_raw))
    hv_peak = float(np.max(hv_raw))
    p_hh = np.power(10.0, np.clip(hh_raw, -60.0, 60.0) / 10.0, dtype=np.float64)
    p_hv = np.power(10.0, np.clip(hv_raw, -60.0, 60.0) / 10.0, dtype=np.float64)
    tcr_db = float(10.0 * np.log10(max(1e-6, float(np.mean(p_hh[CENTER_15_SLICE])) / (float(np.mean(p_hh[clutter_mask])) + 1e-9))))
    log_center_power = float(np.log1p(np.sum(p_hh[CENTER_15_SLICE] + p_hv[CENTER_15_SLICE])))
    hh_lee7 = lee_filter(hh_raw, size=7, eps=1e-8)

    return {
        "raw_target_area_px": area,
        "raw_target_eccentricity": eccentricity,
        "raw_target_axis_ratio": axis_ratio,
        "raw_target_solidity": solidity,
        "raw_peak_to_bg_hh_db": hh_peak - float(np.mean(hh_clutter)),
        "raw_peak_to_bg_hv_db": hv_peak - float(np.mean(hv_clutter)),
        "linear_tcr_db": tcr_db,
        "log_center_linear_power": log_center_power,
        "lee7_peak_loss_hh_db": hh_peak - float(np.max(hh_lee7)),
        "raw_pol_peak_diff_db": hh_peak - hv_peak,
    }


def extract_angle_free_58_features(raw_bands_arr: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Extract (N, 58) strictly angle-free features across the entire chip array."""
    rows, names = [], None
    for i in range(raw_bands_arr.shape[0]):
        hh_raw = raw_bands_arr[i, :, :, 0]
        hv_raw = raw_bands_arr[i, :, :, 1]
        f_b1 = lee_filter(hh_raw, size=5, eps=1e-6)
        f_b2 = lee_filter(hv_raw, size=5, eps=1e-6)
        f_diff = f_b1 - f_b2

        feats = {}
        feats.update(_compute_glcm_channel(f_b1, "hh"))
        feats.update(_compute_stats_channel(f_b1, "hh"))
        feats.update(_compute_glcm_channel(f_b2, "hv"))
        feats.update(_compute_stats_channel(f_b2, "hv"))
        feats.update(_compute_glcm_channel(f_diff, "diff"))
        feats.update(_compute_stats_channel(f_diff, "diff"))
        feats.update(_compute_raw_morphology_and_radiometry(hh_raw, hv_raw))
        if names is None:
            names = list(feats.keys())
        rows.append(list(feats.values()))
        if (i + 1) % 400 == 0 or (i + 1) == raw_bands_arr.shape[0]:
            print(f"  Feature extraction: {i + 1}/{raw_bands_arr.shape[0]} chips", flush=True)
    return np.asarray(rows, dtype=np.float32), names


print("Extracting 58 angle-free features...")
X_xgb, xgb_feature_names = extract_angle_free_58_features(raw_bands)
assert X_xgb.shape == (N_CHIPS, 58), f"Expected 58 features, got {X_xgb.shape}"
assert "inc_angle" not in xgb_feature_names
assert np.isfinite(X_xgb).all(), "Extracted features contain non-finite values!"

xgb_internal_names = [f"f{i}" for i in range(X_xgb.shape[1])]
oof_gbdt_logits = np.zeros(N_CHIPS, dtype=np.float64)
best_iters = []

xgb_params = {
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "eta": 0.03,
    "max_depth": 4,
    "min_child_weight": 3,
    "subsample": 0.8,
    "colsample_bytree": 0.75,
    "reg_alpha": 0.5,
    "reg_lambda": 2.0,
    "tree_method": "hist",
}

for m in folds_meta:
    k = m["fold"]
    tr_idx, va_idx = np.array(m["train_idx"]), np.array(m["val_idx"])
    dtr = xgb.DMatrix(X_xgb[tr_idx], label=y_all[tr_idx], feature_names=xgb_internal_names)
    dva = xgb.DMatrix(X_xgb[va_idx], label=y_all[va_idx], feature_names=xgb_internal_names)
    params_k = dict(xgb_params, seed=SEED + k)
    booster = xgb.train(
        params_k,
        dtr,
        num_boost_round=1200,
        evals=[(dtr, "train"), (dva, "val")],
        early_stopping_rounds=60,
        verbose_eval=False,
    )
    best_iter = int(booster.best_iteration) + 1
    best_iters.append(best_iter)
    oof_gbdt_logits[va_idx] = booster.predict(dva, iteration_range=(0, best_iter), output_margin=True)

oof_gbdt_probs = 1.0 / (1.0 + np.exp(-oof_gbdt_logits))
xgb_acc = float(accuracy_score(y_all, (oof_gbdt_probs >= 0.5).astype(int)))
xgb_ll = float(log_loss(y_all, np.clip(oof_gbdt_probs, 1e-6, 1.0 - 1e-6)))
xgb_auc = float(roc_auc_score(y_all, oof_gbdt_probs))
print(f"xgb_angle_free OOF (5-fold): Accuracy={xgb_acc*100:.2f}% | LogLoss={xgb_ll:.4f} | ROC-AUC={xgb_auc:.4f} | median best_iter={int(np.median(best_iters))}")

np.save(ARTIFACTS_DIR / "oof_gbdt_logits.npy", oof_gbdt_logits.astype(np.float32))

# Fit full-data GBDT model for production export using median CV tree count
full_rounds = int(np.median(best_iters))
dfull = xgb.DMatrix(X_xgb, label=y_all, feature_names=xgb_internal_names)
xgb_full_booster = xgb.train(dict(xgb_params, seed=SEED), dfull, num_boost_round=full_rounds)
xgb_full_path = ARTIFACTS_DIR / "xgb_baseline_v3.json"
xgb_full_booster.save_model(str(xgb_full_path))

gains = xgb_full_booster.get_score(importance_type="gain")
named_gains = {name: float(gains.get(f"f{i}", 0.0)) for i, name in enumerate(xgb_feature_names)}
sorted_gains = sorted(named_gains.items(), key=lambda x: x[1], reverse=True)

xgb_meta = {
    "model_name": "xgb_angle_free_v3",
    "angle_free": True,
    "n_features": len(xgb_feature_names),
    "feature_names": xgb_feature_names,
    "num_boost_round": full_rounds,
    "oof_metrics": {"accuracy": round(xgb_acc, 4), "log_loss": round(xgb_ll, 4), "roc_auc": round(xgb_auc, 4)},
    "top_features": [{"feature": k, "gain": round(v, 4)} for k, v in sorted_gains[:15]],
}
(ARTIFACTS_DIR / "xgb_metadata_v3.json").write_text(json.dumps(xgb_meta, indent=2), encoding="utf-8")

# Visualize Top-15 Feature Importances
top15 = sorted_gains[:15][::-1]
plt.figure(figsize=(9, 5))
plt.barh([k for k, _ in top15], [v for _, v in top15], color="#0284c7")
plt.title("xgb_angle_free Top-15 Feature Gains (58 Angle-Free Features)")
plt.xlabel("XGBoost Average Gain")
plt.tight_layout()
plt.show()

# %% [markdown]
# > **GBDT Baseline Ready**: `xgb_angle_free` provides an angle-free classical + morphology benchmark (`oof_gbdt_logits.npy` and full-data `xgb_baseline_v3.json`). Notice raw dB radiometry and morphology features cleanly rank alongside GLCM texture metrics.
#
# ---
#
# ## 4. Shared Vision Pipeline: Channels, Augmentations, SWA & ONNX Baking
#
# To guarantee zero leakage and bit-exact consistency between PyTorch training and `onnxruntime` production inference:
# 1. **Unfiltered Channel Composites**:
#    - `"raw_mean"` (`small_cnn_raw`, `convnext_tiny`): `[HH_dB, HV_dB, (HH_dB + HV_dB) / 2]`
#    - `"hybrid_power"` (`densenet121`): `[HH_dB, HV_dB, log1p((10^(HH/10) + 10^(HV/10)) * 100)]`
# 2. **Physical Augmentations (`SARFoldDataset`)**:
#    - Applied in 2-band `(75, 75, 2)` raw dB space *before* computing Channel 3 so all nonlinear/composite formulas stay exact: random D4 dihedral rotation/flip (`8` symmetries), `±4 px` reflect-padded spatial shift (strictly **no** zoom/scale cropping), and `±0.5 dB` radiometric jitter.
#    - Mixup (`alpha=0.2`) + label smoothing (`eps=0.02`) during optimization.
# 3. **SWA + Fold Standardization Baked Into ONNX**:
#    - Channel `(mean, std)` are computed **exclusively inside each training fold** and registered inside `SARModelWrapper` (`(x_nhwc - mean) / std` -> `permute(0, 3, 1, 2)` -> optional bilinear resize to `128x128`).
#    - CosineAnnealingLR runs for the first 75% of epochs, followed by Stochastic Weight Averaging (`SWALR`) over the final 25% of epochs with device-safe `BatchNorm` refresh and 8-view D4 TTA validation.
#    - `ExportProbWrapper` exports NHWC `[batch, 75, 75, 3]` -> `sigmoid` `[batch, 1]` directly to ONNX and verifies PyTorch vs. `onnxruntime` numerical parity (`atol <= 1e-4`).

# %%
import copy
import inspect
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.optim.swa_utils import AveragedModel, SWALR
from torch.utils.data import DataLoader, Dataset


def build_composite_nhwc(raw_2band: np.ndarray, mode: str) -> np.ndarray:
    """Convert (..., 75, 75, 2) [HH_dB, HV_dB] into (..., 75, 75, 3) float32 composite."""
    hh = raw_2band[..., 0]
    hv = raw_2band[..., 1]
    if mode == "raw_mean":
        ch3 = 0.5 * (hh + hv)
    elif mode == "hybrid_power":
        p_sum = (
            np.power(10.0, np.clip(hh, -60.0, 60.0) / 10.0, dtype=np.float32)
            + np.power(10.0, np.clip(hv, -60.0, 60.0) / 10.0, dtype=np.float32)
        )
        ch3 = np.log1p(p_sum * np.float32(100.0))
    else:
        raise ValueError(f"Unknown channel mode: {mode}")
    return np.stack([hh, hv, ch3], axis=-1).astype(np.float32)


def compute_fold_channel_stats(
    raw_2band: np.ndarray, indices: np.ndarray, mode: str
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-channel (mean, std) strictly inside training fold indices."""
    comp = build_composite_nhwc(raw_2band[indices], mode=mode)
    mean = comp.mean(axis=(0, 1, 2), dtype=np.float64).astype(np.float32)
    std = np.maximum(comp.std(axis=(0, 1, 2), dtype=np.float64), 1e-6).astype(np.float32)
    return mean, std


class SARFoldDataset(Dataset):
    """SAR chip dataset with D4 symmetry, +/-4 px reflect shift, and +/-0.5 dB radiometric jitter."""

    def __init__(self, raw_2band: np.ndarray, labels: np.ndarray, mode: str, augment: bool = False, seed: int = SEED):
        self.raw_2band = raw_2band
        self.labels = labels.astype(np.float32)
        self.mode = mode
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        if not augment:
            self.precomputed = build_composite_nhwc(raw_2band, mode=mode)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        if not self.augment:
            return torch.from_numpy(self.precomputed[idx]), torch.tensor(self.labels[idx], dtype=torch.float32)

        chip = self.raw_2band[idx].copy()
        # 1. D4 dihedral group symmetry (90-deg rotation + optional flip)
        k = int(self.rng.integers(0, 4))
        if k:
            chip = np.rot90(chip, k, axes=(0, 1))
        if bool(self.rng.integers(0, 2)):
            chip = chip[:, ::-1, :]

        # 2. +/-4 px reflect translation (strictly no zoom/scale crop distortion)
        dr = int(self.rng.integers(-4, 5))
        dc = int(self.rng.integers(-4, 5))
        if dr != 0 or dc != 0:
            padded = np.pad(chip, ((4, 4), (4, 4), (0, 0)), mode="reflect")
            chip = padded[4 + dr : 4 + dr + 75, 4 + dc : 4 + dc + 75, :]

        # 3. +/-0.5 dB radiometric jitter before composite construction
        jitter = self.rng.uniform(-0.5, 0.5, size=(1, 1, 2)).astype(np.float32)
        chip = np.ascontiguousarray(chip + jitter, dtype=np.float32)
        comp = build_composite_nhwc(chip, mode=self.mode)
        return torch.from_numpy(comp), torch.tensor(self.labels[idx], dtype=torch.float32)


class SmallCNNRaw(nn.Module):
    """Custom 4-block CNN (32, 64, 128, 128) at native 75x75 on unfiltered raw dB channels."""

    def __init__(self, dropout: float = 0.30):
        super().__init__()
        self.block1 = self._conv_block(3, 32, pool=True)
        self.block2 = self._conv_block(32, 64, pool=True)
        self.block3 = self._conv_block(64, 128, pool=True)
        self.block4 = self._conv_block(128, 128, pool=False)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout * 0.5),
            nn.Linear(64, 1),
        )

    @staticmethod
    def _conv_block(in_ch: int, out_ch: int, pool: bool) -> nn.Sequential:
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        avg_p = F.adaptive_avg_pool2d(x, 1).flatten(1)
        max_p = F.adaptive_max_pool2d(x, 1).flatten(1)
        return self.head(torch.cat([avg_p, max_p], dim=1))


def build_backbone(arch: str) -> tuple[nn.Module, int | None]:
    """Instantiate vision backbone and return (module, resize_size_or_None)."""
    if arch == "small_cnn_raw":
        return SmallCNNRaw(dropout=0.30), None
    if arch == "convnext_tiny":
        return timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=1, drop_path_rate=0.20), 128
    if arch == "densenet121":
        return timm.create_model("densenet121", pretrained=True, num_classes=1, drop_rate=0.20), 128
    raise ValueError(f"Unsupported architecture: {arch}")


class SARModelWrapper(nn.Module):
    """Bakes fold channel standardization, NHWC->NCHW permute, and optional resize inside model forward."""

    def __init__(self, backbone: nn.Module, mean: np.ndarray, std: np.ndarray, resize_to: int | None = None):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 1, 1, 3))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 1, 1, 3))
        self.resize_to = resize_to
        self.backbone = backbone

    def forward(self, x_nhwc: torch.Tensor) -> torch.Tensor:
        x = (x_nhwc - self.mean) / self.std
        x = x.permute(0, 3, 1, 2).contiguous()
        if self.resize_to is not None:
            x = F.interpolate(x, size=(self.resize_to, self.resize_to), mode="bilinear", align_corners=False)
        return self.backbone(x)


class ExportProbWrapper(nn.Module):
    """ONNX deployment wrapper outputting sigmoid iceberg probability [batch, 1]."""

    def __init__(self, wrapper: SARModelWrapper):
        super().__init__()
        self.wrapper = wrapper

    def forward(self, sar_image_input: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.wrapper(sar_image_input))


def update_bn_device_safe(loader: DataLoader, swa_model: nn.Module, device: torch.device) -> None:
    """Refresh BatchNorm running stats on `device` (handles GPU tensors cleanly; no-op on LayerNorm nets)."""
    bn_layers = [m for m in swa_model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    if not bn_layers:
        return
    momenta = {}
    for m in bn_layers:
        m.reset_running_stats()
        momenta[m] = m.momentum
        m.momentum = None
    was_training = swa_model.training
    swa_model.train()
    with torch.no_grad():
        for x_nhwc, _ in loader:
            x_nhwc = x_nhwc.to(device, non_blocking=True)
            _ = swa_model(x_nhwc)
    for m, mom in momenta.items():
        m.momentum = mom
    swa_model.train(was_training)


def make_8view_tta_batch(comp_batch: np.ndarray) -> np.ndarray:
    """Create batched (B * 8, 75, 75, 3) D4 dihedral TTA tensor from (B, 75, 75, 3)."""
    views = []
    for k in range(4):
        rot = np.rot90(comp_batch, k, axes=(1, 2))
        views.append(rot)
        views.append(rot[:, :, ::-1, :])
    stacked = np.stack(views, axis=1)
    return np.ascontiguousarray(stacked.reshape(-1, 75, 75, 3), dtype=np.float32)


@torch.no_grad()
def predict_tta_logits(
    model: nn.Module, raw_2band: np.ndarray, indices: np.ndarray, mode: str, device: torch.device, chunk_size: int = 32
) -> np.ndarray:
    """Run batched 8-view D4 TTA inference -> mean probability clipped to [1e-6, 1-1e-6] -> raw logit."""
    model.eval()
    comp_all = build_composite_nhwc(raw_2band[indices], mode=mode)
    clip = 1e-6
    logits_out = np.empty(len(indices), dtype=np.float64)
    for start in range(0, len(indices), chunk_size):
        chunk = comp_all[start : start + chunk_size]
        tta_np = make_8view_tta_batch(chunk)
        x_t = torch.from_numpy(tta_np).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
            view_logits = model(x_t).squeeze(1)
        view_probs = torch.sigmoid(view_logits).float().cpu().numpy().reshape(len(chunk), 8)
        p_tta = np.clip(view_probs.mean(axis=1), clip, 1.0 - clip)
        logits_out[start : start + len(chunk)] = np.log(p_tta / (1.0 - p_tta))
    return logits_out


def export_and_verify_onnx(wrapper: SARModelWrapper, out_path: Path, sample_nhwc: np.ndarray) -> None:
    """Export NHWC->NCHW model with embedded fold normalization and assert ONNX Runtime parity."""
    export_net = ExportProbWrapper(copy.deepcopy(wrapper).cpu().eval())
    dummy = torch.from_numpy(sample_nhwc[:4].astype(np.float32))
    export_kwargs = dict(
        input_names=["sar_image_input"],
        output_names=["prob_iceberg"],
        dynamic_axes={"sar_image_input": {0: "batch"}, "prob_iceberg": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(export_net, dummy, str(out_path), **export_kwargs)

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_probs = export_net(dummy).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_probs = sess.run(None, {"sar_image_input": sample_nhwc[:4].astype(np.float32)})[0]
    max_diff = float(np.max(np.abs(pt_probs - ort_probs)))
    assert max_diff < 1e-4, f"ONNX parity check failed on {out_path.name}: max diff={max_diff}"
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  Exported & verified {out_path.name} ({size_mb:.2f} MB, ORT parity max diff={max_diff:.2e})")


def train_vision_model(
    arch: str,
    mode: str,
    train_idx: np.ndarray,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed_offset: int = 0,
    mixup_alpha: float = 0.2,
    label_smoothing: float = 0.02,
) -> SARModelWrapper:
    """Train one fold or full-data vision model with CosineAnnealingLR + SWA over final 25% of epochs."""
    seed_everything(SEED + seed_offset)
    mean, std = compute_fold_channel_stats(raw_bands, train_idx, mode=mode)
    backbone, resize_to = build_backbone(arch)
    model = SARModelWrapper(backbone, mean=mean, std=std, resize_to=resize_to).to(DEVICE)

    num_workers = 2 if os.name != "nt" else 0
    pin_mem = DEVICE.type == "cuda"
    train_ds = SARFoldDataset(raw_bands[train_idx], y_all[train_idx], mode=mode, augment=True, seed=SEED + seed_offset)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem, drop_last=False)
    bn_loader = DataLoader(
        SARFoldDataset(raw_bands[train_idx], y_all[train_idx], mode=mode, augment=False),
        batch_size=batch_size * 2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_mem,
    )

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    swa_epochs = max(1, int(round(epochs * 0.25)))
    swa_start = epochs - swa_epochs
    cosine_scheduler = CosineAnnealingLR(optimizer, T_max=max(1, swa_start), eta_min=lr * 0.05)
    swa_model = AveragedModel(model)
    swa_scheduler = SWALR(optimizer, swa_lr=lr * 0.15, anneal_epochs=max(2, swa_epochs // 3))

    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    for epoch in range(epochs):
        model.train()
        for x_nhwc, y_t in train_loader:
            x_nhwc = x_nhwc.to(DEVICE, non_blocking=True)
            y_smooth = y_t.to(DEVICE, non_blocking=True) * (1.0 - label_smoothing) + 0.5 * label_smoothing

            if mixup_alpha > 0.0 and x_nhwc.size(0) > 1:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(x_nhwc.size(0), device=DEVICE)
                x_in = lam * x_nhwc + (1.0 - lam) * x_nhwc[perm]
                y_target = lam * y_smooth + (1.0 - lam) * y_smooth[perm]
            else:
                x_in, y_target = x_nhwc, y_smooth

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x_in).squeeze(1)
                loss = F.binary_cross_entropy_with_logits(logits, y_target)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

        if epoch >= swa_start:
            swa_model.update_parameters(model)
            swa_scheduler.step()
        else:
            cosine_scheduler.step()

    update_bn_device_safe(bn_loader, swa_model, DEVICE)
    return swa_model.module


def run_vision_5fold_cv(
    arch: str,
    mode: str,
    oof_filename: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    export_per_fold: bool = False,
    export_full_filename: str | None = None,
) -> np.ndarray:
    """Execute 5-fold CV for one vision architecture, save OOF logits, and export ONNX checkpoint(s)."""
    print(f"\n=== Training {arch} (mode={mode}, epochs={epochs}, lr={lr}) ===")
    oof_logits = np.zeros(N_CHIPS, dtype=np.float64)

    for m in folds_meta:
        k = m["fold"]
        tr_idx, va_idx = np.array(m["train_idx"]), np.array(m["val_idx"])
        trained_fold = train_vision_model(
            arch=arch, mode=mode, train_idx=tr_idx, epochs=epochs, batch_size=batch_size,
            lr=lr, weight_decay=weight_decay, seed_offset=100 * (k + 1),
        )
        val_logits = predict_tta_logits(trained_fold, raw_bands, va_idx, mode=mode, device=DEVICE)
        oof_logits[va_idx] = val_logits
        val_probs = 1.0 / (1.0 + np.exp(-val_logits))
        f_acc = float(accuracy_score(y_all[va_idx], (val_probs >= 0.5).astype(int)))
        f_ll = float(log_loss(y_all[va_idx], np.clip(val_probs, 1e-6, 1.0 - 1e-6)))
        f_auc = float(roc_auc_score(y_all[va_idx], val_probs))
        print(f"  Fold {k}: Acc={f_acc*100:.2f}% | LogLoss={f_ll:.4f} | ROC-AUC={f_auc:.4f}")

        if export_per_fold:
            sample_comp = build_composite_nhwc(raw_bands[va_idx[:4]], mode=mode)
            export_and_verify_onnx(trained_fold, ARTIFACTS_DIR / f"sar_{arch}_v3_fold{k}.onnx", sample_comp)

        del trained_fold
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    oof_probs = 1.0 / (1.0 + np.exp(-oof_logits))
    tot_acc = float(accuracy_score(y_all, (oof_probs >= 0.5).astype(int)))
    tot_ll = float(log_loss(y_all, np.clip(oof_probs, 1e-6, 1.0 - 1e-6)))
    tot_auc = float(roc_auc_score(y_all, oof_probs))
    print(f"--> {arch} 5-Fold OOF: Acc={tot_acc*100:.2f}% | LogLoss={tot_ll:.4f} | ROC-AUC={tot_auc:.4f}")
    np.save(ARTIFACTS_DIR / oof_filename, oof_logits.astype(np.float32))

    if export_full_filename is not None:
        print(f"Refitting final {arch} on full dataset (N={N_CHIPS}) for production ONNX export...")
        all_idx = np.arange(N_CHIPS)
        full_model = train_vision_model(
            arch=arch, mode=mode, train_idx=all_idx, epochs=epochs, batch_size=batch_size,
            lr=lr, weight_decay=weight_decay, seed_offset=999,
        )
        sample_comp = build_composite_nhwc(raw_bands[:4], mode=mode)
        export_and_verify_onnx(full_model, ARTIFACTS_DIR / export_full_filename, sample_comp)
        del full_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return oof_logits

# %% [markdown]
# ---
#
# ## 5. Model 2: `small_cnn_raw` (Custom 4-Block CNN, Native `75x75`, 5-Fold Bagging ONNX)
#
# Trains our compact 4-block CNN (`32 -> 64 -> 128 -> 128`) directly on unfiltered raw dB `[HH, HV, (HH+HV)/2]` at native `75x75` resolution. Because each fold checkpoint is ~2 MB, we export all 5 fold ONNX graphs (`v3_artifacts/sar_small_cnn_raw_v3_fold0..4.onnx`) for 5-fold bagging in production alongside `v3_artifacts/oof_small_cnn_raw_logits.npy`.

# %%
oof_small_cnn_logits = run_vision_5fold_cv(
    arch="small_cnn_raw",
    mode="raw_mean",
    oof_filename="oof_small_cnn_raw_logits.npy",
    epochs=60,
    batch_size=32,
    lr=1e-3,
    weight_decay=1e-2,
    export_per_fold=True,
    export_full_filename=None,
)

# %% [markdown]
# > **`small_cnn_raw` Ready**: All 5 fold checkpoints (`sar_small_cnn_raw_v3_fold0..4.onnx`) and `oof_small_cnn_raw_logits.npy` are saved and verified for ORT CPU parity (`< 1e-4`). Keeping all 5 folds preserves ensemble diversity at negligible deployment footprint.
#
# ---
#
# ## 6. Model 3: `convnext_tiny` (`convnext_tiny.fb_in22k_ft_in1k`, Raw dB, `128x128`)
#
# Trains pretrained `convnext_tiny.fb_in22k_ft_in1k` on unfiltered raw dB `[HH, HV, (HH+HV)/2]` using aspect-preserving bilinear upsampling to `128x128` inside `SARModelWrapper`. After saving 5-fold leak-free OOF logits (`v3_artifacts/oof_convnext_tiny_logits.npy`), refits on all `1,604` chips and exports `v3_artifacts/sar_convnext_tiny_v3.onnx`.

# %%
oof_convnext_logits = run_vision_5fold_cv(
    arch="convnext_tiny",
    mode="raw_mean",
    oof_filename="oof_convnext_tiny_logits.npy",
    epochs=36,
    batch_size=32,
    lr=2e-4,
    weight_decay=2e-2,
    export_per_fold=False,
    export_full_filename="sar_convnext_tiny_v3.onnx",
)

# %% [markdown]
# > **`convnext_tiny` Ready**: 5-fold leak-free OOF logits (`oof_convnext_tiny_logits.npy`) and full-dataset ONNX checkpoint (`sar_convnext_tiny_v3.onnx`) saved and verified.
#
# ---
#
# ## 7. Model 4: `densenet121` (Hybrid dB + Linear Power, `128x128`)
#
# Trains pretrained `densenet121` on `[HH_dB, HV_dB, log1p((10^(HH/10) + 10^(HV/10)) * 100)]`, uniting logarithmic dB dynamic range with log-compressed linear radar intensity (where `small_cnn_raw` & `convnext_tiny` operate strictly in raw dB). Saves 5-fold OOF logits (`v3_artifacts/oof_densenet121_logits.npy`) and exports `v3_artifacts/sar_densenet121_v3.onnx`.

# %%
oof_densenet_logits = run_vision_5fold_cv(
    arch="densenet121",
    mode="hybrid_power",
    oof_filename="oof_densenet121_logits.npy",
    epochs=40,
    batch_size=32,
    lr=3e-4,
    weight_decay=1e-2,
    export_per_fold=False,
    export_full_filename="sar_densenet121_v3.onnx",
)

# %% [markdown]
# > **`densenet121` Ready**: 5-fold leak-free OOF logits (`oof_densenet121_logits.npy`) and full-dataset ONNX checkpoint (`sar_densenet121_v3.onnx`) saved and verified.
#
# ---
#
# ## 8. Nested 5-Fold Calibration, L2 Logistic Meta-Learner & Coverage Evaluation
#
# Using only the 4 aligned OOF logit columns (`xgb_angle_free`, `small_cnn_raw`, `convnext_tiny`, `densenet121`) on identical `cv_folds.json` splits:
# 1. Inside each outer fold `k`, fits per-model scalar temperatures (`NLL` minimization) and an L2 `LogisticRegression(C=0.5)` meta-learner strictly on `train_idx` and predicts `val_idx`.
# 2. Selects fold `k`'s `>= 97.0%` selective confidence threshold via an **inner 4-fold loop strictly inside `train_idx`** (zero validation label peeking) and evaluates outer-fold achieved coverage and selective accuracy.
# 3. Prints the base-model vs. stacked CV comparison (`Accuracy`, `LogLoss`, `ROC-AUC`), a Coverage-vs-Accuracy operating table at `95%`, `97%`, and `98%` targets, diagnostic plots, and exports `v3_artifacts/v3_config.json` + `v3_artifacts.zip`.

# %%
import shutil
from scipy.optimize import minimize_scalar
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

MODEL_NAMES = ["xgb_angle_free", "small_cnn_raw", "convnext_tiny", "densenet121"]
OOF_FILES = {
    "xgb_angle_free": "oof_gbdt_logits.npy",
    "small_cnn_raw": "oof_small_cnn_raw_logits.npy",
    "convnext_tiny": "oof_convnext_tiny_logits.npy",
    "densenet121": "oof_densenet121_logits.npy",
}

Z_raw = np.column_stack([
    np.asarray(np.load(ARTIFACTS_DIR / OOF_FILES[name]), dtype=np.float64).reshape(-1)
    for name in MODEL_NAMES
])
assert Z_raw.shape == (N_CHIPS, len(MODEL_NAMES)), f"Unexpected OOF logit matrix shape: {Z_raw.shape}"


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    """Fit positive temperature scalar T minimizing binary NLL of sigmoid(logit / T)."""
    def _nll(temp: float) -> float:
        probs = np.clip(1.0 / (1.0 + np.exp(-logits / temp)), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(probs) + (1.0 - y) * np.log(1.0 - probs)))

    res = minimize_scalar(_nll, bounds=(0.25, 4.0), method="bounded")
    return float(res.x)


def fit_calibrated_stack(Z_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, LogisticRegression]:
    """Fit per-model temperatures + L2 LogisticRegression(C=0.5) on calibrated training logits."""
    temps = np.array([fit_temperature(Z_tr[:, j], y_tr) for j in range(Z_tr.shape[1])], dtype=np.float64)
    meta = LogisticRegression(C=0.5, max_iter=1000, random_state=SEED)
    meta.fit(Z_tr / temps, y_tr)
    return temps, meta


def find_min_threshold_for_target(probs: np.ndarray, y: np.ndarray, target_acc: float, min_cov_frac: float = 0.10) -> tuple[float, float, float, int]:
    """Return (threshold, achieved_acc, coverage, n_accepted) for lowest conf >= 0.50 meeting target_acc."""
    conf = np.maximum(probs, 1.0 - probs)
    pred = (probs >= 0.5).astype(int)
    min_count = max(20, int(round(len(y) * min_cov_frac)))
    best_fallback = (0.995, float(accuracy_score(y, pred)), 1.0, len(y))
    best_fb_acc = -1.0

    for thr in np.round(np.arange(0.50, 0.996, 0.005), 4):
        accepted = conf >= thr
        n_acc = int(np.sum(accepted))
        if n_acc < min_count:
            continue
        acc = float(np.mean(pred[accepted] == y[accepted]))
        cov = float(n_acc / len(y))
        if acc > best_fb_acc:
            best_fb_acc = acc
            best_fallback = (float(thr), acc, cov, n_acc)
        if acc >= target_acc:
            return float(thr), acc, cov, n_acc
    return best_fallback


oof_stack_probs = np.zeros(N_CHIPS, dtype=np.float64)
per_fold_thresholds = []
outer_fold_selective = []
fold_of_arr = np.array(cv_folds_payload["fold_of_sample"], dtype=int)

for m in folds_meta:
    k = m["fold"]
    tr_idx = np.array(m["train_idx"], dtype=int)
    va_idx = np.array(m["val_idx"], dtype=int)

    # Outer fold calibration + meta-learner fit strictly on tr_idx
    temps_k, meta_k = fit_calibrated_stack(Z_raw[tr_idx], y_all[tr_idx])
    va_probs = meta_k.predict_proba(Z_raw[va_idx] / temps_k)[:, 1]
    oof_stack_probs[va_idx] = va_probs

    # Inner 4-fold threshold search strictly inside tr_idx (zero va_idx peeking)
    inner_probs = np.zeros(len(tr_idx), dtype=np.float64)
    inner_folds = fold_of_arr[tr_idx]
    for f_in in sorted(set(inner_folds.tolist())):
        in_tr_mask = inner_folds != f_in
        in_va_mask = inner_folds == f_in
        in_temps, in_meta = fit_calibrated_stack(Z_raw[tr_idx[in_tr_mask]], y_all[tr_idx[in_tr_mask]])
        inner_probs[in_va_mask] = in_meta.predict_proba(Z_raw[tr_idx[in_va_mask]] / in_temps)[:, 1]

    t_k, _, _, _ = find_min_threshold_for_target(inner_probs, y_all[tr_idx], target_acc=0.97)
    per_fold_thresholds.append(float(t_k))

    va_conf = np.maximum(va_probs, 1.0 - va_probs)
    va_acc_mask = va_conf >= t_k
    va_sel_cov = float(np.mean(va_acc_mask))
    va_sel_acc = float(np.mean((va_probs[va_acc_mask] >= 0.5) == y_all[va_idx[va_acc_mask]])) if np.any(va_acc_mask) else 0.0
    outer_fold_selective.append((t_k, va_sel_cov, va_sel_acc))
    print(f"  Outer Fold {k}: inner threshold={t_k:.3f} -> held-out val Coverage={va_sel_cov*100:.1f}%, Selective Acc={va_sel_acc*100:.2f}%")

# Model comparison table (5-fold leak-free OOF)
print("\n=== 5-Fold Leak-Free OOF Model Comparison ===")
print(f"{'Model':<18} {'Accuracy':>10} {'LogLoss':>10} {'ROC-AUC':>10}")
print("-" * 52)
model_metrics = {}
for j, name in enumerate(MODEL_NAMES):
    p = 1.0 / (1.0 + np.exp(-Z_raw[:, j]))
    acc = float(accuracy_score(y_all, (p >= 0.5).astype(int)))
    ll = float(log_loss(y_all, np.clip(p, 1e-6, 1.0 - 1e-6)))
    auc = float(roc_auc_score(y_all, p))
    model_metrics[name] = {"accuracy": round(acc, 4), "log_loss": round(ll, 4), "roc_auc": round(auc, 4)}
    print(f"{name:<18} {acc*100:>9.2f}% {ll:>10.4f} {auc:>10.4f}")

stack_acc = float(accuracy_score(y_all, (oof_stack_probs >= 0.5).astype(int)))
stack_ll = float(log_loss(y_all, np.clip(oof_stack_probs, 1e-6, 1.0 - 1e-6)))
stack_auc = float(roc_auc_score(y_all, oof_stack_probs))
model_metrics["v3_nested_stack"] = {"accuracy": round(stack_acc, 4), "log_loss": round(stack_ll, 4), "roc_auc": round(stack_auc, 4)}
print(f"{'v3_nested_stack':<18} {stack_acc*100:>9.2f}% {stack_ll:>10.4f} {stack_auc:>10.4f}")

# Coverage-vs-Accuracy table at 95%, 97%, 98% targets on nested OOF probabilities
print("\n=== Nested-CV Stack Coverage-vs-Accuracy Operating Points ===")
print(f"{'Target Acc':>10} {'Threshold':>10} {'Accepted':>14} {'Coverage':>10} {'Sel. Acc':>10} {'Ship FP / Ice FN':>18}")
print("-" * 78)
coverage_table = {}
stack_conf = np.maximum(oof_stack_probs, 1.0 - oof_stack_probs)
stack_pred = (oof_stack_probs >= 0.5).astype(int)
for target in (0.95, 0.97, 0.98):
    thr, sel_acc, cov, n_acc = find_min_threshold_for_target(oof_stack_probs, y_all, target_acc=target, min_cov_frac=0.05)
    acc_mask = stack_conf >= thr
    fp_acc = int(np.sum((stack_pred[acc_mask] == 1) & (y_all[acc_mask] == 0)))
    fn_acc = int(np.sum((stack_pred[acc_mask] == 0) & (y_all[acc_mask] == 1)))
    coverage_table[f"{int(round(target*100))}pct"] = {
        "threshold": round(thr, 4),
        "accepted_chips": n_acc,
        "coverage": round(cov, 4),
        "selective_accuracy": round(sel_acc, 4),
        "accepted_ship_fp": fp_acc,
        "accepted_iceberg_fn": fn_acc,
    }
    print(f"{target*100:>9.1f}% {thr:>10.3f} {f'{n_acc}/{N_CHIPS}':>14} {cov*100:>9.1f}% {sel_acc*100:>9.2f}% {f'{fp_acc} / {fn_acc}':>18}")

mean_outer_cov = float(np.mean([c for _, c, _ in outer_fold_selective]))
mean_outer_acc = float(np.mean([a for _, _, a in outer_fold_selective]))
median_thr = float(np.median(per_fold_thresholds))
print(
    f"\nUnbiased Outer-Fold Mean (using inner-CV threshold, median={median_thr:.3f}): "
    f"Coverage={mean_outer_cov*100:.1f}%, Selective Accuracy={mean_outer_acc*100:.2f}%"
)

# Fit final deployment calibration + meta-learner weights cleanly on OOF logits (zero overfit)
final_temps, final_meta = fit_calibrated_stack(Z_raw, y_all)
np.save(ARTIFACTS_DIR / "oof_stack_probs.npy", oof_stack_probs.astype(np.float32))

v3_config = {
    "version": "v3",
    "angle_free": True,
    "models": {
        "small_cnn_raw": {
            "type": "onnx_bag",
            "mode": "raw_mean",
            "files": [f"sar_small_cnn_raw_v3_fold{k}.onnx" for k in range(N_SPLITS)],
        },
        "convnext_tiny": {
            "type": "onnx",
            "mode": "raw_mean",
            "file": "sar_convnext_tiny_v3.onnx",
        },
        "densenet121": {
            "type": "onnx",
            "mode": "hybrid_power",
            "file": "sar_densenet121_v3.onnx",
        },
        "xgb_angle_free": {
            "type": "xgboost_raw_58",
            "file": "xgb_baseline_v3.json",
            "metadata": "xgb_metadata_v3.json",
        },
    },
    "temperatures": {name: round(float(t), 6) for name, t in zip(MODEL_NAMES, final_temps)},
    "meta_learner": {
        "type": "LogisticRegression",
        "C": 0.5,
        "feature_order": MODEL_NAMES,
        "weights": [round(float(w), 6) for w in final_meta.coef_[0]],
        "intercept": round(float(final_meta.intercept_[0]), 6),
    },
    "review_threshold": round(median_thr, 4),
    "per_fold_thresholds": [round(float(t), 4) for t in per_fold_thresholds],
    "cv_folds_file": "cv_folds.json",
    "nested_cv_metrics": {
        "per_model": model_metrics,
        "coverage_vs_accuracy": coverage_table,
        "unbiased_outer_fold_97pct_summary": {
            "mean_coverage": round(mean_outer_cov, 4),
            "mean_selective_accuracy": round(mean_outer_acc, 4),
        },
    },
}
config_path = ARTIFACTS_DIR / "v3_config.json"
config_path.write_text(json.dumps(v3_config, indent=2), encoding="utf-8")
print(f"\nSaved v3 configuration -> {config_path}")

# Diagnostic Visualizations
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))

plot_names = MODEL_NAMES + ["v3_nested_stack"]
accs = [model_metrics[n]["accuracy"] * 100 for n in plot_names]
aucs = [model_metrics[n]["roc_auc"] * 100 for n in plot_names]
x_pos = np.arange(len(plot_names))
axes[0].bar(x_pos - 0.18, accs, width=0.36, color="#2563eb", label="Accuracy (%)")
axes[0].bar(x_pos + 0.18, aucs, width=0.36, color="#059669", label="ROC-AUC x 100")
axes[0].set_xticks(x_pos)
axes[0].set_xticklabels(plot_names, rotation=22, ha="right")
axes[0].set_ylim(80, 100)
axes[0].set_title("5-Fold Leak-Free OOF Performance")
axes[0].legend()

thrs = np.round(np.arange(0.50, 0.996, 0.005), 4)
curve_cov, curve_acc = [], []
for t in thrs:
    m_acc = stack_conf >= t
    if np.sum(m_acc) >= 20:
        curve_cov.append(float(np.mean(m_acc)) * 100)
        curve_acc.append(float(np.mean(stack_pred[m_acc] == y_all[m_acc])) * 100)
axes[1].plot(curve_cov, curve_acc, color="#0f172a", lw=2.2, label="v3 Nested Stack")
axes[1].axhline(97.0, color="#dc2626", ls="--", lw=1.2, label="97.0% Target Accuracy")
for tgt, col in [("95pct", "#0284c7"), ("97pct", "#dc2626"), ("98pct", "#7c3aed")]:
    pt = coverage_table[tgt]
    axes[1].scatter([pt["coverage"] * 100], [pt["selective_accuracy"] * 100], color=col, s=55, zorder=5)
axes[1].set_title("Selective Coverage vs. Accuracy")
axes[1].set_xlabel("Automated Coverage (%)")
axes[1].set_ylabel("Selective Accuracy (%)")
axes[1].set_ylim(88, 100.5)
axes[1].grid(alpha=0.25)
axes[1].legend()

mean_raw_prob = np.mean(1.0 / (1.0 + np.exp(-Z_raw)), axis=1)
fop_raw, mpv_raw = calibration_curve(y_all, mean_raw_prob, n_bins=10, strategy="quantile")
fop_stk, mpv_stk = calibration_curve(y_all, oof_stack_probs, n_bins=10, strategy="quantile")
axes[2].plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect Calibration")
axes[2].plot(mpv_raw, fop_raw, "o-", color="#f59e0b", label="Equal Raw Prob Avg")
axes[2].plot(mpv_stk, fop_stk, "s-", color="#059669", label="v3 Nested Stack")
axes[2].set_title("Probability Calibration Curve (OOF)")
axes[2].set_xlabel("Mean Predicted P(Iceberg)")
axes[2].set_ylabel("Observed Fraction of Icebergs")
axes[2].legend()

plt.tight_layout()
plt.show()

# Verify complete deliverable checklist inside v3_artifacts/
expected_files = [
    "cv_folds.json",
    "oof_gbdt_logits.npy",
    "oof_small_cnn_raw_logits.npy",
    "oof_convnext_tiny_logits.npy",
    "oof_densenet121_logits.npy",
    "oof_stack_probs.npy",
    "xgb_baseline_v3.json",
    "xgb_metadata_v3.json",
    "sar_convnext_tiny_v3.onnx",
    "sar_densenet121_v3.onnx",
    "v3_config.json",
] + [f"sar_small_cnn_raw_v3_fold{k}.onnx" for k in range(N_SPLITS)]

print("\n=== v3_artifacts Verification ===")
for fn in expected_files:
    p = ARTIFACTS_DIR / fn
    assert p.exists(), f"Missing deliverable: {p}"
    print(f"  [OK] {fn:<38} ({p.stat().st_size / 1024:.1f} KB)")

zip_path = shutil.make_archive("v3_artifacts", "zip", root_dir=str(ARTIFACTS_DIR))
print(f"\nBundled all artifacts -> {zip_path}")
if "google.colab" in sys.modules:
    from google.colab import files
    print("Triggering Colab browser download for v3_artifacts.zip (copy contents into backend/models/)...")
    files.download(zip_path)

# %% [markdown]
# ---
#
# ## Pipeline Summary & Deployment Notes
#
# ### Data Analysis Key Findings
# - **Zero-leakage validation geometry**: Grouping Statoil/C-CORE `train.json` (`N=1,604`) via `0.5°` coarse angle bins and isolating `"na"` acquisition chips as group `-1` enforces clean orbit-level separation across all 5 `StratifiedGroupKFold` splits saved in `v3_artifacts/cv_folds.json`.
# - **Angle-free raw radiometry & morphology diversity**: Combining 58-feature `xgb_angle_free` (48 `5x5` Lee GLCM/clutter stats plus 10 raw dB morphology & linear-power features) with raw-dB `small_cnn_raw` (native `75x75`, 5-fold bagging), raw-dB `convnext_tiny.fb_in22k_ft_in1k` (`128x128`), and hybrid-power `densenet121` (`128x128`) pairs classical radar descriptors with complementary spatial and dynamic-range representations.
# - **Unbiased calibration & selective gating**: Outer-fold temperature fitting, L2 `LogisticRegression(C=0.5)` stacking across the 4 OOF logit columns, and inner-CV threshold selection produce honest generalization estimates (`Accuracy`, `LogLoss`, `ROC-AUC`) alongside verified `95%`, `97%`, and `98%` automated coverage points.
#
# ### Insights or Next Steps
# - Download `v3_artifacts.zip` produced by Section 8 and extract its artifacts (`sar_small_cnn_raw_v3_fold0..4.onnx`, `sar_convnext_tiny_v3.onnx`, `sar_densenet121_v3.onnx`, `xgb_baseline_v3.json`, `xgb_metadata_v3.json`, `cv_folds.json`, and `v3_config.json`) into the project's `backend/models/` directory.
# - Share the printed Section 8 comparison table, Coverage-vs-Accuracy table, and `v3_config.json` metrics back so we can wire `v3` inference cleanly into the backend and benchmark selective coverage against v2.
