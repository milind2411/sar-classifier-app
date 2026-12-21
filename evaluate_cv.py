#!/usr/bin/env python3
"""
Leakage-free stratified 5-fold cross-validation evaluator for the Statoil/C-CORE
Ship vs. Iceberg dataset (`local_data/train.json`).

Design guarantees:
1. Outer CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` over `train.json`.
2. Inner validation split: inside every outer training fold, a disjoint stratified split
   (`train_fit` / `val_inner`) controls early stopping, ensemble weight fitting, and
   decision threshold selection. `test_outer` is never inspected until final scoring.
3. Fold-isolated preprocessing: `inc_angle` median imputation, missingness indicator,
   tabular `StandardScaler`, angle `StandardScaler`, and optional image channel `(mean, std)`
   standardization are fit strictly on `train_fit` only.
4. Training-only augmentation: SAR physical augmentations (D4 dihedral symmetries, small
   reflect shifts, mild backscatter jitter in dB) are applied exclusively to `train_fit`.
   `val_inner` and `test_outer` remain strictly un-augmented.
5. Per-fold retraining from scratch/ImageNet: MLP, XGBoost, CatBoost, and dual-input
   ResNet50 are instantiated and trained fresh in every outer fold. No fine-tuned
   checkpoints from `backend/models/` are ever loaded or modified.
6. Outputs mean +/- std (sample std, ddof=1) for Accuracy, ROC-AUC, and Log Loss across
   outer folds.

Note on Statoil incidence angle:
Using `StratifiedKFold` (seed 42) matches the requested protocol. When `inc_angle` is
included (default), note that Statoil's dataset exhibits acquisition-orbit incidence-angle
clustering across classes; pass `--angle-free` to evaluate without incidence angle.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import random
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Keep Keras cache writable on Windows / sandboxed environments before any TF/Keras import
os.environ.setdefault("KERAS_HOME", os.path.join(tempfile.gettempdir(), "sar_keras_home"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

REPO_ROOT = Path(__file__).resolve().parent
BACKEND_DIR = REPO_ROOT / "backend"
DEPLOYED_MODELS_DIR = (BACKEND_DIR / "models").resolve()

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import numpy as np
from scipy.optimize import minimize

from preprocessing.feature_extraction import extract_features_vector, get_feature_names
from preprocessing.sar_preprocessing import CHIP_SIZE, build_composite_tensor

DEFAULT_DATA_PATH = REPO_ROOT / "local_data" / "train.json"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "local_data" / "cv_eval_results.json"
DEFAULT_MODELS = ("mlp", "xgb", "catboost", "resnet50")
EPS = 1e-6


def set_global_seed(seed: int) -> None:
    """Seed Python and NumPy RNGs deterministically."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def _assert_safe_output_path(output_path: Path) -> Path:
    """Refuse to write evaluation outputs inside `backend/models/`."""
    resolved = output_path.resolve()
    try:
        resolved.relative_to(DEPLOYED_MODELS_DIR)
    except ValueError:
        return resolved
    raise ValueError(
        f"Refusing to write output inside deployed models directory: {resolved}"
    )


def _atomic_write_json(path: Path, payload: Dict[str, object]) -> None:
    """Write JSON atomically via a sibling temp file so Drive saves survive crashes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def _protocol_fingerprint(protocol: Dict[str, object]) -> str:
    """Compute a path-independent hash so `--resume` only reuses identical CV configs."""
    canonical = {
        k: v
        for k, v in protocol.items()
        if k not in ("dataset", "folds_evaluated", "orbit_angle_note")
    }
    encoded = json.dumps(canonical, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _parse_inc_angle(val) -> float:
    """Convert Statoil `inc_angle` entry (`float`, `int`, numeric `str`, or `'na'`) to float/NaN."""
    if val is None:
        return float("nan")
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("", "na", "nan", "null", "none"):
            return float("nan")
        try:
            parsed = float(s)
        except ValueError:
            return float("nan")
    else:
        parsed = float(val)
    return parsed if math.isfinite(parsed) else float("nan")


@dataclass
class StatoilDataset:
    """In-memory representation of raw labelled Statoil chips."""

    ids: List[str]
    hh_raw: np.ndarray  # (N, 75, 75) float32 dB
    hv_raw: np.ndarray  # (N, 75, 75) float32 dB
    inc_angles: np.ndarray  # (N,) float64 (NaN where missing)
    y: np.ndarray  # (N,) int64 (0=ship, 1=iceberg)

    def __len__(self) -> int:
        return len(self.y)


def load_statoil_train_json(data_path: Path) -> StatoilDataset:
    """Load and validate labelled Statoil `train.json` without computing global statistics."""
    if not data_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    with data_path.open("r", encoding="utf-8") as f:
        rows = json.load(f)

    if not isinstance(rows, list) or len(rows) == 0:
        raise ValueError(f"Expected non-empty JSON list in {data_path}")

    n = len(rows)
    expected_len = CHIP_SIZE * CHIP_SIZE
    ids: List[str] = []
    hh_raw = np.empty((n, CHIP_SIZE, CHIP_SIZE), dtype=np.float32)
    hv_raw = np.empty((n, CHIP_SIZE, CHIP_SIZE), dtype=np.float32)
    inc_angles = np.empty(n, dtype=np.float64)
    y = np.empty(n, dtype=np.int64)

    for i, row in enumerate(rows):
        ids.append(str(row["id"]))
        b1 = np.asarray(row["band_1"], dtype=np.float32)
        b2 = np.asarray(row["band_2"], dtype=np.float32)
        if b1.shape != (expected_len,) or b2.shape != (expected_len,):
            raise ValueError(
                f"Chip {row.get('id', i)} has unexpected band shapes {b1.shape}, {b2.shape}"
            )
        if not (np.all(np.isfinite(b1)) and np.all(np.isfinite(b2))):
            raise ValueError(f"Chip {row.get('id', i)} contains non-finite backscatter values")

        hh_raw[i] = b1.reshape(CHIP_SIZE, CHIP_SIZE)
        hv_raw[i] = b2.reshape(CHIP_SIZE, CHIP_SIZE)
        inc_angles[i] = _parse_inc_angle(row.get("inc_angle"))

        label = int(row["is_iceberg"])
        if label not in (0, 1):
            raise ValueError(f"Chip {row.get('id', i)} has non-binary label {label}")
        y[i] = label

    return StatoilDataset(ids=ids, hh_raw=hh_raw, hv_raw=hv_raw, inc_angles=inc_angles, y=y)


def extract_sample_local_arrays(dataset: StatoilDataset) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract strictly sample-local tabular descriptors (58-d) and Lee-filtered
    3-channel chips (75x75x3). Every calculation operates on a single chip in isolation
    with zero cross-chip statistics.
    """
    n = len(dataset)
    feature_names = get_feature_names()
    x_tab = np.empty((n, len(feature_names)), dtype=np.float32)
    x_img = np.empty((n, CHIP_SIZE, CHIP_SIZE, 3), dtype=np.float32)

    for i in range(n):
        b1_flat = dataset.hh_raw[i].ravel()
        b2_flat = dataset.hv_raw[i].ravel()
        x_tab[i] = extract_features_vector(b1_flat, b2_flat, inc_angle=None)
        x_img[i] = build_composite_tensor(b1_flat, b2_flat)

    if not (np.all(np.isfinite(x_tab)) and np.all(np.isfinite(x_img))):
        raise ValueError("Non-finite value produced during sample-local feature extraction")
    return x_tab, x_img


def assert_disjoint_splits(
    train_fit_idx: np.ndarray,
    val_inner_idx: np.ndarray,
    test_outer_idx: np.ndarray,
    n_samples: int,
    ids: Optional[Sequence[str]] = None,
) -> None:
    """Hard runtime check guaranteeing zero sample overlap across train/val/test."""
    s_tr = set(int(i) for i in train_fit_idx)
    s_va = set(int(i) for i in val_inner_idx)
    s_te = set(int(i) for i in test_outer_idx)

    if s_tr & s_va:
        raise AssertionError(f"Leakage: train_fit overlaps val_inner ({len(s_tr & s_va)} rows)")
    if s_tr & s_te:
        raise AssertionError(f"Leakage: train_fit overlaps test_outer ({len(s_tr & s_te)} rows)")
    if s_va & s_te:
        raise AssertionError(f"Leakage: val_inner overlaps test_outer ({len(s_va & s_te)} rows)")
    if (s_tr | s_va | s_te) != set(range(n_samples)):
        raise AssertionError("Split indices do not partition all dataset rows exactly")

    if ids is not None:
        id_tr = {ids[i] for i in s_tr}
        id_va = {ids[i] for i in s_va}
        id_te = {ids[i] for i in s_te}
        if (id_tr & id_va) or (id_tr & id_te) or (id_va & id_te):
            raise AssertionError("Leakage: duplicate sample IDs found across split boundaries")


def make_nested_splits(
    y: np.ndarray,
    n_splits: int = 5,
    inner_val_frac: float = 0.20,
    seed: int = 42,
    ids: Optional[Sequence[str]] = None,
) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Create outer StratifiedKFold(n_splits, shuffle=True, random_state=seed) splits,
    and carve a disjoint stratified inner validation split inside each outer training fold.
    """
    from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit

    outer_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for fold_idx, (train_outer_idx, test_outer_idx) in enumerate(outer_cv.split(np.zeros(len(y)), y)):
        inner_splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=inner_val_frac,
            random_state=seed + fold_idx,
        )
        rel_tr, rel_va = next(inner_splitter.split(np.zeros(len(train_outer_idx)), y[train_outer_idx]))
        train_fit_idx = np.sort(train_outer_idx[rel_tr])
        val_inner_idx = np.sort(train_outer_idx[rel_va])
        test_outer_idx = np.sort(test_outer_idx)
        assert_disjoint_splits(train_fit_idx, val_inner_idx, test_outer_idx, len(y), ids=ids)
        folds.append((train_fit_idx, val_inner_idx, test_outer_idx))
    return folds


class FoldPreprocessor:
    """
    Fits all cross-sample transformers strictly on `train_fit`:
    - `SimpleImputer(strategy='median')` on `inc_angle` (when `use_angle=True`)
    - Missing-angle binary indicator column (when `use_angle=True`)
    - `StandardScaler` on tabular features (for MLP)
    - `StandardScaler` on imputed `inc_angle` (for ResNet50 angle branch)
    - Image channel `(mean, std)` normalization (when `image_norm='fold_zscore'`)
    """

    def __init__(self, use_angle: bool = True, image_norm: str = "fold_zscore") -> None:
        if image_norm not in ("fold_zscore", "minmax"):
            raise ValueError(f"Unsupported image_norm: {image_norm}")
        self.use_angle = use_angle
        self.image_norm = image_norm
        self.angle_imputer = None
        self.tab_scaler = None
        self.angle_scaler = None
        self.img_mean: Optional[np.ndarray] = None
        self.img_std: Optional[np.ndarray] = None
        self.fitted_indices: Optional[np.ndarray] = None
        self.fitted_median_angle: Optional[float] = None

    def _assemble_tabular(self, x_tab: np.ndarray, raw_angles: np.ndarray) -> np.ndarray:
        if not self.use_angle:
            return x_tab.astype(np.float32, copy=False)
        angle_col = raw_angles.reshape(-1, 1)
        is_na = (~np.isfinite(angle_col)).astype(np.float32)
        angle_imp = self.angle_imputer.transform(angle_col).astype(np.float32)
        return np.hstack([x_tab.astype(np.float32, copy=False), angle_imp, is_na])

    def fit(
        self,
        x_tab_fit: np.ndarray,
        raw_angles_fit: np.ndarray,
        x_img_fit: np.ndarray,
        fit_indices: Optional[np.ndarray] = None,
    ) -> "FoldPreprocessor":
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler

        self.fitted_indices = None if fit_indices is None else np.array(fit_indices, copy=True)

        if self.use_angle:
            self.angle_imputer = SimpleImputer(strategy="median")
            angle_col = raw_angles_fit.reshape(-1, 1)
            if not np.any(np.isfinite(angle_col)):
                raise ValueError("Cannot fit angle imputer: all training-fold angles are NaN")
            imputed_fit = self.angle_imputer.fit_transform(angle_col)
            self.fitted_median_angle = float(self.angle_imputer.statistics_[0])
            self.angle_scaler = StandardScaler()
            self.angle_scaler.fit(imputed_fit)
        else:
            self.angle_imputer = None
            self.angle_scaler = None
            self.fitted_median_angle = None

        x_tab_full = self._assemble_tabular(x_tab_fit, raw_angles_fit)
        self.tab_scaler = StandardScaler()
        self.tab_scaler.fit(x_tab_full)

        if self.image_norm == "fold_zscore":
            self.img_mean = x_img_fit.mean(axis=(0, 1, 2), keepdims=True).astype(np.float32)
            self.img_std = np.maximum(
                x_img_fit.std(axis=(0, 1, 2), keepdims=True), 1e-5
            ).astype(np.float32)
        else:
            self.img_mean = np.zeros((1, 1, 1, 3), dtype=np.float32)
            self.img_std = np.ones((1, 1, 1, 3), dtype=np.float32)
        return self

    def transform_tabular(self, x_tab: np.ndarray, raw_angles: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(unscaled_imputed_features, scaled_features)`."""
        if self.tab_scaler is None:
            raise RuntimeError("FoldPreprocessor.fit() must be called before transform")
        x_full = self._assemble_tabular(x_tab, raw_angles)
        x_scaled = self.tab_scaler.transform(x_full).astype(np.float32)
        return x_full.astype(np.float32), x_scaled

    def transform_angles(self, raw_angles: np.ndarray) -> np.ndarray:
        """Return imputed & scaled `(M, 1)` angle tensor (zeros when `use_angle=False`)."""
        if not self.use_angle:
            return np.zeros((len(raw_angles), 1), dtype=np.float32)
        if self.angle_imputer is None or self.angle_scaler is None:
            raise RuntimeError("FoldPreprocessor.fit() must be called before transform")
        imputed = self.angle_imputer.transform(raw_angles.reshape(-1, 1))
        return self.angle_scaler.transform(imputed).astype(np.float32)

    def transform_images(self, x_img: np.ndarray) -> np.ndarray:
        """Apply fold-fitted channel normalization (or pass-through for `minmax`)."""
        if self.img_mean is None or self.img_std is None:
            raise RuntimeError("FoldPreprocessor.fit() must be called before transform")
        return ((x_img.astype(np.float32, copy=False) - self.img_mean) / self.img_std).astype(
            np.float32
        )


def augment_sar_pair(
    hh: np.ndarray,
    hv: np.ndarray,
    rng: np.random.Generator,
    max_shift: int = 2,
    noise_std_db: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply physically valid SAR augmentation to a single `(75, 75)` HH/HV chip pair:
    - Random D4 dihedral symmetry (0/90/180/270 deg rotation + optional horizontal flip)
    - Small reflect-padded integer shift (`+/- max_shift` pixels)
    - Mild additive backscatter noise (`N(0, noise_std_db)` dB)
    """
    k_rot = int(rng.integers(0, 4))
    do_flip = bool(rng.integers(0, 2))
    hh_a = np.rot90(hh, k=k_rot)
    hv_a = np.rot90(hv, k=k_rot)
    if do_flip:
        hh_a = np.fliplr(hh_a)
        hv_a = np.fliplr(hv_a)

    if max_shift > 0:
        dr = int(rng.integers(-max_shift, max_shift + 1))
        dc = int(rng.integers(-max_shift, max_shift + 1))
        if dr != 0 or dc != 0:
            pad = max_shift
            hh_p = np.pad(hh_a, ((pad, pad), (pad, pad)), mode="reflect")
            hv_p = np.pad(hv_a, ((pad, pad), (pad, pad)), mode="reflect")
            r0 = pad + dr
            c0 = pad + dc
            hh_a = hh_p[r0 : r0 + CHIP_SIZE, c0 : c0 + CHIP_SIZE]
            hv_a = hv_p[r0 : r0 + CHIP_SIZE, c0 : c0 + CHIP_SIZE]

    if noise_std_db > 0.0:
        hh_a = hh_a + rng.normal(0.0, noise_std_db, size=hh_a.shape).astype(np.float32)
        hv_a = hv_a + rng.normal(0.0, noise_std_db, size=hv_a.shape).astype(np.float32)

    return np.ascontiguousarray(hh_a, dtype=np.float32), np.ascontiguousarray(hv_a, dtype=np.float32)


def build_augmented_tabular_fit(
    hh_fit: np.ndarray,
    hv_fit: np.ndarray,
    x_tab_fit: np.ndarray,
    raw_angles_fit: np.ndarray,
    y_fit: np.ndarray,
    aug_factor: int,
    seed: int,
    max_shift: int = 2,
    noise_std_db: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build training-only augmented tabular matrix strictly from `train_fit`.
    Returns `(x_tab_all, raw_angles_all, y_all)` with original rows followed by `aug_factor`
    augmented copies per training chip.
    """
    if aug_factor <= 0:
        return x_tab_fit, raw_angles_fit, y_fit

    rng = np.random.default_rng(seed)
    n_fit, n_feat = x_tab_fit.shape
    n_aug = n_fit * aug_factor
    x_aug = np.empty((n_aug, n_feat), dtype=np.float32)
    a_aug = np.empty(n_aug, dtype=np.float64)
    y_aug = np.empty(n_aug, dtype=np.int64)

    out_idx = 0
    for _ in range(aug_factor):
        for i in range(n_fit):
            hh_a, hv_a = augment_sar_pair(
                hh_fit[i], hv_fit[i], rng, max_shift=max_shift, noise_std_db=noise_std_db
            )
            x_aug[out_idx] = extract_features_vector(hh_a.ravel(), hv_a.ravel(), inc_angle=None)
            a_aug[out_idx] = raw_angles_fit[i]
            y_aug[out_idx] = y_fit[i]
            out_idx += 1

    return (
        np.vstack([x_tab_fit, x_aug]).astype(np.float32),
        np.concatenate([raw_angles_fit, a_aug]),
        np.concatenate([y_fit, y_aug]),
    )


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    """Compute Accuracy, ROC-AUC, and Log Loss with safe probability clipping."""
    from sklearn.metrics import accuracy_score, log_loss, roc_auc_score

    p = np.clip(np.asarray(probs, dtype=np.float64), EPS, 1.0 - EPS)
    preds = (p >= threshold).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(y_true, preds)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "log_loss": float(log_loss(y_true, p, labels=[0, 1])),
    }


def fit_ensemble_weights_on_val(
    p_val_matrix: np.ndarray,
    y_val: np.ndarray,
    blend_space: str = "prob",
) -> np.ndarray:
    """
    Fit non-negative simplex weights `w` (`w >= 0, sum(w) == 1`) minimizing binary log-loss
    strictly on un-augmented `val_inner` predictions.
    """
    from sklearn.metrics import log_loss

    n_models = p_val_matrix.shape[1]
    if n_models == 1:
        return np.array([1.0], dtype=np.float64)

    p_clip = np.clip(np.asarray(p_val_matrix, dtype=np.float64), EPS, 1.0 - EPS)
    z_val = np.log(p_clip / (1.0 - p_clip))
    w0 = np.full(n_models, 1.0 / n_models, dtype=np.float64)

    def _blend(w: np.ndarray) -> np.ndarray:
        if blend_space == "logit":
            z = z_val @ w
            return np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), EPS, 1.0 - EPS)
        return np.clip(p_clip @ w, EPS, 1.0 - EPS)

    def _objective(w: np.ndarray) -> float:
        return float(log_loss(y_val, _blend(w), labels=[0, 1]))

    res = minimize(
        _objective,
        w0,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_models,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-9, "maxiter": 300},
    )
    if not res.success or not np.all(np.isfinite(res.x)):
        return w0
    w = np.clip(res.x, 0.0, 1.0)
    s = float(np.sum(w))
    return w / s if s > 0 else w0


def apply_ensemble_weights(
    p_matrix: np.ndarray,
    weights: np.ndarray,
    blend_space: str = "prob",
) -> np.ndarray:
    """Combine per-model probabilities using frozen ensemble weights."""
    p_clip = np.clip(np.asarray(p_matrix, dtype=np.float64), EPS, 1.0 - EPS)
    if blend_space == "logit":
        z = np.log(p_clip / (1.0 - p_clip)) @ weights
        return np.clip(1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0))), EPS, 1.0 - EPS)
    return np.clip(p_clip @ weights, EPS, 1.0 - EPS)


def select_threshold_on_val(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """
    Select classification threshold in `[0.10, 0.90]` maximizing accuracy strictly on
    `val_inner`, breaking ties closest to `0.50`.
    """
    best_thr = 0.50
    best_acc = -1.0
    for thr in np.linspace(0.10, 0.90, 161):
        acc = float(np.mean((p_val >= thr).astype(np.int64) == y_val))
        if acc > best_acc + 1e-12 or (
            abs(acc - best_acc) <= 1e-12 and abs(float(thr) - 0.50) < abs(best_thr - 0.50)
        ):
            best_acc = acc
            best_thr = float(thr)
    return best_thr


def fit_mlp_fold(
    x_fit_scaled: np.ndarray,
    y_fit: np.ndarray,
    x_val_scaled: np.ndarray,
    y_val: np.ndarray,
    x_test_scaled: np.ndarray,
    seed: int,
    max_epochs: int = 200,
    patience: int = 20,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Retrain a fresh scikit-learn MLPClassifier per fold with external early stopping
    monitored strictly on `val_inner` log-loss (never sklearn's internal random split).
    """
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import log_loss
    from sklearn.neural_network import MLPClassifier

    clf = MLPClassifier(
        hidden_layer_sizes=(128, 64),
        activation="relu",
        solver="adam",
        alpha=1e-2,
        batch_size=min(64, len(y_fit)),
        learning_rate_init=1e-3,
        max_iter=1,
        warm_start=True,
        early_stopping=False,
        shuffle=True,
        random_state=seed,
    )

    best_loss = float("inf")
    best_epoch = 0
    best_clf = None
    no_improve = 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for epoch in range(1, max_epochs + 1):
            clf.fit(x_fit_scaled, y_fit)
            p_va = np.clip(clf.predict_proba(x_val_scaled)[:, 1], EPS, 1.0 - EPS)
            va_loss = float(log_loss(y_val, p_va, labels=[0, 1]))
            if va_loss < best_loss - 1e-5:
                best_loss = va_loss
                best_epoch = epoch
                best_clf = copy.deepcopy(clf)
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

    final_clf = best_clf if best_clf is not None else clf
    p_val = np.clip(final_clf.predict_proba(x_val_scaled)[:, 1], EPS, 1.0 - EPS)
    p_test = np.clip(final_clf.predict_proba(x_test_scaled)[:, 1], EPS, 1.0 - EPS)
    return p_val.astype(np.float64), p_test.astype(np.float64), {
        "best_epoch": int(best_epoch),
        "val_log_loss": float(best_loss),
    }


def fit_xgb_fold(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Retrain a fresh XGBoost classifier per fold; early stopping uses `val_inner` only."""
    import xgboost as xgb

    model = xgb.XGBClassifier(
        n_estimators=1000,
        max_depth=4,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=3,
        reg_alpha=0.1,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="logloss",
        early_stopping_rounds=50,
        tree_method="hist",
        random_state=seed,
        n_jobs=max(1, os.cpu_count() or 1),
    )
    model.fit(x_fit, y_fit, eval_set=[(x_val, y_val)], verbose=False)
    p_val = np.clip(model.predict_proba(x_val)[:, 1], EPS, 1.0 - EPS)
    p_test = np.clip(model.predict_proba(x_test)[:, 1], EPS, 1.0 - EPS)
    best_iter = int(getattr(model, "best_iteration", model.n_estimators - 1))
    return p_val.astype(np.float64), p_test.astype(np.float64), {
        "best_iteration": best_iter,
    }


def fit_catboost_fold(
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Retrain a fresh CatBoost classifier per fold; early stopping uses `val_inner` only."""
    from catboost import CatBoostClassifier

    model = CatBoostClassifier(
        iterations=1500,
        depth=6,
        learning_rate=0.03,
        l2_leaf_reg=5.0,
        loss_function="Logloss",
        eval_metric="Logloss",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1,
    )
    model.fit(
        x_fit,
        y_fit,
        eval_set=(x_val, y_val),
        early_stopping_rounds=60,
        use_best_model=True,
        verbose=False,
    )
    p_val = np.clip(model.predict_proba(x_val)[:, 1], EPS, 1.0 - EPS)
    p_test = np.clip(model.predict_proba(x_test)[:, 1], EPS, 1.0 - EPS)
    return p_val.astype(np.float64), p_test.astype(np.float64), {
        "best_iteration": int(model.get_best_iteration()),
    }


def build_resnet50_fusion_model(
    weights: Optional[str] = "imagenet",
    use_angle: bool = True,
    learning_rate: float = 1e-4,
):
    """
    Build a fresh dual-input ResNet50 model matching the inspected topology of
    `backend/models/best_resnet_fusion.keras` WITHOUT loading any saved project checkpoint:
    - Backbone: ResNet50 (`include_top=False`, `conv1..conv5_block2_2_conv` frozen,
      `conv5_block2_2_relu..conv5_block3_out` trainable)
    - Head: GAP -> BN -> concat(angle -> Dense(16, relu) -> BN) -> Dense(64, relu)
      -> Dropout(0.4) -> Dense(32, relu) -> Dropout(0.2) -> Dense(1, sigmoid)
    """
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    img_input = keras.Input(shape=(CHIP_SIZE, CHIP_SIZE, 3), name="sar_image_input")
    base = tf.keras.applications.ResNet50(
        include_top=False,
        weights=weights,
        input_tensor=img_input,
    )

    unfreeze_from = "conv5_block2_2_relu"
    trainable = False
    for layer in base.layers:
        if layer.name == unfreeze_from:
            trainable = True
        layer.trainable = trainable

    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(base.output)
    x = layers.BatchNormalization(name="batch_normalization_33")(x)

    if use_angle:
        angle_input = keras.Input(shape=(1,), name="inc_angle_input")
        a = layers.Dense(16, activation="relu", name="dense_angle_1")(angle_input)
        a = layers.BatchNormalization(name="batch_normalization_34")(a)
        x = layers.Concatenate(name="feature_fusion")([x, a])
        inputs = [img_input, angle_input]
    else:
        inputs = img_input

    x = layers.Dense(64, activation="relu", name="dense_fc_1")(x)
    x = layers.Dropout(0.4, name="dropout_1")(x)
    x = layers.Dense(32, activation="relu", name="dense_fc_2")(x)
    x = layers.Dropout(0.2, name="dropout_2")(x)
    output = layers.Dense(1, activation="sigmoid", name="is_iceberg_output")(x)

    model = keras.Model(inputs=inputs, outputs=output, name="resnet50_fold_fresh")
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=learning_rate, weight_decay=1e-4),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc", curve="ROC")],
    )
    return model


def fit_resnet50_fold(
    hh_fit: np.ndarray,
    hv_fit: np.ndarray,
    ang_fit_scaled: np.ndarray,
    y_fit: np.ndarray,
    x_img_val_norm: np.ndarray,
    ang_val_scaled: np.ndarray,
    y_val: np.ndarray,
    x_img_test_norm: np.ndarray,
    ang_test_scaled: np.ndarray,
    preprocessor: FoldPreprocessor,
    seed: int,
    epochs: int = 25,
    batch_size: int = 32,
    patience: int = 6,
    weights: Optional[str] = "imagenet",
    use_angle: bool = True,
    max_shift: int = 2,
    noise_std_db: float = 0.15,
    learning_rate: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """
    Train a fresh ResNet50 fusion model strictly on `train_fit` with on-the-fly SAR
    augmentation, early-stopping on un-augmented `val_inner`. Never loads any project
    checkpoint from disk.
    """
    import tensorflow as tf
    from tensorflow import keras

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)

    class TrainFitSARSequence(keras.utils.Sequence):
        """Yields augmented batches built exclusively from `train_fit` raw HH/HV arrays."""

        def __init__(self) -> None:
            super().__init__()
            self.rng = np.random.default_rng(seed)
            self.order = self.rng.permutation(len(y_fit))

        def __len__(self) -> int:
            return int(math.ceil(len(y_fit) / batch_size))

        def __getitem__(self, idx: int):
            sl = self.order[idx * batch_size : (idx + 1) * batch_size]
            bs = len(sl)
            imgs = np.empty((bs, CHIP_SIZE, CHIP_SIZE, 3), dtype=np.float32)
            for j, i in enumerate(sl):
                hh_a, hv_a = augment_sar_pair(
                    hh_fit[i], hv_fit[i], self.rng, max_shift=max_shift, noise_std_db=noise_std_db
                )
                imgs[j] = build_composite_tensor(hh_a.ravel(), hv_a.ravel())
            imgs = preprocessor.transform_images(imgs)
            targets = y_fit[sl].astype(np.float32)
            if use_angle:
                return (imgs, ang_fit_scaled[sl]), targets
            return imgs, targets

        def on_epoch_end(self) -> None:
            self.order = self.rng.permutation(len(y_fit))

    model = build_resnet50_fusion_model(
        weights=weights,
        use_angle=use_angle,
        learning_rate=learning_rate,
    )

    train_seq = TrainFitSARSequence()
    val_inputs = (x_img_val_norm, ang_val_scaled) if use_angle else x_img_val_norm
    test_inputs = (x_img_test_norm, ang_test_scaled) if use_angle else x_img_test_norm

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=max(2, patience // 2),
            min_lr=1e-6,
            verbose=0,
        ),
    ]

    history = model.fit(
        train_seq,
        validation_data=(val_inputs, y_val.astype(np.float32)),
        epochs=epochs,
        callbacks=callbacks,
        verbose=0,
    )

    val_losses = history.history.get("val_loss", [])
    best_epoch = int(np.argmin(val_losses) + 1) if val_losses else len(history.history.get("loss", []))
    best_val_loss = float(np.min(val_losses)) if val_losses else float("nan")

    p_val = np.clip(model.predict(val_inputs, batch_size=batch_size, verbose=0).ravel(), EPS, 1.0 - EPS)
    p_test = np.clip(model.predict(test_inputs, batch_size=batch_size, verbose=0).ravel(), EPS, 1.0 - EPS)

    # Free TF graph/weights between outer folds
    del model
    keras.backend.clear_session()
    gc.collect()
    return p_val.astype(np.float64), p_test.astype(np.float64), {
        "epochs_run": len(val_losses),
        "best_epoch": best_epoch,
        "val_log_loss": best_val_loss,
        "weights": weights or "none",
    }


def aggregate_fold_metrics(fold_metric_list: Sequence[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """Compute mean and sample std (ddof=1) for accuracy, roc_auc, and log_loss."""
    out: Dict[str, Dict[str, float]] = {}
    for key in ("accuracy", "roc_auc", "log_loss"):
        vals = np.asarray([m[key] for m in fold_metric_list], dtype=np.float64)
        std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        out[key] = {"mean": float(np.mean(vals)), "std": std}
    return out


def format_summary_table(
    summary: Dict[str, Dict[str, Dict[str, float]]],
    model_order: Sequence[str],
) -> str:
    """Format mean +/- std summary table for terminal output."""
    header = f"{'Model':<22} | {'Accuracy':<17} | {'ROC-AUC':<17} | {'Log Loss':<17}"
    sep = "-" * len(header)
    lines = [header, sep]
    for name in model_order:
        s = summary[name]
        lines.append(
            f"{name:<22} | "
            f"{s['accuracy']['mean']:.4f} +/- {s['accuracy']['std']:.4f} | "
            f"{s['roc_auc']['mean']:.4f} +/- {s['roc_auc']['std']:.4f} | "
            f"{s['log_loss']['mean']:.4f} +/- {s['log_loss']['std']:.4f}"
        )
    return "\n".join(lines)


def run_cv(args: argparse.Namespace) -> Dict[str, object]:
    """Execute full leakage-free cross-validation run and return structured report."""
    output_path = _assert_safe_output_path(Path(args.output))
    selected_models = [m.strip().lower() for m in args.models.split(",") if m.strip()]
    valid_models = set(DEFAULT_MODELS)
    unknown = [m for m in selected_models if m not in valid_models]
    if unknown or not selected_models:
        raise ValueError(f"Invalid --models list {selected_models}; choose from {sorted(valid_models)}")

    weights: Optional[str] = None if args.weights.lower() == "none" else args.weights
    use_angle = not args.angle_free

    set_global_seed(args.seed)
    print(f"[INFO] Loading {args.data} ...")
    dataset = load_statoil_train_json(Path(args.data))
    print(
        f"[INFO] Loaded N={len(dataset)} chips "
        f"(ships={int(np.sum(dataset.y == 0))}, icebergs={int(np.sum(dataset.y == 1))}, "
        f"na_angles={int(np.sum(~np.isfinite(dataset.inc_angles)))})"
    )
    print("[INFO] Extracting strictly sample-local 58-d descriptors & Lee 5x5 chips ...")
    x_tab_base, x_img_base = extract_sample_local_arrays(dataset)

    folds = make_nested_splits(
        dataset.y,
        n_splits=args.n_splits,
        inner_val_frac=args.inner_val_frac,
        seed=args.seed,
        ids=dataset.ids,
    )
    folds_to_run = args.max_folds if args.max_folds is not None else len(folds)
    if folds_to_run < 1 or folds_to_run > len(folds):
        raise ValueError(f"--max-folds must be between 1 and {len(folds)}")

    save_each_fold = bool(args.save_each_fold or args.resume)
    checkpoint_dir: Optional[Path] = None
    if save_each_fold:
        checkpoint_dir = _assert_safe_output_path(
            output_path.parent / f"{output_path.stem}_folds"
        )
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    protocol: Dict[str, object] = {
        "dataset": str(Path(args.data).resolve()),
        "n_samples": int(len(dataset)),
        "outer_cv": f"StratifiedKFold(n_splits={args.n_splits}, shuffle=True, random_state={args.seed})",
        "folds_evaluated": int(folds_to_run),
        "inner_val_frac": float(args.inner_val_frac),
        "use_angle": bool(use_angle),
        "image_norm": args.image_norm,
        "blend_space": args.blend_space,
        "tabular_aug_factor": int(args.tabular_aug_factor),
        "max_shift_px": int(args.max_shift),
        "noise_std_db": float(args.noise_std_db),
        "mlp_max_epochs": int(args.mlp_max_epochs),
        "mlp_patience": int(args.mlp_patience),
        "resnet_weights": weights or "none",
        "resnet_epochs": int(args.resnet_epochs),
        "resnet_patience": int(args.resnet_patience),
        "resnet_lr": float(args.resnet_lr),
        "batch_size": int(args.batch_size),
        "models": selected_models,
        "deployed_models_loaded": False,
        "orbit_angle_note": (
            "StratifiedKFold with inc_angle matches the requested protocol; "
            "for orbit-shift evaluation without acquisition-angle confounding, rerun with --angle-free."
            if use_angle
            else "Angle-free evaluation enabled (inc_angle excluded from all models)."
        ),
    }
    fingerprint = _protocol_fingerprint(protocol)
    model_order = list(selected_models) + ["ensemble_thr_0.50", "ensemble_val_thr"]

    per_model_fold_metrics: Dict[str, List[Dict[str, float]]] = {m: [] for m in model_order}
    fold_records: List[Dict[str, object]] = []

    def _build_report_payload(is_final: bool) -> Dict[str, object]:
        summary_cur = {
            name: aggregate_fold_metrics(per_model_fold_metrics[name])
            for name in model_order
        }
        return {
            "protocol": protocol,
            "protocol_fingerprint": fingerprint,
            "completed_folds": len(fold_records),
            "target_folds": int(folds_to_run),
            "is_complete": bool(is_final and len(fold_records) == folds_to_run),
            "summary_mean_std": summary_cur,
            "folds": fold_records,
        }

    for fold_idx in range(folds_to_run):
        fold_file = (
            checkpoint_dir / f"fold_{fold_idx}.json" if checkpoint_dir is not None else None
        )
        if args.resume and fold_file is not None and fold_file.is_file():
            cached = json.loads(fold_file.read_text(encoding="utf-8"))
            cached_fp = cached.get("protocol_fingerprint")
            if cached_fp != fingerprint:
                raise ValueError(
                    f"Checkpoint mismatch in {fold_file}: expected protocol_fingerprint "
                    f"{fingerprint}, found {cached_fp}. Use a fresh --output path or remove old checkpoints."
                )
            cached_record = cached["fold_record"]
            for name in model_order:
                per_model_fold_metrics[name].append(cached_record["test_metrics"][name])
            fold_records.append(cached_record)
            print(
                f"\n[FOLD {fold_idx + 1}/{folds_to_run}] RESUMED from {fold_file} "
                f"(ensemble acc={cached_record['test_metrics']['ensemble_val_thr']['accuracy']:.4f}, "
                f"auc={cached_record['test_metrics']['ensemble_val_thr']['roc_auc']:.4f}, "
                f"logloss={cached_record['test_metrics']['ensemble_val_thr']['log_loss']:.4f})"
            )
            _atomic_write_json(output_path, _build_report_payload(is_final=False))
            continue

        tr_idx, va_idx, te_idx = folds[fold_idx]
        fold_seed = args.seed + fold_idx * 100
        assert_disjoint_splits(tr_idx, va_idx, te_idx, len(dataset), ids=dataset.ids)

        print(
            f"\n[FOLD {fold_idx + 1}/{folds_to_run}] "
            f"train_fit={len(tr_idx)}, val_inner={len(va_idx)}, test_outer={len(te_idx)}"
        )

        # 1. Fit ALL imputers & scalers strictly on `train_fit`
        prep = FoldPreprocessor(use_angle=use_angle, image_norm=args.image_norm)
        prep.fit(
            x_tab_base[tr_idx],
            dataset.inc_angles[tr_idx],
            x_img_base[tr_idx],
            fit_indices=tr_idx,
        )

        # 2. Augment `train_fit` ONLY for tabular models (if enabled)
        x_tab_tr_raw_src, ang_tr_src, y_tr_src = build_augmented_tabular_fit(
            dataset.hh_raw[tr_idx],
            dataset.hv_raw[tr_idx],
            x_tab_base[tr_idx],
            dataset.inc_angles[tr_idx],
            dataset.y[tr_idx],
            aug_factor=args.tabular_aug_factor,
            seed=fold_seed + 1,
            max_shift=args.max_shift,
            noise_std_db=args.noise_std_db,
        )

        x_tab_tr_imp, x_tab_tr_scaled = prep.transform_tabular(x_tab_tr_raw_src, ang_tr_src)
        x_tab_va_imp, x_tab_va_scaled = prep.transform_tabular(x_tab_base[va_idx], dataset.inc_angles[va_idx])
        x_tab_te_imp, x_tab_te_scaled = prep.transform_tabular(x_tab_base[te_idx], dataset.inc_angles[te_idx])

        # 3. Retrain every requested model fresh for this fold (never load backend/models checkpoints)
        p_val_cols: List[np.ndarray] = []
        p_test_cols: List[np.ndarray] = []
        model_meta: Dict[str, object] = {}
        fold_metrics: Dict[str, Dict[str, float]] = {}

        for m_name in selected_models:
            if m_name == "mlp":
                p_va, p_te, meta = fit_mlp_fold(
                    x_tab_tr_scaled,
                    y_tr_src,
                    x_tab_va_scaled,
                    dataset.y[va_idx],
                    x_tab_te_scaled,
                    seed=fold_seed + 11,
                    max_epochs=args.mlp_max_epochs,
                    patience=args.mlp_patience,
                )
            elif m_name == "xgb":
                p_va, p_te, meta = fit_xgb_fold(
                    x_tab_tr_imp,
                    y_tr_src,
                    x_tab_va_imp,
                    dataset.y[va_idx],
                    x_tab_te_imp,
                    seed=fold_seed + 22,
                )
            elif m_name == "catboost":
                p_va, p_te, meta = fit_catboost_fold(
                    x_tab_tr_imp,
                    y_tr_src,
                    x_tab_va_imp,
                    dataset.y[va_idx],
                    x_tab_te_imp,
                    seed=fold_seed + 33,
                )
            elif m_name == "resnet50":
                ang_fit_scaled = prep.transform_angles(dataset.inc_angles[tr_idx])
                ang_va_scaled = prep.transform_angles(dataset.inc_angles[va_idx])
                ang_te_scaled = prep.transform_angles(dataset.inc_angles[te_idx])
                x_img_va_norm = prep.transform_images(x_img_base[va_idx])
                x_img_te_norm = prep.transform_images(x_img_base[te_idx])
                p_va, p_te, meta = fit_resnet50_fold(
                    dataset.hh_raw[tr_idx],
                    dataset.hv_raw[tr_idx],
                    ang_fit_scaled,
                    dataset.y[tr_idx],
                    x_img_va_norm,
                    ang_va_scaled,
                    dataset.y[va_idx],
                    x_img_te_norm,
                    ang_te_scaled,
                    preprocessor=prep,
                    seed=fold_seed + 44,
                    epochs=args.resnet_epochs,
                    batch_size=args.batch_size,
                    patience=args.resnet_patience,
                    weights=weights,
                    use_angle=use_angle,
                    max_shift=args.max_shift,
                    noise_std_db=args.noise_std_db,
                    learning_rate=args.resnet_lr,
                )
            else:
                raise AssertionError(f"Unhandled model {m_name}")

            p_val_cols.append(p_va)
            p_test_cols.append(p_te)
            model_meta[m_name] = meta
            m_metrics = compute_binary_metrics(dataset.y[te_idx], p_te, threshold=0.50)
            fold_metrics[m_name] = m_metrics
            per_model_fold_metrics[m_name].append(m_metrics)
            print(
                f"  - {m_name:<9} acc={m_metrics['accuracy']:.4f} "
                f"auc={m_metrics['roc_auc']:.4f} logloss={m_metrics['log_loss']:.4f} {meta}"
            )

        # 4. Fit ensemble weights and threshold strictly on `val_inner`
        p_val_mat = np.column_stack(p_val_cols)
        p_test_mat = np.column_stack(p_test_cols)
        ens_weights = fit_ensemble_weights_on_val(
            p_val_mat, dataset.y[va_idx], blend_space=args.blend_space
        )
        p_ens_val = apply_ensemble_weights(p_val_mat, ens_weights, blend_space=args.blend_space)
        best_thr = select_threshold_on_val(dataset.y[va_idx], p_ens_val)

        # 5. Evaluate frozen ensemble ONCE on `test_outer`
        p_ens_test = apply_ensemble_weights(p_test_mat, ens_weights, blend_space=args.blend_space)
        ens_metrics_tuned = compute_binary_metrics(dataset.y[te_idx], p_ens_test, threshold=best_thr)
        ens_metrics_half = compute_binary_metrics(dataset.y[te_idx], p_ens_test, threshold=0.50)

        fold_metrics["ensemble_val_thr"] = ens_metrics_tuned
        fold_metrics["ensemble_thr_0.50"] = ens_metrics_half
        per_model_fold_metrics["ensemble_val_thr"].append(ens_metrics_tuned)
        per_model_fold_metrics["ensemble_thr_0.50"].append(ens_metrics_half)

        w_map = {m: round(float(w), 4) for m, w in zip(selected_models, ens_weights)}
        print(
            f"  => ensemble(val_thr={best_thr:.3f}, w={w_map}) "
            f"acc={ens_metrics_tuned['accuracy']:.4f} (acc@0.50={ens_metrics_half['accuracy']:.4f}) "
            f"auc={ens_metrics_tuned['roc_auc']:.4f} logloss={ens_metrics_tuned['log_loss']:.4f}"
        )

        fold_record = {
            "fold": fold_idx,
            "counts": {
                "train_fit": int(len(tr_idx)),
                "train_fit_tabular_aug": int(len(y_tr_src)),
                "val_inner": int(len(va_idx)),
                "test_outer": int(len(te_idx)),
            },
            "fitted_median_angle": prep.fitted_median_angle,
            "ensemble_weights": w_map,
            "val_selected_threshold": round(best_thr, 4),
            "model_meta": model_meta,
            "test_metrics": fold_metrics,
        }
        fold_records.append(fold_record)

        if save_each_fold and fold_file is not None:
            _atomic_write_json(
                fold_file,
                {
                    "protocol_fingerprint": fingerprint,
                    "fold_record": fold_record,
                },
            )
            _atomic_write_json(output_path, _build_report_payload(is_final=False))
            print(
                f"  [CHECKPOINT] Saved fold {fold_idx + 1}/{folds_to_run} -> {fold_file} "
                f"and updated {output_path}"
            )

    result = _build_report_payload(is_final=True)
    summary = result["summary_mean_std"]

    print("\n=== Leakage-Free Stratified K-Fold Summary (mean +/- sample std, ddof=1) ===")
    print(format_summary_table(summary, model_order))

    _atomic_write_json(output_path, result)
    print(f"\n[INFO] Saved CV report to {output_path} (backend/models untouched)")
    return result


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Leakage-free stratified 5-fold CV evaluator for Statoil train.json"
    )
    parser.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="Path to Statoil train.json")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output JSON summary path (never inside backend/models/)",
    )
    parser.add_argument("--n-splits", type=int, default=5, help="Number of outer stratified folds")
    parser.add_argument(
        "--max-folds",
        type=int,
        default=None,
        help="Optional cap on number of outer folds to run (for smoke testing)",
    )
    parser.add_argument(
        "--inner-val-frac",
        type=float,
        default=0.20,
        help="Fraction of each outer training fold reserved for val_inner",
    )
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated subset of: mlp,xgb,catboost,resnet50",
    )
    parser.add_argument(
        "--angle-free",
        action="store_true",
        help="Exclude inc_angle from all models",
    )
    parser.add_argument(
        "--image-norm",
        choices=("fold_zscore", "minmax"),
        default="fold_zscore",
        help="Fold-fitted channel z-score (default) or sample-local [0,1] minmax",
    )
    parser.add_argument(
        "--blend-space",
        choices=("prob", "logit"),
        default="prob",
        help="Space for val_inner ensemble weight optimization",
    )
    parser.add_argument(
        "--tabular-aug-factor",
        type=int,
        default=1,
        help="Number of augmented copies per train_fit chip for tabular models (0 disables)",
    )
    parser.add_argument("--max-shift", type=int, default=2, help="Max +/- reflect shift in pixels")
    parser.add_argument("--noise-std-db", type=float, default=0.15, help="Additive dB jitter std")
    parser.add_argument("--mlp-max-epochs", type=int, default=200)
    parser.add_argument("--mlp-patience", type=int, default=20)
    parser.add_argument("--resnet-epochs", type=int, default=25)
    parser.add_argument("--resnet-patience", type=int, default=6)
    parser.add_argument("--resnet-lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--weights",
        default="imagenet",
        help="ResNet50 initialization ('imagenet' or 'none'); never loads project checkpoints",
    )
    parser.add_argument(
        "--save-each-fold",
        action="store_true",
        help="Atomically checkpoint each fold JSON and rolling summary after every fold",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from compatible per-fold checkpoints next to --output (implies --save-each-fold)",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    run_cv(parse_args())
