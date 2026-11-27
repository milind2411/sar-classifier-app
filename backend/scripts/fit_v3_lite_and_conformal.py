"""
Fit v3-lite (4-model native stack) and Mondrian conformal quantiles cleanly from
saved 5-fold OOF arrays (`local_data/v3_eval/`) and update `backend/models/v3_config.json`.

Usage:
  python backend/scripts/fit_v3_lite_and_conformal.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize, minimize_scalar

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from conformal import fit_mondrian_conformal  # noqa: E402

LOCAL_DATA = REPO_ROOT / "local_data"
V3_EVAL = LOCAL_DATA / "v3_eval"
V3_CONFIG_PATH = BACKEND_DIR / "models" / "v3_config.json"

LITE_MEMBERS = ["small_cnn_raw", "convnext_tiny", "densenet121_crop45", "xgb_angle_free"]
OOF_FILES = {
    "small_cnn_raw": "oof_small_cnn_raw_logits.npy",
    "convnext_tiny": "oof_convnext_tiny_logits.npy",
    "densenet121_crop45": "oof_densenet121_crop45_logits.npy",
    "xgb_angle_free": "oof_gbdt_logits.npy",
}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_c = np.clip(np.asarray(z, dtype=np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z_c))


def _roc_auc_exact(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n_pos, n_neg = int(np.sum(pos)), int(np.sum(~pos))
    order = np.argsort(y_score, kind="mergesort")
    sorted_s = y_score[order]
    ranks = np.empty_like(sorted_s, dtype=np.float64)
    i, n = 0, len(sorted_s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    orig = np.empty_like(ranks)
    orig[order] = ranks
    return float((np.sum(orig[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(temp: float) -> float:
        p = np.clip(_sigmoid(logits / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    return float(minimize_scalar(_nll, bounds=(0.25, 4.0), method="bounded").x)


def _fit_l2_logreg(X: np.ndarray, y: np.ndarray, C: float = 0.5) -> tuple[np.ndarray, float]:
    n_f = X.shape[1]

    def _obj_grad(params: np.ndarray):
        w, b = params[:n_f], params[n_f]
        p = _sigmoid(X @ w + b)
        p_c = np.clip(p, 1e-12, 1.0 - 1e-12)
        nll = -np.sum(y * np.log(p_c) + (1 - y) * np.log(1 - p_c))
        reg = 0.5 * float(np.dot(w, w)) / C
        err = p - y
        grad_w = X.T @ err + w / C
        grad_b = float(np.sum(err))
        return float(nll + reg), np.concatenate([grad_w, [grad_b]])

    res = minimize(_obj_grad, np.zeros(n_f + 1, dtype=np.float64), jac=True, method="BFGS", options={"gtol": 1e-8})
    return res.x[:n_f], float(res.x[n_f])


def _fit_calibrated_stack(Z_tr: np.ndarray, y_tr: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    temps = np.array([_fit_temperature(Z_tr[:, j], y_tr) for j in range(Z_tr.shape[1])], dtype=np.float64)
    w, b = _fit_l2_logreg(Z_tr / temps, y_tr, C=0.5)
    return temps, w, b


def _find_min_threshold_for_target(
    probs: np.ndarray, y: np.ndarray, target_acc: float = 0.97, min_cov_frac: float = 0.10
) -> float:
    conf = np.maximum(probs, 1.0 - probs)
    pred = (probs >= 0.5).astype(int)
    min_count = max(20, int(round(len(y) * min_cov_frac)))
    best_thr, best_acc = 0.995, -1.0
    for thr in np.round(np.arange(0.50, 0.996, 0.005), 4):
        acc_mask = conf >= thr
        n_acc = int(np.sum(acc_mask))
        if n_acc < min_count:
            continue
        acc = float(np.mean(pred[acc_mask] == y[acc_mask]))
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
        if acc >= target_acc:
            return float(thr)
    return best_thr


def main() -> int:
    train_data = json.loads((LOCAL_DATA / "train.json").read_text(encoding="utf-8"))
    y = np.array([int(r["is_iceberg"]) for r in train_data], dtype=np.int64)
    n = len(y)

    cv_folds = json.loads((V3_EVAL / "cv_folds.json").read_text(encoding="utf-8"))
    fold_of = np.full(n, -1, dtype=np.int64)
    folds = []
    all_idx = np.arange(n, dtype=int)
    for k_str in sorted(cv_folds.keys(), key=int):
        va = np.array(cv_folds[k_str], dtype=int)
        tr = np.setdiff1d(all_idx, va)
        fold_of[va] = int(k_str)
        folds.append((int(k_str), tr, va))

    Z4 = np.column_stack([
        np.asarray(np.load(V3_EVAL / OOF_FILES[name]), dtype=np.float64).reshape(-1)
        for name in LITE_MEMBERS
    ])

    oof_lite_probs = np.zeros(n, dtype=np.float64)
    fold_thresholds = []
    sel_accepted_mask = np.zeros(n, dtype=bool)

    for k, tr_idx, va_idx in folds:
        temps_k, w_k, b_k = _fit_calibrated_stack(Z4[tr_idx], y[tr_idx])
        va_probs = _sigmoid((Z4[va_idx] / temps_k) @ w_k + b_k)
        oof_lite_probs[va_idx] = va_probs

        # Inner 4-fold threshold selection strictly on tr_idx
        inner_probs = np.zeros(len(tr_idx), dtype=np.float64)
        inner_folds = fold_of[tr_idx]
        for f_in in sorted(set(inner_folds.tolist())):
            in_tr = inner_folds != f_in
            in_va = inner_folds == f_in
            in_t, in_w, in_b = _fit_calibrated_stack(Z4[tr_idx[in_tr]], y[tr_idx[in_tr]])
            inner_probs[in_va] = _sigmoid((Z4[tr_idx[in_va]] / in_t) @ in_w + in_b)
        t_k = _find_min_threshold_for_target(inner_probs, y[tr_idx], target_acc=0.97)
        fold_thresholds.append(round(float(t_k), 4))
        va_conf = np.maximum(va_probs, 1.0 - va_probs)
        sel_accepted_mask[va_idx] = va_conf >= t_k

    # Evaluate v3-lite nested CV metrics
    pred_lite = (oof_lite_probs >= 0.5).astype(int)
    p_clip = np.clip(oof_lite_probs, 1e-7, 1.0 - 1e-7)
    full_acc = float(np.mean(pred_lite == y))
    full_ll = float(-np.mean(y * np.log(p_clip) + (1 - y) * np.log(1 - p_clip)))
    full_auc = _roc_auc_exact(y, oof_lite_probs)
    sel_acc = float(np.mean(pred_lite[sel_accepted_mask] == y[sel_accepted_mask]))
    sel_cov = float(np.mean(sel_accepted_mask))
    fp_lite = int(np.sum((pred_lite == 1) & (y == 0)))
    fn_lite = int(np.sum((pred_lite == 0) & (y == 1)))
    median_thr = round(float(np.median(fold_thresholds)), 4)

    # Final deployment fit on full OOF Z4
    final_temps, final_w, final_b = _fit_calibrated_stack(Z4, y)

    # Mondrian conformal calibration for shipped v3 (and v3-lite)
    oof_v3_probs = np.asarray(np.load(V3_EVAL / "oof_v3_nested_probs.npy"), dtype=np.float64).reshape(-1)
    conformal_v3 = fit_mondrian_conformal(oof_v3_probs, y, alpha_iceberg=0.02, alpha_ship=0.05)
    conformal_lite = fit_mondrian_conformal(oof_lite_probs, y, alpha_iceberg=0.02, alpha_ship=0.05)

    v3_cfg = json.loads(V3_CONFIG_PATH.read_text(encoding="utf-8"))
    v3_cfg["conformal"] = conformal_v3
    v3_cfg["v3_lite"] = {
        "version": "v3-lite",
        "uses_inc_angle": False,
        "tta_views": 8,
        "review_threshold": median_thr,
        "stack_mode": "logit_stack_l2",
        "nested_cv_metrics": {
            "full_accuracy": round(full_acc, 5),
            "full_logloss": round(full_ll, 5),
            "full_auc": round(full_auc, 5),
            "selective_accuracy": round(sel_acc, 5),
            "selective_coverage": round(sel_cov, 5),
            "fold_thresholds": fold_thresholds,
            "ship_as_iceberg_fp": fp_lite,
            "iceberg_as_ship_fn": fn_lite,
        },
        "temperatures": {name: round(float(t), 5) for name, t in zip(LITE_MEMBERS, final_temps)},
        "meta_learner": {
            "type": "logistic_regression_l2",
            "use_regime_features": False,
            "feature_order": LITE_MEMBERS,
            "weights": [round(float(w), 6) for w in final_w],
            "intercept": round(float(final_b), 6),
        },
        "conformal": conformal_lite,
    }
    V3_CONFIG_PATH.write_text(json.dumps(v3_cfg, indent=2) + "\n", encoding="utf-8")

    print(f"v3-lite nested CV: Acc={full_acc*100:.2f}%, LogLoss={full_ll:.5f}, AUC={full_auc:.5f}, SelAcc={sel_acc*100:.2f}% @ {sel_cov*100:.2f}% cov (thr={median_thr})")
    print(f"v3 conformal     : q_ice={conformal_v3['q_iceberg']}, q_ship={conformal_v3['q_ship']}, cov={conformal_v3['empirical_coverage']}")
    print(f"v3-lite conformal: q_ice={conformal_lite['q_iceberg']}, q_ship={conformal_lite['q_ship']}, cov={conformal_lite['empirical_coverage']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
