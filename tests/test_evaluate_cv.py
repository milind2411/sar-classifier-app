"""Leakage-invariant and integration tests for root `evaluate_cv.py`."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import evaluate_cv as ev


def test_nested_splits_disjoint_and_deterministic():
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 50, dtype=np.int64)
    rng.shuffle(y)
    ids = [f"chip_{i}" for i in range(len(y))]

    folds_a = ev.make_nested_splits(y, n_splits=5, inner_val_frac=0.2, seed=42, ids=ids)
    folds_b = ev.make_nested_splits(y, n_splits=5, inner_val_frac=0.2, seed=42, ids=ids)
    assert len(folds_a) == 5

    all_test = []
    for (tr_a, va_a, te_a), (tr_b, va_b, te_b) in zip(folds_a, folds_b):
        np.testing.assert_array_equal(tr_a, tr_b)
        np.testing.assert_array_equal(va_a, va_b)
        np.testing.assert_array_equal(te_a, te_b)
        ev.assert_disjoint_splits(tr_a, va_a, te_a, len(y), ids=ids)
        all_test.extend(te_a.tolist())

    assert sorted(all_test) == list(range(len(y)))


def test_fold_preprocessor_ignores_val_and_test():
    rng = np.random.default_rng(7)
    n = 30
    x_tab = rng.normal(0.0, 1.0, size=(n, 58)).astype(np.float32)
    angles = rng.uniform(30.0, 45.0, size=n)
    angles[[0, 10, 20]] = np.nan
    x_img = rng.uniform(0.0, 1.0, size=(n, 75, 75, 3)).astype(np.float32)

    tr_idx = np.arange(0, 18)
    va_idx = np.arange(18, 24)
    te_idx = np.arange(24, 30)

    p1 = ev.FoldPreprocessor(use_angle=True, image_norm="fold_zscore").fit(
        x_tab[tr_idx], angles[tr_idx], x_img[tr_idx], fit_indices=tr_idx
    )

    # Corrupt val and test wildly; fit stats on train_fit must remain bit-identical
    x_tab_c = x_tab.copy()
    angles_c = angles.copy()
    x_img_c = x_img.copy()
    x_tab_c[va_idx] = 9999.0
    x_tab_c[te_idx] = -9999.0
    angles_c[va_idx] = 500.0
    angles_c[te_idx] = -500.0
    x_img_c[va_idx] = 1e4
    x_img_c[te_idx] = -1e4

    p2 = ev.FoldPreprocessor(use_angle=True, image_norm="fold_zscore").fit(
        x_tab_c[tr_idx], angles_c[tr_idx], x_img_c[tr_idx], fit_indices=tr_idx
    )

    assert p1.fitted_median_angle == p2.fitted_median_angle
    np.testing.assert_allclose(p1.tab_scaler.mean_, p2.tab_scaler.mean_)
    np.testing.assert_allclose(p1.tab_scaler.scale_, p2.tab_scaler.scale_)
    np.testing.assert_allclose(p1.img_mean, p2.img_mean)
    np.testing.assert_allclose(p1.img_std, p2.img_std)

    # Verify missing angle in val/test gets imputed with train_fit median
    x_te_imp, _ = p1.transform_tabular(x_tab[te_idx], np.array([np.nan] * len(te_idx)))
    np.testing.assert_allclose(x_te_imp[:, -2], p1.fitted_median_angle)
    np.testing.assert_allclose(x_te_imp[:, -1], 1.0)


def test_safe_output_path_rejects_backend_models():
    bad = REPO_ROOT / "backend" / "models" / "evil.json"
    with pytest.raises(ValueError, match="Refusing to write"):
        ev._assert_safe_output_path(bad)

    good = REPO_ROOT / "local_data" / "cv_eval_results.json"
    assert ev._assert_safe_output_path(good) == good.resolve()


def test_augmentation_preserves_shape_and_original_rows():
    rng = np.random.default_rng(123)
    hh = rng.normal(-20.0, 3.0, size=(4, 75, 75)).astype(np.float32)
    hv = rng.normal(-25.0, 2.5, size=(4, 75, 75)).astype(np.float32)
    x_tab = np.stack(
        [ev.extract_features_vector(hh[i].ravel(), hv[i].ravel()) for i in range(4)]
    )
    angles = np.array([34.5, np.nan, 39.2, 41.0])
    y = np.array([0, 1, 0, 1], dtype=np.int64)

    x_out, a_out, y_out = ev.build_augmented_tabular_fit(
        hh, hv, x_tab, angles, y, aug_factor=2, seed=42
    )
    assert x_out.shape == (12, 58)
    assert a_out.shape == (12,)
    assert y_out.shape == (12,)
    assert np.all(np.isfinite(x_out))
    np.testing.assert_array_equal(x_out[:4], x_tab)
    np.testing.assert_array_equal(y_out, np.tile(y, 3))


def test_ensemble_weights_and_threshold_simplex():
    rng = np.random.default_rng(11)
    y = np.array([0] * 30 + [1] * 30, dtype=np.int64)
    p_good = np.where(y == 1, rng.uniform(0.7, 0.99, 60), rng.uniform(0.01, 0.3, 60))
    p_bad = rng.uniform(0.4, 0.6, 60)
    p_mat = np.column_stack([p_good, p_bad])

    w = ev.fit_ensemble_weights_on_val(p_mat, y, blend_space="prob")
    assert w.shape == (2,)
    assert np.all(w >= -1e-9)
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert w[0] > w[1]

    thr = ev.select_threshold_on_val(y, ev.apply_ensemble_weights(p_mat, w))
    assert 0.10 <= thr <= 0.90


def test_run_cv_smoke_all_four_models_synthetic(tmp_path):
    rng = np.random.default_rng(99)
    rows = []
    for i in range(40):
        label = i % 2
        # Give synthetic ships/icebergs distinct central backscatter so metrics are well-defined
        base = -22.0 + rng.normal(0.0, 2.0, size=(75, 75))
        if label == 1:
            base[32:43, 32:43] += 10.0
        else:
            base[35:40, 30:45] += 14.0
        hv = base - 5.0 + rng.normal(0.0, 1.0, size=(75, 75))
        angle = "na" if i % 10 == 0 else float(rng.uniform(31.0, 44.0))
        rows.append(
            {
                "id": f"syn_{i}",
                "band_1": base.ravel().tolist(),
                "band_2": hv.ravel().tolist(),
                "inc_angle": angle,
                "is_iceberg": label,
            }
        )

    data_path = tmp_path / "train.json"
    out_path = tmp_path / "out.json"
    data_path.write_text(json.dumps(rows), encoding="utf-8")

    args = ev.parse_args(
        [
            "--data",
            str(data_path),
            "--output",
            str(out_path),
            "--n-splits",
            "2",
            "--max-folds",
            "2",
            "--inner-val-frac",
            "0.25",
            "--models",
            "mlp,xgb,catboost,resnet50",
            "--weights",
            "none",
            "--resnet-epochs",
            "1",
            "--mlp-max-epochs",
            "3",
            "--batch-size",
            "8",
            "--tabular-aug-factor",
            "1",
        ]
    )
    res = ev.run_cv(args)
    assert out_path.is_file()
    assert res["protocol"]["deployed_models_loaded"] is False
    assert len(res["folds"]) == 2
    for key in ("mlp", "xgb", "catboost", "resnet50", "ensemble_thr_0.50", "ensemble_val_thr"):
        s = res["summary_mean_std"][key]
        for m in ("accuracy", "roc_auc", "log_loss"):
            assert np.isfinite(s[m]["mean"])
            assert np.isfinite(s[m]["std"])
    for fold in res["folds"]:
        c = fold["counts"]
        assert c["train_fit"] + c["val_inner"] + c["test_outer"] == 40
        assert c["train_fit_tabular_aug"] == 2 * c["train_fit"]


def test_save_each_fold_and_resume_with_mismatch_guard(tmp_path):
    rng = np.random.default_rng(7)
    rows = []
    for i in range(40):
        label = i % 2
        base = -22.0 + rng.normal(0.0, 2.0, size=(75, 75))
        if label == 1:
            base[32:43, 32:43] += 10.0
        else:
            base[35:40, 30:45] += 14.0
        hv = base - 5.0 + rng.normal(0.0, 1.0, size=(75, 75))
        rows.append(
            {
                "id": f"ckpt_{i}",
                "band_1": base.ravel().tolist(),
                "band_2": hv.ravel().tolist(),
                "inc_angle": float(rng.uniform(31.0, 44.0)),
                "is_iceberg": label,
            }
        )

    data_path = tmp_path / "train.json"
    out_path = tmp_path / "cv_results.json"
    data_path.write_text(json.dumps(rows), encoding="utf-8")

    # Run fold 0 only with checkpointing enabled
    args_f0 = ev.parse_args(
        [
            "--data",
            str(data_path),
            "--output",
            str(out_path),
            "--n-splits",
            "2",
            "--max-folds",
            "1",
            "--inner-val-frac",
            "0.25",
            "--models",
            "xgb",
            "--tabular-aug-factor",
            "0",
            "--save-each-fold",
        ]
    )
    res_f0 = ev.run_cv(args_f0)
    ckpt_dir = tmp_path / "cv_results_folds"
    assert (ckpt_dir / "fold_0.json").is_file()
    assert not (ckpt_dir / "fold_1.json").is_file()
    assert res_f0["completed_folds"] == 1
    assert res_f0["is_complete"] is True

    # Resume to complete fold 1 without rerunning fold 0
    args_full = ev.parse_args(
        [
            "--data",
            str(data_path),
            "--output",
            str(out_path),
            "--n-splits",
            "2",
            "--max-folds",
            "2",
            "--inner-val-frac",
            "0.25",
            "--models",
            "xgb",
            "--tabular-aug-factor",
            "0",
            "--resume",
        ]
    )
    res_full = ev.run_cv(args_full)
    assert (ckpt_dir / "fold_1.json").is_file()
    assert res_full["completed_folds"] == 2
    assert res_full["is_complete"] is True
    assert res_full["folds"][0] == res_f0["folds"][0]

    # Resuming with incompatible config must raise ValueError instead of mixing folds
    args_mismatch = ev.parse_args(
        [
            "--data",
            str(data_path),
            "--output",
            str(out_path),
            "--n-splits",
            "2",
            "--max-folds",
            "2",
            "--inner-val-frac",
            "0.25",
            "--models",
            "xgb",
            "--tabular-aug-factor",
            "0",
            "--angle-free",
            "--resume",
        ]
    )
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        ev.run_cv(args_mismatch)
