#!/usr/bin/env python3
"""
SAR Foundation Model (SARATR-X & CROMA) Benchmark on Strictly Angle-Free `fold_coarse`.

Evaluates domain-specific SAR self-supervised pretraining vs. ImageNet CNNs on the
exact 5-fold incidence-angle-grouped cross-validation split (`local_data/v3_eval/cv_folds.json`):

  Backbones (`--backbone`):
    - `saratrx`: SARATR-X HiViT-Base MAE checkpoint (`waterdisappear/SARATR-X`), adapting
                 2-pol Sentinel-1 input cleanly to 3-channel [HH_dB, HV_dB, 0.5*(HH+HV)] @ 224x224.
    - `croma`:   CROMA Sentinel-1 SAR encoder (`antofuller/CROMA`), adapting dual-pol input cleanly
                 via dB-space [-50, 35] clipping and official CROMA per-channel mean +/- 2*std
                 scaling to [0, 1] @ 120x120.

  Two-Stage Low-Data Adaptation Protocol (N = 1,604, strictly angle-free):
    - Stage A (Linear Probe): Frozen SAR backbone embeddings -> StandardScaler + L2 Logistic Regression
      evaluated strictly per outer fold to establish zero-fine-tuning pretraining quality.
    - Stage B (Rank-8 LoRA + Partial Last-Block Fine-Tuning): Injects rank-8 LoRA adapters into
      attention linear projections and unfreezes the final transformer block with D4 dihedral
      augmentation, AdamW, cosine LR schedule with warmup, and 8-view D4 TTA at validation time.

  Post-Hoc Level-2 Stacking Check:
    - Saves out-of-fold validation logits to `local_data/v3_eval/oof_v4_<backbone>_logits.npy`.
    - Runs nested 5-fold calibrated L2 stacking (`v3 + v4_<backbone>`) to test whether adding
      the SAR Foundation Model improves over the frozen `v3` stack (LogLoss < 0.1998 threshold).

Google Colab Example Usage:
    # 1. SARATR-X
    git clone https://github.com/waterdisappear/SARATR-X.git third_party/SARATR-X
    python scripts/train_v4_sar_fm_colab.py \\
        --backbone saratrx \\
        --repo-dir third_party/SARATR-X \\
        --checkpoint mae_hivit_base_1600ep.pth

    # 2. CROMA
    git clone https://github.com/antofuller/CROMA.git third_party/CROMA
    python scripts/train_v4_sar_fm_colab.py \\
        --backbone croma \\
        --repo-dir third_party/CROMA \\
        --checkpoint CROMA_base.pt

    # 3. Stack evaluation only on already-generated OOF logits (CPU, no PyTorch required)
    python scripts/train_v4_sar_fm_colab.py --backbone saratrx --eval-stack-only
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize, minimize_scalar

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_DATA = REPO_ROOT / "local_data"
V3_EVAL_DIR = LOCAL_DATA / "v3_eval"

V3_OOF_FILES = {
    "small_cnn_raw": "oof_small_cnn_raw_logits.npy",
    "convnext_tiny": "oof_convnext_tiny_logits.npy",
    "densenet121_crop45": "oof_densenet121_crop45_logits.npy",
    "xgb_angle_free": "oof_gbdt_logits.npy",
}
BASELINE_LOGLOSS_TARGET = 0.1998


# ─── Pure-NumPy / SciPy Calibration & Nested-CV Stacking ────────────────────

def _sigmoid(z: np.ndarray) -> np.ndarray:
    zc = np.clip(np.asarray(z, dtype=np.float64), -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-zc))


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_true == 1
    n_pos, n_neg = int(np.sum(pos)), int(np.sum(~pos))
    if n_pos == 0 or n_neg == 0:
        return 0.5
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


def compute_classification_metrics(logits: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    probs = np.clip(_sigmoid(logits), 1e-7, 1.0 - 1e-7)
    preds = (probs >= 0.5).astype(int)
    return {
        "accuracy": float(np.mean(preds == y)),
        "logloss": float(-np.mean(y * np.log(probs) + (1 - y) * np.log(1 - probs))),
        "roc_auc": _roc_auc(y, probs),
    }


def _fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def _nll(temp: float) -> float:
        p = np.clip(_sigmoid(logits / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    return float(minimize_scalar(_nll, bounds=(0.25, 4.0), method="bounded").x)


def _fit_l2_logreg(X: np.ndarray, y: np.ndarray, C: float = 0.5) -> Tuple[np.ndarray, float]:
    n_f = X.shape[1]

    def _obj_grad(params: np.ndarray):
        w, b = params[:n_f], params[n_f]
        p = _sigmoid(X @ w + b)
        p_c = np.clip(p, 1e-12, 1.0 - 1e-12)
        nll = -np.sum(y * np.log(p_c) + (1 - y) * np.log(1 - p_c))
        reg = 0.5 * float(np.dot(w, w)) / C
        err = p - y
        return float(nll + reg), np.concatenate([X.T @ err + w / C, [float(np.sum(err))]])

    res = minimize(
        _obj_grad, np.zeros(n_f + 1, dtype=np.float64), jac=True, method="BFGS", options={"gtol": 1e-8}
    )
    return res.x[:n_f], float(res.x[n_f])


def load_statoil_raw_chips_and_folds(
    train_json_path: Path, cv_folds_path: Path
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple[int, np.ndarray, np.ndarray]]]:
    """Load angle-free raw dual-pol chips (N, 2, 75, 75), labels y, and exact fold_coarse splits."""
    rows = json.loads(train_json_path.read_text(encoding="utf-8"))
    n = len(rows)
    chips = np.empty((n, 2, 75, 75), dtype=np.float32)
    y = np.empty(n, dtype=np.int64)
    for i, r in enumerate(rows):
        chips[i, 0] = np.asarray(r["band_1"], dtype=np.float32).reshape(75, 75)
        chips[i, 1] = np.asarray(r["band_2"], dtype=np.float32).reshape(75, 75)
        y[i] = int(r["is_iceberg"])

    cv_map = json.loads(cv_folds_path.read_text(encoding="utf-8"))
    all_idx = np.arange(n, dtype=int)
    folds = []
    for k_str in sorted(cv_map.keys(), key=int):
        va = np.array(cv_map[k_str], dtype=int)
        tr = np.setdiff1d(all_idx, va)
        folds.append((int(k_str), tr, va))

    return chips, y, all_idx, folds


def evaluate_nested_stack_with_v4(
    v4_oof_logits: np.ndarray,
    y: np.ndarray,
    folds: List[Tuple[int, np.ndarray, np.ndarray]],
    backbone_name: str,
) -> Dict[str, object]:
    """
    Compare frozen 4/6-model `v3` stack baseline vs `v3 + v4_<backbone>` under exact nested CV.
    """
    member_names = []
    cols = []
    for name, fn in V3_OOF_FILES.items():
        p = V3_EVAL_DIR / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing baseline OOF logit file: {p}")
        member_names.append(name)
        cols.append(np.asarray(np.load(p), dtype=np.float64).reshape(-1))

    Z_base = np.column_stack(cols)
    Z_plus = np.column_stack(cols + [np.asarray(v4_oof_logits, dtype=np.float64).reshape(-1)])

    def _run_cv(Z: np.ndarray) -> Tuple[np.ndarray, List[float]]:
        oof_z = np.zeros(len(y), dtype=np.float64)
        fold_w = []
        for _k, tr, va in folds:
            temps = np.array([_fit_temperature(Z[tr, j], y[tr]) for j in range(Z.shape[1])], dtype=np.float64)
            w, b = _fit_l2_logreg(Z[tr] / temps, y[tr], C=0.5)
            oof_z[va] = (Z[va] / temps) @ w + b
            fold_w.append(w)
        mean_w = np.mean(fold_w, axis=0).tolist()
        return oof_z, mean_w

    base_z, _ = _run_cv(Z_base)
    plus_z, plus_w = _run_cv(Z_plus)

    base_metrics = compute_classification_metrics(base_z, y)
    plus_metrics = compute_classification_metrics(plus_z, y)
    delta_ll = plus_metrics["logloss"] - base_metrics["logloss"]
    improves_below_target = (delta_ll < 0.0) and (plus_metrics["logloss"] < BASELINE_LOGLOSS_TARGET)

    print("\n=== Nested-CV Stack Comparison (Strictly Angle-Free fold_coarse) ===")
    print(
        f"Baseline stack ({len(member_names)} native models): "
        f"Acc={base_metrics['accuracy']*100:.2f}% | LogLoss={base_metrics['logloss']:.5f} | AUC={base_metrics['roc_auc']:.5f}"
    )
    print(
        f"+ v4_{backbone_name:<8s} (mean wt={plus_w[-1]:.4f}):  "
        f"Acc={plus_metrics['accuracy']*100:.2f}% | LogLoss={plus_metrics['logloss']:.5f} | AUC={plus_metrics['roc_auc']:.5f}"
    )
    print(
        f"Delta LogLoss={delta_ll:+.5f} | Passes < {BASELINE_LOGLOSS_TARGET:.4f} target: {improves_below_target}"
    )
    return {
        "baseline_metrics": base_metrics,
        "stacked_metrics": plus_metrics,
        "delta_logloss": delta_ll,
        "v4_mean_meta_weight": plus_w[-1],
        "beats_target_0_1998": improves_below_target,
    }


# ─── PyTorch SAR Foundation Model Adaptation (Colab / GPU) ──────────────────

def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torch.utils.data import Dataset, DataLoader
        return torch, nn, F, Dataset, DataLoader
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch (`torch`) is required to run backbone training/probing. "
            "Run on Google Colab / GPU environment or pass `--eval-stack-only` locally."
        ) from exc


def preprocess_for_backbone(
    chips_2ch_db: np.ndarray,
    backbone: str,
    channel_stats: Optional[Tuple[np.ndarray, np.ndarray]] = None,
):
    """
    Transform raw (N, 2, 75, 75) Sentinel-1 dB chips into backbone-native inputs:
      - `saratrx`: [HH_dB, HV_dB, 0.5*(HH+HV)], resized to 224x224, per-channel z-scored on train stats.
      - `croma`  : Clipped dB-space [-50, 35], per-channel train (mean +/- 2*std) scaled to [0, 1]
                   and bilinearly resized to 120x120.
    """
    torch, _, F, _, _ = _require_torch()
    arr = np.asarray(chips_2ch_db, dtype=np.float32)

    if backbone == "saratrx":
        hh = arr[:, 0:1]
        hv = arr[:, 1:2]
        comp3 = np.concatenate([hh, hv, 0.5 * (hh + hv)], axis=1)  # (N, 3, 75, 75)
        if channel_stats is None:
            mean = comp3.mean(axis=(0, 2, 3), keepdims=True)
            std = np.maximum(comp3.std(axis=(0, 2, 3), keepdims=True), 1e-5)
            channel_stats = (mean, std)
        else:
            mean, std = channel_stats
        norm = (comp3 - mean) / std
        t = torch.from_numpy(norm)
        t = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
        return t, channel_stats

    if backbone == "croma":
        # Normalize in dB space (clipped to [-50, 35] dB) so bright +34 dB ships do not collapse
        # iceberg and ocean contrast before official CROMA per-channel mean +/- 2*std scaling.
        db = np.clip(arr, -50.0, 35.0)  # (N, 2, 75, 75)
        if channel_stats is None:
            mean = db.mean(axis=(0, 2, 3), keepdims=True)
            std = np.maximum(db.std(axis=(0, 2, 3), keepdims=True), 1e-6)
            channel_stats = (mean, std)
        else:
            mean, std = channel_stats
        lo = mean - 2.0 * std
        hi = mean + 2.0 * std
        scaled = np.clip((db - lo) / np.maximum(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)
        t = torch.from_numpy(scaled)
        t = F.interpolate(t, size=(120, 120), mode="bilinear", align_corners=False)
        return t, channel_stats

    raise ValueError(f"Unsupported backbone '{backbone}'. Choose 'saratrx' or 'croma'.")


def build_sar_backbone_wrapper(backbone: str, repo_dir: Optional[str], checkpoint_path: str):
    """
    Load open-source `saratrx` (HiViT-Base MAE) or `croma` (Sentinel-1 SAR encoder)
    from cloned research repo + checkpoint path, exposing a clean `(B, D)` feature extractor.
    """
    torch, nn, _, _, _ = _require_torch()

    if repo_dir:
        repo_path = str(Path(repo_dir).resolve())
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.exists():
        hint = (
            "https://github.com/waterdisappear/SARATR-X (or hf.co/waterdisappear/SARATR-X-v2)"
            if backbone == "saratrx"
            else "https://github.com/antofuller/CROMA (`CROMA_base.pt`)"
        )
        raise FileNotFoundError(
            f"Pretrained checkpoint not found at '{ckpt_path}'. Download from {hint} before training."
        )

    if backbone == "saratrx":
        try:
            import models_hivit as sar_models  # SARATR-X HiViT definition
        except ImportError:
            try:
                import models as sar_models
            except ImportError as exc:
                raise ImportError(
                    "Could not import SARATR-X HiViT modules. Pass `--repo-dir /path/to/SARATR-X`."
                ) from exc

        if hasattr(sar_models, "hivit_base"):
            enc = sar_models.hivit_base(img_size=224, num_classes=0)
        else:
            enc = sar_models.__dict__["mae_hivit_base_dec512d8b"]()
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        weights = state.get("model", state.get("state_dict", state))
        enc.load_state_dict(weights, strict=False)

        class _SARATRXFeatureWrapper(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net
                self.embed_dim = getattr(net, "embed_dim", 512)

            def forward_features_pooled(self, x):
                if hasattr(self.net, "forward_features"):
                    feats = self.net.forward_features(x)
                else:
                    feats = self.net.forward_encoder(x, mask_ratio=0.0)[0]
                if feats.ndim == 3:
                    return feats.mean(dim=1)
                return feats

            def last_block_params(self):
                blocks = getattr(self.net, "blocks", None)
                return list(blocks[-1].parameters()) if blocks else []

        return _SARATRXFeatureWrapper(enc)

    if backbone == "croma":
        try:
            from use_croma import PretrainedCROMA
        except ImportError as exc:
            raise ImportError(
                "Could not import CROMA (`PretrainedCROMA`). Pass `--repo-dir /path/to/CROMA`."
            ) from exc

        croma_model = PretrainedCROMA(
            pretrained_path=str(ckpt_path),
            size="base",
            modality="SAR",
            image_resolution=120,
        )

        class _CROMAFeatureWrapper(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net = net
                self.embed_dim = 768

            def forward_features_pooled(self, x):
                out = self.net(SAR_images=x)
                return out["SAR_GAP"]

            def last_block_params(self):
                sar_enc = getattr(self.net, "s1_encoder", getattr(self.net, "SAR_encoder", None))
                if sar_enc is not None and hasattr(sar_enc, "transformer"):
                    layers = getattr(sar_enc.transformer, "layers", [])
                    return list(layers[-1].parameters()) if layers else []
                return []

        return _CROMAFeatureWrapper(croma_model)

    raise ValueError(f"Unsupported backbone '{backbone}'")


def inject_rank8_lora(module, rank: int = 8, alpha: float = 16.0) -> List:
    """
    Pure-PyTorch rank-8 LoRA injection into attention projection Linear layers (`qkv`/`proj`/`to_qkv`)
    without requiring external `peft` dependencies. Freezes base weights cleanly.
    """
    torch, nn, F, _, _ = _require_torch()

    class _LoRALinear(nn.Module):
        def __init__(self, base_linear: nn.Linear):
            super().__init__()
            self.base = base_linear
            self.base.weight.requires_grad_(False)
            setattr(self.base.weight, "_lora_frozen_base", True)
            if self.base.bias is not None:
                self.base.bias.requires_grad_(False)
                setattr(self.base.bias, "_lora_frozen_base", True)
            in_f, out_f = base_linear.in_features, base_linear.out_features
            dev = base_linear.weight.device
            dtype = base_linear.weight.dtype
            self.lora_A = nn.Parameter(
                torch.randn(rank, in_f, device=dev, dtype=dtype) * (1.0 / math.sqrt(rank))
            )
            self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=dev, dtype=dtype))
            self.scaling = alpha / float(rank)

        def forward(self, x):
            base_out = self.base(x)
            lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
            return base_out + lora_out

    for p in module.parameters():
        p.requires_grad_(False)

    lora_params = []
    targets = []
    for name, child in module.named_modules():
        if isinstance(child, nn.Linear) and any(
            tok in name.lower() for tok in ("qkv", "q_proj", "k_proj", "v_proj", "to_q", "to_out", "proj", "out_proj")
        ):
            if min(child.in_features, child.out_features) >= rank * 2:
                targets.append((name, child))

    for full_name, linear in targets:
        parts = full_name.split(".")
        parent = module
        for p in parts[:-1]:
            parent = getattr(parent, p)
        wrapped = _LoRALinear(linear)
        setattr(parent, parts[-1], wrapped)
        lora_params.extend([wrapped.lora_A, wrapped.lora_B])

    return lora_params


def apply_d4_view(x_batch, view_idx: int):
    """Apply deterministic D4 dihedral transform (0..7) on (B, C, H, W) tensor."""
    torch, _, _, _, _ = _require_torch()
    k = view_idx % 4
    v = torch.rot90(x_batch, k=k, dims=(-2, -1))
    if view_idx >= 4:
        v = torch.flip(v, dims=(-1,))
    return v


def run_cv_training(args) -> int:
    chips, y, _all_idx, folds = load_statoil_raw_chips_and_folds(
        Path(args.train_json), Path(args.cv_folds)
    )
    out_path = Path(args.output or (V3_EVAL_DIR / f"oof_v4_{args.backbone}_logits.npy"))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.eval_stack_only:
        if not out_path.exists():
            raise FileNotFoundError(
                f"Expected OOF logits at {out_path} for `--eval-stack-only`. Run training first."
            )
        oof_logits = np.load(out_path)
        m = compute_classification_metrics(oof_logits, y)
        print(f"Loaded {out_path}: Acc={m['accuracy']*100:.2f}%, LogLoss={m['logloss']:.5f}, AUC={m['roc_auc']:.5f}")
        evaluate_nested_stack_with_v4(oof_logits, y, folds, args.backbone)
        return 0

    torch, nn, _, Dataset, DataLoader = _require_torch()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    class _ChipDataset(Dataset):
        def __init__(self, X_t, labels, train: bool = False):
            self.X = X_t
            self.y = torch.from_numpy(labels.astype(np.float32))
            self.train = train

        def __len__(self):
            return len(self.y)

        def __getitem__(self, idx):
            x = self.X[idx]
            if self.train:
                view = int(np.random.randint(0, 8))
                x = apply_d4_view(x.unsqueeze(0), view).squeeze(0)
            return x, self.y[idx]

    probe_oof_logits = np.zeros(len(y), dtype=np.float64)
    lora_oof_logits = np.zeros(len(y), dtype=np.float64)

    for k, tr_idx, va_idx in folds:
        fold_seed = int(args.seed) + int(k)
        np.random.seed(fold_seed)
        torch.manual_seed(fold_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(fold_seed)

        print(f"\n--- Fold {k} ({len(tr_idx)} train / {len(va_idx)} val, backbone={args.backbone}, seed={fold_seed}) ---")
        wrapper = build_sar_backbone_wrapper(args.backbone, args.repo_dir, args.checkpoint).to(device)
        X_tr_t, stats = preprocess_for_backbone(chips[tr_idx], args.backbone, channel_stats=None)
        X_va_t, _ = preprocess_for_backbone(chips[va_idx], args.backbone, channel_stats=stats)

        # Stage A: Frozen SAR Embedding Extraction -> L2 Linear Probe
        wrapper.eval()
        tr_embs, va_embs = [], []
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            for xb, _ in DataLoader(_ChipDataset(X_tr_t, y[tr_idx]), batch_size=args.batch_size, shuffle=False):
                tr_embs.append(wrapper.forward_features_pooled(xb.to(device)).float().cpu().numpy())
            for xb, _ in DataLoader(_ChipDataset(X_va_t, y[va_idx]), batch_size=args.batch_size, shuffle=False):
                va_embs.append(wrapper.forward_features_pooled(xb.to(device)).float().cpu().numpy())

        E_tr = np.vstack(tr_embs).astype(np.float64)
        E_va = np.vstack(va_embs).astype(np.float64)
        e_mean = E_tr.mean(axis=0, keepdims=True)
        e_std = np.maximum(E_tr.std(axis=0, keepdims=True), 1e-6)
        w_p, b_p = _fit_l2_logreg((E_tr - e_mean) / e_std, y[tr_idx], C=0.25)
        probe_oof_logits[va_idx] = ((E_va - e_mean) / e_std) @ w_p + b_p
        pm = compute_classification_metrics(probe_oof_logits[va_idx], y[va_idx])
        print(f"  [Stage A Linear Probe]  Acc={pm['accuracy']*100:.2f}% LogLoss={pm['logloss']:.4f} AUC={pm['roc_auc']:.4f}")

        # Stage B: Rank-8 LoRA + Non-LoRA Last-Block Fine-Tuning with D4 Augmentation & 8-view TTA
        lora_params = inject_rank8_lora(wrapper, rank=8, alpha=16.0)
        lora_ids = {id(p) for p in lora_params}
        last_trainable = []
        for p in wrapper.last_block_params():
            if id(p) in lora_ids or getattr(p, "_lora_frozen_base", False):
                continue
            p.requires_grad_(True)
            last_trainable.append(p)

        head = nn.Linear(E_tr.shape[1], 1).to(device)
        # Fold Stage A probe parameters directly into unstandardized Linear head for exact warm-start
        mean_1d = e_mean.ravel()
        std_1d = e_std.ravel()
        w_eff = (w_p / std_1d).astype(np.float32)
        b_eff = float(b_p - float(np.sum((mean_1d / std_1d) * w_p)))
        with torch.no_grad():
            head.weight.copy_(torch.from_numpy(w_eff).to(device=device, dtype=head.weight.dtype).unsqueeze(0))
            head.bias.fill_(b_eff)

        param_groups = [
            {"params": lora_params, "lr": args.lr},
            {"params": list(head.parameters()), "lr": args.lr * 3.0},
        ]
        if last_trainable:
            param_groups.insert(1, {"params": last_trainable, "lr": args.lr * 0.25})
        opt = torch.optim.AdamW(param_groups, weight_decay=1e-2)

        all_trainable = list(lora_params) + list(last_trainable) + list(head.parameters())
        tr_loader = DataLoader(_ChipDataset(X_tr_t, y[tr_idx], train=True), batch_size=args.batch_size, shuffle=True)
        steps_per_epoch = max(1, len(tr_loader))
        total_steps = max(1, args.epochs * steps_per_epoch)
        warmup_steps = min(total_steps, 2 * steps_per_epoch)
        if warmup_steps < total_steps:
            warmup_sched = torch.optim.lr_scheduler.LinearLR(
                opt, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
            )
            cosine_sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                opt, T_max=total_steps - warmup_steps, eta_min=1e-6
            )
            sched = torch.optim.lr_scheduler.SequentialLR(
                opt, schedulers=[warmup_sched, cosine_sched], milestones=[warmup_steps]
            )
        else:
            sched = torch.optim.lr_scheduler.LinearLR(
                opt, start_factor=0.1, end_factor=1.0, total_iters=total_steps
            )

        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        loss_fn = nn.BCEWithLogitsLoss()

        wrapper.train()
        head.train()
        for _epoch in range(args.epochs):
            for xb, yb in tr_loader:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    feats = wrapper.forward_features_pooled(xb)
                    logits = head(feats).squeeze(-1)
                    loss = loss_fn(logits, yb)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()

        # Validation 8-view D4 TTA logit averaging
        wrapper.eval()
        head.eval()
        fold_val_logits = []
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=use_amp):
            for xb, _ in DataLoader(_ChipDataset(X_va_t, y[va_idx]), batch_size=args.batch_size, shuffle=False):
                xb = xb.to(device)
                view_sum = torch.zeros(xb.shape[0], dtype=torch.float32, device=device)
                for v_idx in range(8):
                    xv = apply_d4_view(xb, v_idx)
                    view_sum += head(wrapper.forward_features_pooled(xv)).squeeze(-1).float()
                fold_val_logits.append((view_sum / 8.0).cpu().numpy())

        lora_oof_logits[va_idx] = np.concatenate(fold_val_logits).astype(np.float64)
        fm = compute_classification_metrics(lora_oof_logits[va_idx], y[va_idx])
        print(f"  [Stage B LoRA-8 + TTA]  Acc={fm['accuracy']*100:.2f}% LogLoss={fm['logloss']:.4f} AUC={fm['roc_auc']:.4f}")

        del wrapper, head, opt, sched
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    probe_summary = compute_classification_metrics(probe_oof_logits, y)
    lora_summary = compute_classification_metrics(lora_oof_logits, y)
    print("\n=== Full fold_coarse Summary ===")
    print(f"Stage A Linear Probe ({args.backbone}): Acc={probe_summary['accuracy']*100:.2f}%, LogLoss={probe_summary['logloss']:.5f}, AUC={probe_summary['roc_auc']:.5f}")
    print(f"Stage B LoRA-8 + TTA ({args.backbone}): Acc={lora_summary['accuracy']*100:.2f}%, LogLoss={lora_summary['logloss']:.5f}, AUC={lora_summary['roc_auc']:.5f}")

    np.save(out_path, lora_oof_logits.astype(np.float32))
    print(f"Saved OOF logits -> {out_path}")
    evaluate_nested_stack_with_v4(lora_oof_logits, y, folds, args.backbone)
    return 0


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Evaluate SARATR-X or CROMA on strictly angle-free fold_coarse with Linear Probe + Rank-8 LoRA."
    )
    p.add_argument("--backbone", choices=["saratrx", "croma"], required=True)
    p.add_argument("--checkpoint", default="", help="Path to SARATR-X or CROMA pretrained PyTorch weights.")
    p.add_argument("--repo-dir", default=None, help="Path to cloned SARATR-X or CROMA repository.")
    p.add_argument("--train-json", default=str(LOCAL_DATA / "train.json"))
    p.add_argument("--cv-folds", default=str(V3_EVAL_DIR / "cv_folds.json"))
    p.add_argument("--output", default=None, help="Output .npy path for OOF logits.")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=42, help="Base random seed for per-fold reproducibility.")
    p.add_argument(
        "--eval-stack-only",
        action="store_true",
        help="Skip GPU training and evaluate saved OOF logits inside the v3 L2 nested-CV stack.",
    )
    return p


if __name__ == "__main__":
    raise SystemExit(run_cv_training(build_argparser().parse_args()))
