/**
 * Shared model version metadata and Level-1 ensemble vote display helpers.
 * Single source of truth for v1, v2, v3, and v3-lite selectors, badges, reports, and history labels.
 */

export const DEFAULT_MODEL = 'v3-lite';

export const DEFAULT_V3_WEIGHTS = {
  convnext_tiny: 0.467994,
  xgb_angle_free: 0.275491,
  v2_effv2s_lee: 0.164207,
  small_cnn_raw: 0.120762,
  densenet121_crop45: 0.103434,
  v2_small_cnn_lee: 0.032987,
};

export const DEFAULT_V3_LITE_WEIGHTS = {
  convnext_tiny: 0.526307,
  xgb_angle_free: 0.313442,
  small_cnn_raw: 0.187063,
  densenet121_crop45: 0.138097,
};

export const DEFAULT_V3_MEMBERS = Object.keys(DEFAULT_V3_WEIGHTS);

export const MODEL_META = {
  v1: {
    id: 'v1',
    shortLabel: 'v1',
    pillLabel: 'v1 ResNet50',
    badgeLabel: 'ResNet50 (v1)',
    title: 'ResNet50 Diagnostic (v1)',
    fullName: 'Dual-Branch ResNet50 Fusion Model (v1)',
    archSummary: 'Dual-branch ResNet50 + incidence angle branch (diagnostic baseline)',
    usesIncAngle: true,
    hasEnsembleVotes: false,
    hasSelectiveReview: false,
    defaultReviewThreshold: null,
    evalNotice: 'Evaluating ResNet50 neural branch and GLCM textures',
    speedNotice: '',
    selectorTitle: 'ResNet50 Diagnostic (v1): Legacy dual-branch fusion model using SAR image + incidence angle',
  },
  v2: {
    id: 'v2',
    shortLabel: 'v2',
    pillLabel: 'v2 Lee Ensemble',
    badgeLabel: 'Lee Ensemble (v2)',
    title: 'Lee Ensemble (v2)',
    fullName: 'Image-Only Lee Ensemble (v2: EfficientNetV2-S + Small CNN)',
    archSummary: 'EfficientNetV2-S + Small CNN with 7x7 Lee filtering & 8-view TTA',
    usesIncAngle: false,
    hasEnsembleVotes: true,
    hasSelectiveReview: true,
    defaultReviewThreshold: 0.825,
    evalNotice: 'Evaluating v2 Lee ensemble (EfficientNetV2-S and Small CNN with 8-view TTA)',
    speedNotice: 'v2 mode applies 7x7 Lee speckle filtering and 8-view TTA (~0.25s per chip on CPU).',
    selectorTitle: 'Lee Ensemble (v2): Angle-free EfficientNetV2-S + Small CNN (7x7 Lee, TTA, selective review)',
  },
  'v3-lite': {
    id: 'v3-lite',
    shortLabel: 'v3-lite',
    pillLabel: 'v3-lite Fast 4-Model',
    badgeLabel: 'Fast 4-Model Stack (v3-lite)',
    title: 'v3-lite (Fast 4-Model)',
    fullName: 'Angle-Free Native 4-Model Stack (v3-lite)',
    archSummary: '4-model native stack: ConvNeXt-Tiny, DenseNet121, Small CNN Raw & angle-free XGBoost',
    usesIncAngle: false,
    hasEnsembleVotes: true,
    hasSelectiveReview: true,
    defaultReviewThreshold: 0.87,
    evalNotice: 'Evaluating v3-lite native 4-model stack (skipping legacy v2 Lee branches for lower RAM & faster pass)',
    speedNotice: 'v3-lite skips 7x7 Lee filtering and v2 branches (91.83% nested-CV accuracy, 97.29% selective @ 82.9% coverage).',
    selectorTitle: 'v3-lite (Fast 4-Model): Native 4-model angle-free stack without v2 Lee dependencies (91.83% CV accuracy)',
  },
  v3: {
    id: 'v3',
    shortLabel: 'v3',
    pillLabel: 'v3 Hybrid Stack',
    badgeLabel: 'Hybrid 6-Model Stack (v3)',
    title: 'Hybrid 6-Model Stack (v3)',
    fullName: 'Angle-Free Hybrid 6-Model Stack (v3)',
    archSummary: '6-model stack: ConvNeXt-Tiny, DenseNet121, Small CNN Raw, angle-free XGBoost, v2 EffNetV2-S & Small CNN',
    usesIncAngle: false,
    hasEnsembleVotes: true,
    hasSelectiveReview: true,
    defaultReviewThreshold: 0.84,
    evalNotice: 'Evaluating v3 6-model hybrid ensemble in parallel (raw/Lee CNNs + XGBoost with 8-view TTA)',
    speedNotice: 'v3 mode executes the 6-model hybrid ensemble in parallel (~0.75s per chip on CPU) and ignores incidence angle.',
    selectorTitle: 'Hybrid 6-Model Stack (v3): Angle-free 6-model stack (91.58% CV accuracy, 96.81% selective @ 83.9% coverage)',
  },
};

export const MODEL_OPTIONS = [MODEL_META['v3-lite'], MODEL_META.v3, MODEL_META.v2, MODEL_META.v1];

/**
 * Verified strictly angle-free 5-fold `fold_coarse` nested-CV benchmarks (N = 1,604).
 * Production serving runs v3 and v3-lite on CPU ONNX Runtime; v4 (CROMA) is an
 * offline GPU-tier research benchmark reproduced via scripts/train_v4_sar_fm_colab.py.
 */
export const NESTED_CV_BENCHMARKS = [
  {
    id: 'v3',
    label: 'Hybrid 6-Model Stack (v3)',
    tier: 'Live ONNX (Default)',
    isOfflineBenchmark: false,
    isHighlighted: false,
    accuracyPct: 91.58,
    logloss: 0.20245,
    rocAuc: 0.97546,
    deltaLogloss: null,
    notes: '4 native models + 2 v2 Lee CNNs; 0.84 selective gate',
  },
  {
    id: 'v3-lite',
    label: 'Fast 4-Model Stack (v3-lite)',
    tier: 'Live ONNX',
    isOfflineBenchmark: false,
    isHighlighted: false,
    accuracyPct: 91.83,
    logloss: 0.19976,
    rocAuc: 0.97637,
    deltaLogloss: null,
    notes: '4 native models (skipping v2 Lee branches); baseline for v4',
  },
  {
    id: 'croma-stage-a',
    label: 'CROMA Stage A (Frozen Linear Probe)',
    tier: 'Offline GPU Benchmark',
    isOfflineBenchmark: true,
    isHighlighted: false,
    accuracyPct: 85.16,
    logloss: 0.34854,
    rocAuc: 0.93043,
    deltaLogloss: null,
    notes: 'Frozen Sentinel-1 SSL embeddings + L2 logistic probe',
  },
  {
    id: 'croma-stage-b',
    label: 'CROMA Stage B (Rank-8 LoRA + 8-view D4 TTA)',
    tier: 'Offline GPU Benchmark',
    isOfflineBenchmark: true,
    isHighlighted: false,
    accuracyPct: 89.59,
    logloss: 0.34209,
    rocAuc: 0.96052,
    deltaLogloss: null,
    notes: 'Rank-8 LoRA adapters + partial last-block fine-tuning',
  },
  {
    id: 'v4-croma',
    label: 'v4 (v3-lite + CROMA, GPU benchmark)',
    tier: 'Offline GPU Benchmark',
    isOfflineBenchmark: true,
    isHighlighted: true,
    accuracyPct: 92.14,
    logloss: 0.18899,
    rocAuc: 0.97833,
    deltaLogloss: -0.01077,
    notes: 'Nested CV mean CROMA meta-weight 0.3906; clears < 0.1998 target',
  },
];

export const VOTE_MODEL_META = {
  small_cnn_raw: { label: 'Small CNN (Raw dB)', shortLabel: 'CNN Raw', subtitle: 'Unfiltered dB' },
  convnext_tiny: { label: 'ConvNeXt-Tiny', shortLabel: 'ConvNeXt-T', subtitle: 'Unfiltered dB' },
  densenet121_crop45: { label: 'DenseNet-121', shortLabel: 'DenseNet121', subtitle: '45x45 Crop' },
  xgb_angle_free: { label: 'XGBoost (58-Feat)', shortLabel: 'XGBoost', subtitle: 'Angle-Free GBDT' },
  v2_effv2s_lee: { label: 'v2 EfficientNetV2-S', shortLabel: 'v2 EffNetV2-S', subtitle: '7x7 Lee' },
  v2_small_cnn_lee: { label: 'v2 Small CNN', shortLabel: 'v2 Small CNN', subtitle: '7x7 Lee' },
  effv2s: { label: 'EfficientNetV2-S', shortLabel: 'EffNetV2-S', subtitle: '7x7 Lee' },
  small_cnn: { label: 'Small CNN', shortLabel: 'Small CNN', subtitle: '7x7 Lee' },
};

export function normalizeModelVersion(version) {
  if (!version) return 'v1';
  const v = String(version).toLowerCase();
  if (v === 'v3-lite' || v === 'v3_lite' || v === 'ensemble_v3_lite') return 'v3-lite';
  if (v === 'v3' || v === 'ensemble_v3') return 'v3';
  if (v === 'v2' || v === 'ensemble_v2') return 'v2';
  if (v === 'v1' || v === 'resnet50') return 'v1';
  return version;
}

export function getModelMeta(version, fallback = DEFAULT_MODEL) {
  const norm = version ? normalizeModelVersion(version) : fallback;
  return MODEL_META[norm] || MODEL_META[fallback] || MODEL_META[DEFAULT_MODEL];
}

export function isEnsembleVersion(version) {
  return getModelMeta(version, 'v1').hasEnsembleVotes;
}

export function formatModelBadge(modelUsed) {
  if (!modelUsed) return MODEL_META.v1.badgeLabel;
  const norm = normalizeModelVersion(modelUsed);
  return MODEL_META[norm]?.badgeLabel || modelUsed;
}

export function getVoteModelMeta(key) {
  return VOTE_MODEL_META[key] || { label: key, shortLabel: key, subtitle: '' };
}

export function getReviewThreshold(result, activeModel = DEFAULT_MODEL) {
  if (result?.review_threshold != null) return result.review_threshold;
  const meta = getModelMeta(result?.model_version || activeModel);
  return meta.defaultReviewThreshold ?? 0.87;
}
