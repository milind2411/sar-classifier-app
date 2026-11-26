/**
 * Shared model version metadata and Level-1 ensemble vote display helpers.
 * Single source of truth for v1, v2, and v3 selectors, badges, reports, and history labels.
 */

export const DEFAULT_MODEL = 'v3';

export const MODEL_META = {
  v1: {
    id: 'v1',
    shortLabel: 'v1',
    pillLabel: 'v1 ResNet50',
    badgeLabel: 'ResNet50 (v1)',
    title: 'ResNet50 (v1)',
    fullName: 'Dual-Branch ResNet50 Fusion Model (v1)',
    archSummary: 'Dual-branch ResNet50 + incidence angle branch (legacy)',
    usesIncAngle: true,
    hasEnsembleVotes: false,
    hasSelectiveReview: false,
    defaultReviewThreshold: null,
    evalNotice: 'Evaluating ResNet50 neural branch and GLCM textures',
    speedNotice: '',
    selectorTitle: 'ResNet50 (v1): Legacy dual-branch fusion model using SAR image + incidence angle',
  },
  v2: {
    id: 'v2',
    shortLabel: 'v2',
    pillLabel: 'v2 Ensemble',
    badgeLabel: 'Ensemble (v2)',
    title: 'Ensemble (v2)',
    fullName: 'Image-Only Ensemble Model (v2: EfficientNetV2-S + Small CNN)',
    archSummary: 'EfficientNetV2-S + Small CNN with 7x7 Lee filtering & 8-view TTA',
    usesIncAngle: false,
    hasEnsembleVotes: true,
    hasSelectiveReview: true,
    defaultReviewThreshold: 0.825,
    evalNotice: 'Evaluating v2 ensemble (EfficientNetV2-S and Small CNN with 8-view TTA)',
    speedNotice: 'v2 mode applies 7x7 Lee speckle filtering and 8-view TTA (~5-7x slower per chip than v1).',
    selectorTitle: 'Ensemble (v2): Image-only EfficientNetV2-S + Small CNN (7x7 Lee, TTA, selective review)',
  },
  v3: {
    id: 'v3',
    shortLabel: 'v3',
    pillLabel: 'v3 Ensemble',
    badgeLabel: 'Ensemble (v3)',
    title: 'Ensemble (v3)',
    fullName: 'Angle-Free Hybrid Ensemble (v3: 6 Models + Logistic Stacking)',
    archSummary: '6-model stack (ConvNeXt-Tiny, DenseNet121, Small CNN Raw, angle-free XGBoost, v2 EffNetV2-S & Small CNN)',
    usesIncAngle: false,
    hasEnsembleVotes: true,
    hasSelectiveReview: true,
    defaultReviewThreshold: 0.84,
    evalNotice: 'Evaluating v3 6-model hybrid ensemble (raw/Lee CNNs + XGBoost with 8-view TTA)',
    speedNotice: 'v3 mode runs 6-model 8-view TTA (~1.5s per chip on CPU) and ignores incidence angle.',
    selectorTitle: 'Ensemble (v3): Angle-free 6-model hybrid stack (91.58% CV accuracy, 96.81% selective @ 83.9% coverage)',
  },
};

export const MODEL_OPTIONS = [MODEL_META.v1, MODEL_META.v2, MODEL_META.v3];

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
  return meta.defaultReviewThreshold ?? 0.84;
}
