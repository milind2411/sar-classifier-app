import { createContext, useContext, useState, useCallback, useEffect } from 'react';
import { useReducedMotion } from 'framer-motion';
import {
  predict,
  angleSweep,
  gradcam,
  explainV3,
  compare,
  checkHealth,
  fetchModels,
  loadSampleChip,
  submitPredictionReview,
  subscribeColdStartRetries,
  setSamplesAvailable,
  isFromCacheResponse,
  COLD_START_MESSAGE,
} from '../api';
import {
  DEFAULT_MODEL,
  DEFAULT_V3_LITE_WEIGHTS,
  DEFAULT_V3_MEMBERS,
  DEFAULT_V3_WEIGHTS,
} from '../data/models';
import { SAMPLE_DATASETS } from '../data/sampleDatasets';

export { SAMPLE_DATASETS };
export const SAMPLES = SAMPLE_DATASETS;

const ChipContext = createContext(null);

export function ChipProvider({ children }) {
  const shouldReduceMotion = useReducedMotion();

  // ── Animation Variants ──
  const containerVariants = {
    hidden: { opacity: shouldReduceMotion ? 1 : 0 },
    show: {
      opacity: 1,
      transition: shouldReduceMotion
        ? {}
        : {
          staggerChildren: 0.08,
          delayChildren: 0.05,
        },
    },
  };

  const itemVariants = {
    hidden: { opacity: shouldReduceMotion ? 1 : 0, y: shouldReduceMotion ? 0 : 12 },
    show: {
      opacity: 1,
      y: 0,
      transition: {
        duration: shouldReduceMotion ? 0 : 0.35,
        ease: 'easeOut',
      },
    },
  };

  // ── State ──
  const [chip, setChip] = useState(null); // { band_1, band_2, inc_angle, label?, name }
  const [result, setResult] = useState(null); // PredictionOutput
  const [selectedModel, setSelectedModel] = useState(DEFAULT_MODEL); // 'v1' | 'v2' | 'v3' | 'v3-lite'
  const [modelsInfo, setModelsInfo] = useState({
    default_model: DEFAULT_MODEL,
    available_models: ['v1', 'v2', 'v3', 'v3-lite'],
    v3: {
      loaded: false,
      uses_inc_angle: false,
      review_threshold: 0.84,
      stack_mode: 'logit_stack_l2',
      members: DEFAULT_V3_MEMBERS,
      weights: DEFAULT_V3_WEIGHTS,
      nested_cv_metrics: null,
    },
    v3_lite: {
      loaded: false,
      uses_inc_angle: false,
      review_threshold: 0.87,
      stack_mode: 'logit_stack_l2',
      members: Object.keys(DEFAULT_V3_LITE_WEIGHTS),
      weights: DEFAULT_V3_LITE_WEIGHTS,
      nested_cv_metrics: null,
    },
  });
  const [modelMode, setModelMode] = useState('resnet'); // 'resnet' | 'xgboost' | 'compare'
  const [compareResult, setCompareResult] = useState(null); // ModelComparisonOutput
  const [sweepData, setSweepData] = useState([]); // AngleSweepPoint[]
  const [gradcamData, setGradcamData] = useState(null); // { heatmap, layer_used }
  const [explainV3Data, setExplainV3Data] = useState(null); // ExplainV3Output

  const [loading, setLoading] = useState(false);
  const [gradcamLoading, setGradcamLoading] = useState(false);
  const [explainV3Loading, setExplainV3Loading] = useState(false);
  const [sweepLoading, setSweepLoading] = useState(false);
  const [compareLoading, setCompareLoading] = useState(false);
  const [fullPipelineLoading, setFullPipelineLoading] = useState(false);
  const [reviewSaving, setReviewSaving] = useState(false);
  const [error, setError] = useState(null);
  const [backendOnline, setBackendOnline] = useState(null);
  const [isColdStart, setIsColdStart] = useState(false);
  const [coldStartRetrying, setColdStartRetrying] = useState(false);
  const [gradcamAvailable, setGradcamAvailable] = useState(true);
  const [gradcamUnavailableReason, setGradcamUnavailableReason] = useState(null);

  const markBackendOnline = useCallback(() => {
    setBackendOnline(true);
    setIsColdStart(false);
    setError((prev) => (prev === COLD_START_MESSAGE ? null : prev));
  }, []);

  useEffect(() => {
    return subscribeColdStartRetries(setColdStartRetrying);
  }, []);

  // Automatically clear any stale cold-start banner whenever health is green and no retry is active
  useEffect(() => {
    if (backendOnline === true && !coldStartRetrying && isColdStart) {
      setIsColdStart(false);
    }
  }, [backendOnline, coldStartRetrying, isColdStart]);

  const applyModelsMetadata = useCallback((data) => {
    if (!data) return;
    setSamplesAvailable(data.samples_available);
    setModelsInfo((prev) => ({
      ...prev,
      ...data,
      v3: { ...prev.v3, ...(data.v3 || {}) },
      v3_lite: { ...prev.v3_lite, ...(data.v3_lite || {}) },
    }));
    const available = Array.isArray(data.available_models) ? data.available_models : null;
    if (data.gradcam_available === false || (available && !available.includes('v1'))) {
      setGradcamAvailable(false);
    } else if (data.gradcam_available === true) {
      setGradcamAvailable(true);
      setGradcamUnavailableReason(null);
    }
    if (available && available.length > 0) {
      setSelectedModel((prev) => {
        if (available.includes(prev)) return prev;
        if (available.includes(DEFAULT_MODEL)) return DEFAULT_MODEL;
        if (data.default_model && available.includes(data.default_model)) return data.default_model;
        return available[0];
      });
    }
  }, []);

  const syncHealthAndModels = useCallback(async (isMountedRef) => {
    try {
      const data = await checkHealth(15_000);
      if (!isMountedRef.current) return false;
      const online = data?.status === 'ok';
      setBackendOnline(online);
      if (online) {
        markBackendOnline();
        setSamplesAvailable(data?.samples_available);
        if (data?.gradcam_available === false) {
          setGradcamAvailable(false);
        } else if (data?.gradcam_available === true) {
          setGradcamAvailable(true);
          setGradcamUnavailableReason(null);
        }
        fetchModels(15_000)
          .then((meta) => {
            if (isMountedRef.current) applyModelsMetadata(meta);
          })
          .catch(() => { });
      }
      return online;
    } catch {
      if (isMountedRef.current) setBackendOnline(false);
      return false;
    }
  }, [applyModelsMetadata]);

  // ── Health check & /api/models discovery on mount ──
  useEffect(() => {
    const isMountedRef = { current: true };
    syncHealthAndModels(isMountedRef);
    return () => {
      isMountedRef.current = false;
    };
  }, [syncHealthAndModels]);

  // ── Auto-retry health check while Render free-tier wakes from cold sleep ──
  useEffect(() => {
    if (backendOnline !== false) return undefined;
    const isMountedRef = { current: true };
    let attempts = 0;
    const interval = setInterval(async () => {
      attempts += 1;
      const ok = await syncHealthAndModels(isMountedRef);
      if (ok || attempts >= 9) {
        clearInterval(interval);
      }
    }, 10_000);
    return () => {
      isMountedRef.current = false;
      clearInterval(interval);
    };
  }, [backendOnline, syncHealthAndModels]);

  // ── Update incidence angle on active chip (used by v1 interactive control) ──
  const updateChipAngle = useCallback((nextAngle) => {
    setChip((prev) => (prev ? { ...prev, inc_angle: nextAngle } : prev));
  }, []);

  // ── Load a chip (from dropzone or sample selector) ──
  const loadChip = useCallback((data) => {
    setChip(data);
    setResult(null);
    setCompareResult(null);
    setSweepData([]);
    setGradcamData(null);
    setExplainV3Data(null);
    setError(null);
  }, []);

  // ── Load a curated benchmark target dataset ──
  const loadSample = useCallback(
    async (sampleId) => {
      setLoading(true);
      setError(null);
      try {
        const data = await loadSampleChip(sampleId);
        loadChip({
          ...data,
          name: data.name || `${sampleId}.json`,
        });
      } catch (err) {
        setError(`Failed to load target sample: ${err.message}`);
      } finally {
        setLoading(false);
      }
    },
    [loadChip],
  );

  // ── Classify ──
  const handleClassify = useCallback(async (modelOverride, options = {}) => {
    if (!chip) return;
    const activeModel = modelOverride || selectedModel;
    setLoading(true);
    setError(null);
    try {
      let responseUsedCache = false;
      if (modelMode === 'compare') {
        const compRes = await compare(chip.band_1, chip.band_2, chip.inc_angle, options);
        responseUsedCache = isFromCacheResponse(compRes);
        setCompareResult(compRes);
        setResult({
          probability_iceberg: compRes.resnet.probability_iceberg,
          predicted_class: compRes.resnet.predicted_class,
          confidence: compRes.resnet.confidence,
          telemetry: compRes.telemetry,
          model_version: 'v1',
          needs_review: null,
          review_threshold: null,
          models: null,
        });
      } else if (modelMode === 'xgboost') {
        const compRes = await compare(chip.band_1, chip.band_2, chip.inc_angle, options);
        responseUsedCache = isFromCacheResponse(compRes);
        setCompareResult(null);
        setResult({
          probability_iceberg: compRes.xgboost.probability_iceberg,
          predicted_class: compRes.xgboost.predicted_class,
          confidence: compRes.xgboost.confidence,
          telemetry: compRes.telemetry,
          model_version: 'xgboost',
          needs_review: null,
          review_threshold: null,
          models: null,
        });
      } else {
        if (activeModel === 'v1' && chip.inc_angle == null) {
          throw new Error('Incidence angle (15°–60°) is required when using ResNet50 Diagnostic (v1).');
        }
        const res = await predict(chip.band_1, chip.band_2, chip.inc_angle, activeModel, options);
        responseUsedCache = isFromCacheResponse(res);
        setResult(res);
        setCompareResult(null);
      }
      if (!responseUsedCache) {
        markBackendOnline();
      }
    } catch (err) {
      const coldErr = Boolean(err?.isColdStart);
      if (coldErr) {
        setBackendOnline(false);
      }
      setIsColdStart(coldErr);
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }, [chip, modelMode, selectedModel, markBackendOnline]);

  // ── Run Dual-Model Comparison directly ──
  const handleRunComparison = useCallback(async (angleOverride = null, options = {}) => {
    if (!chip) return;
    setCompareLoading(true);
    setError(null);
    try {
      const parsedOverride =
        angleOverride != null && angleOverride !== '' && Number.isFinite(Number(angleOverride))
          ? Number(angleOverride)
          : null;
      const diagAngle = parsedOverride ?? chip.inc_angle ?? 39.5;
      const compRes = await compare(chip.band_1, chip.band_2, diagAngle, options);
      setCompareResult(compRes);
      setResult((prev) => prev || {
        probability_iceberg: compRes.resnet.probability_iceberg,
        predicted_class: compRes.resnet.predicted_class,
        confidence: compRes.resnet.confidence,
        telemetry: compRes.telemetry,
        model_version: 'v1',
      });
      if (!isFromCacheResponse(compRes)) {
        markBackendOnline();
      }
    } catch (err) {
      const coldErr = Boolean(err?.isColdStart);
      if (coldErr) setBackendOnline(false);
      setIsColdStart(coldErr);
      setError(`Comparison failed: ${err.message}`);
    } finally {
      setCompareLoading(false);
    }
  }, [chip, markBackendOnline]);

  // ── Grad-CAM ──
  const handleGradcam = useCallback(async () => {
    if (!chip) return;
    setGradcamLoading(true);
    setError(null);
    try {
      const diagAngle = chip.inc_angle ?? 39.5;
      const res = await gradcam(chip.band_1, chip.band_2, diagAngle);
      setGradcamData(res);
      markBackendOnline();
    } catch (err) {
      if (err?.isFeatureUnavailable || err?.status === 503) {
        setGradcamAvailable(false);
        setGradcamUnavailableReason(err.message);
        markBackendOnline();
        return;
      }
      const coldErr = Boolean(err?.isColdStart);
      if (coldErr) setBackendOnline(false);
      setIsColdStart(coldErr);
      setError(`Grad-CAM: ${err.message}`);
    } finally {
      setGradcamLoading(false);
    }
  }, [chip, markBackendOnline]);

  // ── Native v3 Explainability (TreeSHAP + ONNX Eigen-CAM) ──
  const handleExplainV3 = useCallback(async (options = {}) => {
    if (!chip) return;
    setExplainV3Loading(true);
    setError(null);
    try {
      const targetModel = selectedModel === 'v3-lite' ? 'v3-lite' : 'v3';
      const res = await explainV3(chip.band_1, chip.band_2, targetModel, options);
      setExplainV3Data(res);
      if (!isFromCacheResponse(res)) {
        markBackendOnline();
      }
    } catch (err) {
      const coldErr = Boolean(err?.isColdStart);
      if (coldErr) setBackendOnline(false);
      setIsColdStart(coldErr);
      setError(`Native v3 Explainability: ${err.message}`);
    } finally {
      setExplainV3Loading(false);
    }
  }, [chip, selectedModel, markBackendOnline]);

  // ── Analyst HITL Review (Confirm / Override) ──
  const handleReviewPrediction = useCallback(
    async (predictionId, analystLabel, analystNotes = null) => {
      setReviewSaving(true);
      setError(null);
      try {
        let updated = null;
        if (predictionId != null) {
          updated = await submitPredictionReview(predictionId, analystLabel, analystNotes);
        }
        setResult((prev) =>
          prev
            ? {
              ...prev,
              analyst_label: updated?.analyst_label || analystLabel,
              analyst_notes: updated?.analyst_notes ?? analystNotes ?? null,
              reviewed_at: updated?.reviewed_at || new Date().toISOString(),
            }
            : prev,
        );
        return updated;
      } catch (err) {
        setError(`Review submission failed: ${err.message}`);
        return null;
      } finally {
        setReviewSaving(false);
      }
    },
    [],
  );

  // ── Angle sweep ──
  const handleAngleSweep = useCallback(async (options = {}) => {
    if (!chip) return;
    setSweepLoading(true);
    setError(null);
    try {
      const res = await angleSweep(chip.band_1, chip.band_2, null, options);
      setSweepData(res.points);
      if (!isFromCacheResponse(res)) {
        markBackendOnline();
      }
    } catch (err) {
      const coldErr = Boolean(err?.isColdStart);
      if (coldErr) setBackendOnline(false);
      setIsColdStart(coldErr);
      setError(`Angle sweep: ${err.message}`);
    } finally {
      setSweepLoading(false);
    }
  }, [chip, markBackendOnline]);

  // ── Unified Comprehensive Full Analysis Pipeline (strictly sequential for 512 MB hosting) ──
  const handleExecuteFullPipeline = useCallback(async () => {
    if (!chip) return;
    const runLegacyGradcam = gradcamAvailable !== false;
    setFullPipelineLoading(true);
    setError(null);
    try {
      const diagAngle = chip.inc_angle ?? 39.5;
      const explainModel = selectedModel === 'v3-lite' ? 'v3-lite' : 'v3';

      // 1. Primary classification (runs first so v3-lite/v3 stays resident for explain-v3)
      setLoading(true);
      const predRes = await predict(chip.band_1, chip.band_2, chip.inc_angle, selectedModel);
      setResult(predRes);
      setLoading(false);
      markBackendOnline();

      // 2. Native v3 Explainability (reuses loaded ConvNeXt + XGBoost sessions)
      setExplainV3Loading(true);
      const explainV3Res = await explainV3(chip.band_1, chip.band_2, explainModel);
      setExplainV3Data(explainV3Res);
      setExplainV3Loading(false);

      // 3. Incidence angle sweep (backend swaps to v1 ResNet50 sequentially at batch_size=1, then unloads v1)
      setSweepLoading(true);
      const sweepRes = await angleSweep(chip.band_1, chip.band_2);
      setSweepData(sweepRes.points);
      setSweepLoading(false);

      // 4. Compare models (backend runs ResNet50, unloads v1, then runs XGBoost sequentially)
      setCompareLoading(true);
      const compRes = await compare(chip.band_1, chip.band_2, diagAngle);
      setCompareResult(compRes);
      setCompareLoading(false);

      // 5. Optional legacy TensorFlow Grad-CAM (skipped when disabled)
      if (runLegacyGradcam) {
        setGradcamLoading(true);
        try {
          const gradcamRes = await gradcam(chip.band_1, chip.band_2, diagAngle);
          setGradcamData(gradcamRes);
        } catch (gcErr) {
          if (gcErr?.isFeatureUnavailable || gcErr?.status === 503) {
            setGradcamAvailable(false);
            setGradcamUnavailableReason(gcErr.message);
          } else {
            throw gcErr;
          }
        } finally {
          setGradcamLoading(false);
        }
      }

      markBackendOnline();
    } catch (err) {
      const coldErr = Boolean(err?.isColdStart);
      if (coldErr) setBackendOnline(false);
      setIsColdStart(coldErr);
      setError(`Full pipeline execution failed: ${err.message}`);
    } finally {
      setFullPipelineLoading(false);
      setLoading(false);
      setExplainV3Loading(false);
      setSweepLoading(false);
      setCompareLoading(false);
      setGradcamLoading(false);
    }
  }, [chip, selectedModel, gradcamAvailable, markBackendOnline]);

  // ── Export Classification Report ──
  const handleExportReport = useCallback(() => {
    if (!result || !chip) return;

    const timestamp = new Date().toISOString();
    const isIceberg = result.predicted_class === 'iceberg';
    const confidencePct = (result.confidence * 100).toFixed(2);
    const probIcebergPct = (result.probability_iceberg * 100).toFixed(2);
    const trueLabelStr = chip.label == null ? 'Unknown' : chip.label === 1 ? 'Iceberg (Class 1)' : 'Ship (Class 0)';
    const matchStatus = chip.label == null ? 'N/A' : (chip.label === 1 && isIceberg) || (chip.label === 0 && !isIceberg) ? 'Match' : 'Discrepancy';

    // Angle sensitivity summary
    let angleStabilityStr = 'Not Evaluated (Run Angle Sweep first)';
    if (sweepData && sweepData.length > 1) {
      let crossover = null;
      let minP = 1.0, maxP = 0.0;
      for (let i = 0; i < sweepData.length; i++) {
        const p = sweepData[i].probability_iceberg;
        if (p < minP) minP = p;
        if (p > maxP) maxP = p;
        if (i < sweepData.length - 1) {
          const pNext = sweepData[i + 1].probability_iceberg;
          if ((p - 0.5) * (pNext - 0.5) <= 0 && p !== pNext) {
            const t = (0.5 - p) / (pNext - p);
            const a = sweepData[i].angle + t * (sweepData[i + 1].angle - sweepData[i].angle);
            crossover = a.toFixed(1);
          }
        }
      }
      if (crossover) {
        angleStabilityStr = `Boundary crossover at ${crossover}° across incidence angle sweep`;
      } else if (maxP < 0.5) {
        angleStabilityStr = `Consistent Ship classification across all pass angles (30.0°–46.0°)`;
      } else {
        angleStabilityStr = `Consistent Iceberg classification across all pass angles (30.0°–46.0°)`;
      }
    }

    // Grad-CAM summary
    let gradcamSummaryStr = 'Not Computed (Run Grad-CAM first)';
    if (gradcamData) {
      let maxVal = 0;
      for (let r of gradcamData.heatmap) {
        for (let v of r) if (v > maxVal) maxVal = v;
      }
      gradcamSummaryStr = `Target Layer: ${gradcamData.layer_used || 'conv3_block4_3_conv'} | Peak Spatial Attention: ${(maxVal * 100).toFixed(1)}%`;
    }

    const telemetry = result?.telemetry || compareResult?.telemetry;
    let telemetrySummaryStr = '';
    if (telemetry) {
      telemetrySummaryStr = `
--------------------------------------------------------------------------------
5. RADAR SENSOR QUALITY & TARGET-TO-CLUTTER RATIO (SNR)
--------------------------------------------------------------------------------
* Target-to-Clutter (SNR): ${telemetry.target_to_clutter_ratio_db >= 0 ? '+' : ''}${telemetry.target_to_clutter_ratio_db.toFixed(1)} dB (${telemetry.target_contrast_assessment})
* Speckle Suppression   : ${telemetry.speckle_reduction_pct.toFixed(1)}% (via Adaptive Lee filtering)
* Filtered ENL           : ${telemetry.enl_filtered.toFixed(2)} looks (Equivalent Number of Looks)
* Cross-Pol Delta (HH-HV): ${telemetry.cross_pol_delta_db >= 0 ? '+' : ''}${telemetry.cross_pol_delta_db.toFixed(1)} dB
* Dynamic Range          : ${telemetry.dynamic_range_db.toFixed(1)} dB
`;
    }

    let compareSummaryStr = '';
    if (compareResult) {
      compareSummaryStr = `
--------------------------------------------------------------------------------
6. MODEL COMPARISON BENCHMARK (RESNET50 vs GLCM+XGBOOST)
--------------------------------------------------------------------------------
* ResNet50 Verdict    : ${compareResult.resnet.predicted_class.toUpperCase()} (${(compareResult.resnet.confidence * 100).toFixed(1)}% conf, ${compareResult.resnet.latency_ms.toFixed(1)}ms)
* XGBoost Verdict     : ${compareResult.xgboost.predicted_class.toUpperCase()} (${(compareResult.xgboost.confidence * 100).toFixed(1)}% conf, ${compareResult.xgboost.latency_ms.toFixed(1)}ms)
* Model Agreement     : ${compareResult.consensus.agreement ? 'MODELS AGREE' : 'MODELS DISAGREE'} (${compareResult.consensus.consensus_class})
* Confidence Delta    : ${(compareResult.consensus.confidence_delta * 100).toFixed(1)}%
* Lead Predictor      : ${compareResult.consensus.lead_model}
* Key GLCM Textures   :
  - HH Contrast (d=1)    : ${compareResult.texture_highlights.hh_contrast}
  - HH Homogeneity (d=1) : ${compareResult.texture_highlights.hh_homogeneity}
  - HH Skewness          : ${compareResult.texture_highlights.hh_skewness}
  - HV Contrast (d=1)    : ${compareResult.texture_highlights.hv_contrast}
  - HV Homogeneity (d=1) : ${compareResult.texture_highlights.hv_homogeneity}
  - Polarimetric Ratio Skewness : ${compareResult.texture_highlights.diff_skewness}
`;
    }

    const reportContent = `================================================================================
SAR-VISION S1-ATR TARGET CLASSIFICATION REPORT
Sentinel-1 Synthetic Aperture Radar Automated Target Recognition
================================================================================
Report Generated : ${timestamp}
Target Asset ID  : ${chip.name || 'Custom Chip'}
Sensor Platform  : Sentinel-1 C-Band SAR (Dual Polarization: HH + HV)
Processing Model : ${(() => { const mv = result?.model_version || selectedModel; if (mv === 'v3') return 'Angle-Free Hybrid Ensemble (v3: 6 Models + Logistic Stacking)'; if (mv === 'v3-lite') return 'Angle-Free Native Stack (v3-lite: 4 Models + Logistic Stacking)'; if (mv === 'v2') return 'Image-Only Ensemble Model (v2: EfficientNetV2-S + Small CNN)'; return 'Dual-Branch ResNet50 Fusion Model (v1)'; })()}
Serving Pipeline : High-Speed Automated CPU Execution
--------------------------------------------------------------------------------
1. TARGET CLASSIFICATION SUMMARY
--------------------------------------------------------------------------------
* Predicted Class   : ${isIceberg ? 'Iceberg' : 'Ship'}
* Model Version     : ${result?.model_version || selectedModel || 'v3'}
* Human Review State: ${result?.needs_review ? `NEEDS HUMAN REVIEW (Confidence ${confidencePct}% below threshold ${result.review_threshold ?? 0.84})` : result?.needs_review === false ? `Accepted (Confidence >= ${result.review_threshold ?? 0.84})` : 'N/A (v1)'}
* Model Confidence  : ${confidencePct}%
* P(Iceberg) Scalar : ${probIcebergPct}%
* Ground Truth Label: ${trueLabelStr}
* Label Agreement   : ${matchStatus}
* Satellite Angle   : ${chip.inc_angle?.toFixed(1) ?? 'N/A'}° (${(result?.model_version || selectedModel) === 'v1' ? 'Incidence angle relative to surface normal' : `Ignored by ${result?.model_version || selectedModel} model`})${result?.models ? `

--------------------------------------------------------------------------------
1B. ENSEMBLE MODEL VOTES (${result?.model_version || selectedModel})
--------------------------------------------------------------------------------
${Object.entries(result.models).map(([name, m]) => `* ${name.padEnd(18)}: P(Iceberg) = ${(m?.probability_iceberg * 100).toFixed(1)}% (Raw TTA: ${(m?.raw_tta_probability * 100).toFixed(1)}%, Spread: ${m?.orientation_spread?.toFixed(3) ?? 'N/A'})`).join('\n')}` : ''}

--------------------------------------------------------------------------------
2. INCIDENCE ANGLE SENSITIVITY SWEEP
--------------------------------------------------------------------------------
* Angle Stability   : ${angleStabilityStr}
* Sweep Range       : 30.0° to 46.0°
* Decision Threshold: 50.0%

--------------------------------------------------------------------------------
3. GRAD-CAM SPATIAL ATTRIBUTION
--------------------------------------------------------------------------------
* Grad-CAM Status   : ${gradcamSummaryStr}
* Physical Context  : ${isIceberg
        ? 'Distributed volumetric scattering and irregular boundary attenuation characteristic of sea ice.'
        : 'Concentrated double-bounce corner reflection from metallic vessel superstructure and vertical bulkheads.'
      }

--------------------------------------------------------------------------------
4. ANALYSIS NOTES
--------------------------------------------------------------------------------
${isIceberg
        ? 'Classification indicates glacial ice target profile. Cross-referencing with optical imagery or nautical charts recommended.'
        : 'Classification indicates surface vessel target profile.'
      }${telemetrySummaryStr}${compareSummaryStr}
================================================================================
END OF REPORT — SAR-VISION ATR ANALYSIS
================================================================================
`;

    const blob = new Blob([reportContent], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `SAR_Classification_Report_${(chip.name || 'target').replace(/\.[^/.]+$/, '')}_${Date.now()}.txt`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }, [chip, result, sweepData, gradcamData, compareResult]);

  const value = {
    chip,
    setChip,
    updateChipAngle,
    loadChip,
    loadSample,
    sampleDatasets: SAMPLE_DATASETS,
    result,
    setResult,
    selectedModel,
    setSelectedModel,
    modelsInfo,
    modelMode,
    setModelMode,
    compareResult,
    setCompareResult,
    sweepData,
    setSweepData,
    gradcamData,
    setGradcamData,
    explainV3Data,
    setExplainV3Data,
    loading,
    setLoading,
    gradcamLoading,
    explainV3Loading,
    sweepLoading,
    compareLoading,
    fullPipelineLoading,
    reviewSaving,
    error,
    setError,
    backendOnline,
    isColdStart,
    coldStartRetrying,
    gradcamAvailable,
    gradcamUnavailableReason,
    handleClassify,
    handleRunComparison,
    handleGradcam,
    handleExplainV3,
    handleReviewPrediction,
    handleAngleSweep,
    handleExecuteFullPipeline,
    handleExportReport,
    containerVariants,
    itemVariants,
    shouldReduceMotion,
  };

  return <ChipContext.Provider value={value}>{children}</ChipContext.Provider>;
}

export function useChip() {
  const context = useContext(ChipContext);
  if (!context) {
    throw new Error('useChip must be used within a ChipProvider');
  }
  return context;
}
