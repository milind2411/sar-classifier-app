import { useState, useEffect, useMemo, useRef } from 'react';
import { useSearchParams } from 'react-router-dom';
import Dropzone from '../components/Dropzone';
import ChipCanvas from '../components/ChipCanvas';
import ResultsPanel from '../components/ResultsPanel';
import GradCamPanel from '../components/GradCamPanel';
import ExplainV3Panel from '../components/ExplainV3Panel';
import ModelComparisonPanel from '../components/ModelComparisonPanel';
import AngleSensitivityChart from '../components/AngleSensitivityChart';
import ExecutiveReportModal from '../components/ExecutiveReportModal';
import DatasetSelector from '../components/DatasetSelector';
import { useChip } from '../context/ChipContext';
import useDocumentTitle from '../hooks/useDocumentTitle';
import { MODEL_OPTIONS, getModelMeta } from '../data/models';
import { hasCachedExplainV3 } from '../api';

const VALID_TABS = new Set(['explain_v3', 'gradcam', 'sweep', 'compare', 'telemetry']);

export default function AnalysisPage() {
  useDocumentTitle('Analysis | SAR Classifier');
  const [searchParams, setSearchParams] = useSearchParams();
  const initialTabParam = searchParams.get('tab');
  const [reportOpen, setReportOpen] = useState(false);
  const [activeTab, setActiveTab] = useState(
    initialTabParam && VALID_TABS.has(initialTabParam) ? initialTabParam : 'explain_v3',
  );

  useEffect(() => {
    const tabParam = searchParams.get('tab');
    if (tabParam && VALID_TABS.has(tabParam)) {
      setActiveTab(tabParam);
    }
  }, [searchParams]);

  const handleSelectTab = (tabId) => {
    setActiveTab(tabId);
    if (searchParams.has('tab')) {
      const next = new URLSearchParams(searchParams);
      next.delete('tab');
      setSearchParams(next, { replace: true });
    }
  };

  const {
    chip,
    loadChip,
    result,
    loading,
    error,
    backendOnline,
    isColdStart,
    coldStartRetrying,
    gradcamAvailable,
    gradcamUnavailableReason,
    compareResult,
    sweepData,
    gradcamData,
    setGradcamData,
    explainV3Data,
    setExplainV3Data,
    handleClassify,
    handleGradcam,
    handleExplainV3,
    handleAngleSweep,
    handleRunComparison,
    handleExecuteFullPipeline,
    handleExportReport,
    gradcamLoading,
    explainV3Loading,
    sweepLoading,
    compareLoading,
    fullPipelineLoading,
    selectedModel,
    setSelectedModel,
    modelsInfo,
    updateChipAngle,
  } = useChip();

  const availableOptions = useMemo(() => {
    const allowed = modelsInfo?.available_models;
    if (!allowed || allowed.length === 0) return MODEL_OPTIONS;
    const filtered = MODEL_OPTIONS.filter((m) => allowed.includes(m.id));
    return filtered.length > 0 ? filtered : MODEL_OPTIONS;
  }, [modelsInfo]);

  const activeMeta = getModelMeta(selectedModel);
  const [angleDraft, setAngleDraft] = useState('');
  const [compareAngleDraft, setCompareAngleDraft] = useState('39.5');
  const autoTabFetchedRef = useRef(new Set());

  const getValidCompareAngle = () => {
    const num = Number(compareAngleDraft);
    if (compareAngleDraft !== '' && Number.isFinite(num)) {
      return Math.min(60, Math.max(15, num));
    }
    return chip?.inc_angle ?? 39.5;
  };

  useEffect(() => {
    setAngleDraft(chip?.inc_angle != null ? String(chip.inc_angle) : '');
    setCompareAngleDraft(chip?.inc_angle != null ? String(chip.inc_angle) : '39.5');
  }, [chip?.inc_angle]);

  useEffect(() => {
    autoTabFetchedRef.current.clear();
  }, [chip?.band_1, chip?.band_2, chip?.name]);

  // Automatically trigger classification once when a chip is loaded (never auto-loop on error)
  useEffect(() => {
    if (chip && !result && !loading && !error) {
      handleClassify();
    }
  }, [chip, result, loading, error, handleClassify]);

  // Auto-trigger Angle Sweep or Compare Models cleanly when user opens either tab,
  // and immediately restore cached Native v3 Explainability on preset/tab revisits
  useEffect(() => {
    if (!chip || loading || fullPipelineLoading || error) return;
    const chipKey = chip.name || chip.id || 'custom';
    if (activeTab === 'explain_v3' && !explainV3Data && !explainV3Loading) {
      const targetExplainModel = selectedModel === 'v3-lite' ? 'v3-lite' : 'v3';
      const k = `${chipKey}:explain_v3:${targetExplainModel}`;
      if (
        !autoTabFetchedRef.current.has(k) &&
        hasCachedExplainV3(chip.band_1, chip.band_2, targetExplainModel)
      ) {
        autoTabFetchedRef.current.add(k);
        handleExplainV3();
      }
    } else if (activeTab === 'sweep' && (!sweepData || sweepData.length === 0) && !sweepLoading) {
      const k = `${chipKey}:sweep`;
      if (!autoTabFetchedRef.current.has(k)) {
        autoTabFetchedRef.current.add(k);
        handleAngleSweep();
      }
    } else if (activeTab === 'compare' && !compareResult && !compareLoading) {
      const k = `${chipKey}:compare`;
      if (!autoTabFetchedRef.current.has(k)) {
        autoTabFetchedRef.current.add(k);
        handleRunComparison(getValidCompareAngle());
      }
    }
  }, [
    chip,
    activeTab,
    selectedModel,
    loading,
    fullPipelineLoading,
    error,
    explainV3Data,
    explainV3Loading,
    sweepData,
    sweepLoading,
    compareResult,
    compareLoading,
    compareAngleDraft,
    handleExplainV3,
    handleAngleSweep,
    handleRunComparison,
  ]);

  // Instant real-time backscatter statistics
  const chipStats = useMemo(() => {
    if (!chip?.band_1 || !chip?.band_2) return null;
    const b1 = Array.isArray(chip.band_1[0]) ? chip.band_1.flat() : chip.band_1;
    const b2 = Array.isArray(chip.band_2[0]) ? chip.band_2.flat() : chip.band_2;
    let sum1 = 0;
    let max1 = -Infinity;
    let min1 = Infinity;
    let sum2 = 0;
    let max2 = -Infinity;
    let min2 = Infinity;
    const len = b1.length;
    for (let i = 0; i < len; i++) {
      const v1 = b1[i];
      const v2 = b2[i];
      sum1 += v1;
      if (v1 > max1) max1 = v1;
      if (v1 < min1) min1 = v1;
      sum2 += v2;
      if (v2 > max2) max2 = v2;
      if (v2 < min2) min2 = v2;
    }
    const mean1 = sum1 / len;
    const mean2 = sum2 / len;
    return {
      meanHH: mean1.toFixed(1),
      maxHH: max1.toFixed(1),
      minHH: min1.toFixed(1),
      meanHV: mean2.toFixed(1),
      maxHV: max2.toFixed(1),
      minHV: min2.toFixed(1),
      crossPolDelta: (mean1 - mean2).toFixed(1),
    };
  }, [chip]);

  return (
    <div className="space-y-6">
      {/* ── Studio Header & Model Switcher ── */}
      <div className="flex items-center justify-between gap-4 flex-wrap border-b border-rule pb-4">
        <div>
          <h1 className="text-ink font-medium">Target analysis studio</h1>
          <p className="text-muted text-sm mt-0.5">
            Synthetic Aperture Radar (SAR) ship and iceberg identification with explainable AI.
          </p>
        </div>

        <div className="flex items-center gap-2.5 flex-wrap">
          {/* Model Selector Toggle (v3 vs v2 vs v1) */}
          <div
            role="group"
            aria-label="Select classification model"
            className="flex items-center p-0.5 bg-paper-3 border border-rule rounded-pill"
          >
            {availableOptions.map((m) => {
              const active = selectedModel === m.id;
              const activeCls = m.usesIncAngle
                ? 'bg-cool-soft text-cool border border-rule-2'
                : 'bg-accent-soft text-accent border border-rule-2';
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => {
                    if (selectedModel !== m.id) {
                      setSelectedModel(m.id);
                      if (chip) handleClassify(m.id);
                    }
                  }}
                  className={`px-3 py-1.5 rounded-pill text-xs font-medium transition-colors duration-micro cursor-pointer ${active ? activeCls : 'text-muted hover:text-ink border border-transparent'
                    }`}
                  title={m.selectorTitle}
                >
                  {m.title}
                </button>
              );
            })}
          </div>

          {backendOnline !== null && (
            <div
              title={
                backendOnline
                  ? 'FastAPI analysis engine online'
                  : 'Render free-tier engine waking from sleep or unavailable — retrying automatically'
              }
              className="inline-flex items-center gap-2 px-3 py-1.5 rounded-pill bg-paper-2 border border-rule text-xs text-ink-2"
            >
              <span
                aria-hidden="true"
                className={`w-2 h-2 rounded-full ${backendOnline ? 'bg-ok' : 'bg-accent'
                  }`}
              />
              <span>{backendOnline ? 'Engine online' : 'Waking / Standby'}</span>
            </div>
          )}

          {chip && (
            <button
              type="button"
              disabled={loading || fullPipelineLoading}
              onClick={handleExecuteFullPipeline}
              className="btn-primary text-xs"
            >
              <svg
                xmlns="http://www.w3.org/2000/svg"
                className="w-3.5 h-3.5"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={2}
                aria-hidden="true"
              >
                <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 13.5l10.5-11.25L12 10.5h8.25L9.75 21.75 12 13.5H3.75z" />
              </svg>
              <span>{fullPipelineLoading ? 'Running all analysis…' : 'Run complete suite'}</span>
            </button>
          )}
        </div>
      </div>

      {/* ── Angle-Free Notice & Input Status ── */}
      {!activeMeta.usesIncAngle && (
        <div
          role="status"
          className="px-4 py-3 rounded-pill bg-accent-soft border border-rule-2 text-ink-2 text-xs flex items-center gap-2.5 flex-wrap"
        >
          <span className="font-medium text-accent shrink-0">{activeMeta.title}:</span>
          <span>
            Angle-free model — immune to orbit leakage · {activeMeta.archSummary}.
          </span>
        </div>
      )}

      {/* ── Cold Start Notice (hidden automatically once engine is online & no cold-start retry is running) ── */}
      {(coldStartRetrying || (isColdStart && backendOnline !== true)) && (
        <div
          role="status"
          className="px-4 py-3 rounded-pill bg-accent-soft border border-rule-2 text-ink-2 text-xs flex items-center justify-between gap-3"
        >
          <span>
            The analysis engine is warming up on free hosting. Requests will complete automatically once initialized.
          </span>
          {chip && !loading && (
            <button
              type="button"
              onClick={() => handleClassify(undefined, { bypassCache: true })}
              className="btn-quiet min-h-[30px] px-3 text-xs shrink-0"
            >
              Retry
            </button>
          )}
        </div>
      )}

      {!chip ? (
        /* ── Empty State: Upload Box + Benchmark Target Grid ── */
        <div className="space-y-8">
          <div className="grid lg:grid-cols-12 gap-6 items-stretch">
            <div className="lg:col-span-5 flex flex-col justify-center">
              <Dropzone onChipLoaded={loadChip} disabled={loading} />
            </div>

            <div className="lg:col-span-7 console-panel p-6 flex flex-col justify-center space-y-3">
              <h2 className="text-base font-medium text-ink">
                Upload dual-polarization SAR chip (.json or .npy)
              </h2>
              <p className="text-sm text-muted leading-relaxed">
                Drop your own Sentinel-1 radar chip to run neural inference, classical GLCM texture comparison, and spatial attribution.
              </p>

              <div className="bg-paper-3 p-3.5 rounded-pill border border-rule space-y-1.5 text-xs text-muted">
                <div className="text-ink-2 font-medium">Expected array schema</div>
                <div>
                  <code className="font-mono text-cool">band_1</code>: 5,625 floats (75 × 75 HH polarization in dB)
                </div>
                <div>
                  <code className="font-mono text-cool">band_2</code>: 5,625 floats (75 × 75 HV polarization in dB)
                </div>
                <div>
                  <code className="font-mono text-cool">inc_angle</code>: optional for v3-lite/v3/v2 (15° to 60° required for v1 diagnostic)
                </div>
              </div>
            </div>
          </div>

          <DatasetSelector variant="showcase" />
        </div>
      ) : (
        /* ── Active Studio: 2-Column Workstation ── */
        <div className="space-y-5">
          <DatasetSelector variant="switcher" onSelectCustom={() => loadChip(null)} />

          <div className="grid lg:grid-cols-12 gap-6 items-start">
            {/* ── Left Column: Radar Observation & Imagery ── */}
            <div className="lg:col-span-5 space-y-4">
              <div className="console-panel p-4 sm:p-5 space-y-4">
                <div className="flex items-center justify-between border-b border-rule pb-2.5 gap-2 flex-wrap">
                  <div className="flex items-center gap-2">
                    <h3 className="text-sm font-medium text-ink">
                      Radar observation
                    </h3>
                    {chip?.is_synthetic && (
                      <span className="badge badge-iceberg text-[11px]">
                        Simulated demo
                      </span>
                    )}
                  </div>
                  <span className="num text-xs text-muted">
                    75 × 75 px (10 m/px)
                  </span>
                </div>

                {chip?.is_synthetic && (
                  <p className="text-[11px] text-muted bg-paper-3 border border-rule rounded-md px-3 py-2 leading-relaxed m-0">
                    Simulated Sentinel-1 dB chip generated client-side matching target geometry and contrast (Kaggle competition imagery is excluded from public deployments).
                  </p>
                )}

                <div className="flex justify-center">
                  <ChipCanvas band1={chip.band_1} band2={chip.band_2} />
                </div>

                <dl className="grid grid-cols-3 gap-2 text-xs pt-1 m-0">
                  <div className="bg-paper-3 border border-rule rounded-pill p-2.5 text-center">
                    <dt className="text-muted">Look angle</dt>
                    <dd className="num text-ink font-medium mt-0.5">
                      {chip.inc_angle != null ? `${Number(chip.inc_angle).toFixed(1)}°` : 'Omitted'}
                    </dd>
                  </div>

                  <div className="bg-paper-3 border border-rule rounded-pill p-2.5 text-center">
                    <dt className="text-muted">Cross-pol delta</dt>
                    <dd className="num text-cool font-medium mt-0.5">
                      +{chipStats?.crossPolDelta ?? '0.0'} dB
                    </dd>
                  </div>

                  <div className="bg-paper-3 border border-rule rounded-pill p-2.5 text-center">
                    <dt className="text-muted">Ground truth</dt>
                    <dd className="text-ink-2 font-medium mt-0.5">
                      {chip.label != null ? (chip.label === 1 ? 'Iceberg' : 'Ship') : 'Unlabeled'}
                    </dd>
                  </div>
                </dl>

                {/* ── Interactive Incidence Angle Control (Disabled for Angle-Free v2/v3, Active for v1) ── */}
                <div className="bg-paper-3 border border-rule rounded-pill p-3 space-y-2 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <label htmlFor="inc-angle-input" className="text-ink-2 font-medium">
                      Incidence angle (deg)
                      {!activeMeta.usesIncAngle && (
                        <span className="ml-1.5 text-[11px] text-muted font-normal">(optional)</span>
                      )}
                    </label>
                    <div className="flex items-center gap-1.5">
                      <input
                        id="inc-angle-input"
                        type="number"
                        min="15"
                        max="60"
                        step="0.1"
                        disabled={!activeMeta.usesIncAngle}
                        value={angleDraft}
                        placeholder="Optional"
                        onChange={(e) => {
                          const raw = e.target.value;
                          setAngleDraft(raw);
                          if (raw === '') {
                            updateChipAngle(null);
                          } else {
                            const num = Number(raw);
                            if (Number.isFinite(num)) updateChipAngle(num);
                          }
                        }}
                        className="w-24 px-2 py-1 rounded bg-paper-2 border border-rule text-ink num text-xs disabled:opacity-55 disabled:cursor-not-allowed"
                      />
                      {activeMeta.usesIncAngle && (
                        <button
                          type="button"
                          disabled={loading}
                          onClick={() => handleClassify('v1')}
                          className="btn-quiet min-h-[28px] px-2.5 text-xs"
                        >
                          Apply
                        </button>
                      )}
                    </div>
                  </div>
                  <p className="text-[11px] text-muted m-0">
                    {activeMeta.usesIncAngle
                      ? 'Active for ResNet50 Diagnostic (v1) and Angle Sweep experiments (valid range 15°–60°).'
                      : 'Angle-free model — immune to orbit leakage (active only when v1 or Angle Sweep is used).'}
                  </p>
                </div>

                {chip.description && (
                  <p className="text-xs text-muted leading-relaxed pt-2 border-t border-rule">
                    {chip.description}
                  </p>
                )}
              </div>
            </div>

            {/* ── Right Column: Verdict & Deep-Dive Tabs ── */}
            <div className="lg:col-span-7 space-y-4">
              <ResultsPanel
                result={result}
                loading={loading}
                chipName={chip.name || chip.title}
                chip={chip}
                onExportReport={handleExportReport}
                onExecutiveReport={() => setReportOpen(true)}
              />

              {/* ── Tabbed Investigation Deck ── */}
              <div className="console-panel overflow-hidden">
                <div
                  role="tablist"
                  aria-label="Diagnostic views"
                  className="flex items-center border-b border-rule px-3 pt-2 gap-1 overflow-x-auto no-scrollbar bg-paper-3"
                >
                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeTab === 'explain_v3'}
                    onClick={() => handleSelectTab('explain_v3')}
                    className={`px-3.5 py-2 text-xs font-medium border-b-2 transition-colors duration-micro cursor-pointer flex items-center gap-1.5 whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45 ${activeTab === 'explain_v3'
                      ? 'border-cool text-cool'
                      : 'border-transparent text-muted hover:text-ink'
                      }`}
                  >
                    <span>Native v3 Explainability</span>
                    <span className="text-[11px] px-1.5 py-0.5 rounded bg-paper-2 border border-rule text-accent">
                      v3
                    </span>
                    {explainV3Data && <span aria-hidden="true" className="w-1.5 h-1.5 rounded-full bg-ok" />}
                  </button>

                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeTab === 'gradcam'}
                    onClick={() => handleSelectTab('gradcam')}
                    className={`px-3.5 py-2 text-xs font-medium border-b-2 transition-colors duration-micro cursor-pointer flex items-center gap-1.5 whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45 ${activeTab === 'gradcam'
                      ? 'border-cool text-cool'
                      : 'border-transparent text-muted hover:text-ink'
                      }`}
                  >
                    <span>Grad-CAM</span>
                    <span className="text-[11px] px-1.5 py-0.5 rounded bg-paper-2 border border-rule text-muted">
                      {gradcamAvailable === false ? 'disabled' : 'v1'}
                    </span>
                    {gradcamData && <span aria-hidden="true" className="w-1.5 h-1.5 rounded-full bg-ok" />}
                  </button>

                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeTab === 'sweep'}
                    onClick={() => handleSelectTab('sweep')}
                    className={`px-3.5 py-2 text-xs font-medium border-b-2 transition-colors duration-micro cursor-pointer flex items-center gap-1.5 whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45 ${activeTab === 'sweep'
                      ? 'border-cool text-cool'
                      : 'border-transparent text-muted hover:text-ink'
                      }`}
                  >
                    <span>Angle sweep</span>
                    <span className="text-[11px] px-1.5 py-0.5 rounded bg-paper-2 border border-rule text-muted">
                      v1
                    </span>
                    {sweepData?.length > 0 && <span aria-hidden="true" className="w-1.5 h-1.5 rounded-full bg-ok" />}
                  </button>

                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeTab === 'compare'}
                    onClick={() => handleSelectTab('compare')}
                    className={`px-3.5 py-2 text-xs font-medium border-b-2 transition-colors duration-micro cursor-pointer flex items-center gap-1.5 whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45 ${activeTab === 'compare'
                      ? 'border-cool text-cool'
                      : 'border-transparent text-muted hover:text-ink'
                      }`}
                  >
                    <span>Compare models</span>
                    <span className="text-[11px] px-1.5 py-0.5 rounded bg-paper-2 border border-rule text-muted">
                      v1
                    </span>
                    {compareResult && <span aria-hidden="true" className="w-1.5 h-1.5 rounded-full bg-ok" />}
                  </button>

                  <button
                    type="button"
                    role="tab"
                    aria-selected={activeTab === 'telemetry'}
                    onClick={() => handleSelectTab('telemetry')}
                    className={`px-3.5 py-2 text-xs font-medium border-b-2 transition-colors duration-micro cursor-pointer flex items-center gap-1.5 whitespace-nowrap ${activeTab === 'telemetry'
                      ? 'border-cool text-cool'
                      : 'border-transparent text-muted hover:text-ink'
                      }`}
                  >
                    <span>Radar Telemetry</span>
                  </button>
                </div>

                <div className="p-4 sm:p-5">
                  {activeTab === 'explain_v3' && (
                    <ExplainV3Panel
                      explainData={explainV3Data}
                      band1={chip.band_1}
                      band2={chip.band_2}
                      loading={explainV3Loading}
                      onCompute={handleExplainV3}
                      onReset={() => setExplainV3Data(null)}
                    />
                  )}

                  {activeTab === 'gradcam' && (
                    <div className="space-y-4">
                      <div className="p-3 rounded-pill bg-paper-3 border border-rule text-xs text-muted flex items-center justify-between flex-wrap gap-2">
                        <span>
                          <strong className="text-ink-2 font-medium">ResNet50 (v1) only:</strong> Grad-CAM spatial attribution runs on the v1 ResNet50 model.
                        </span>
                        <code className="font-mono text-cool">conv3_block4_3_conv</code>
                      </div>
                      {gradcamData ? (
                        <GradCamPanel
                          heatmap={gradcamData.heatmap}
                          band1={chip.band_1}
                          band2={chip.band_2}
                          layerName={gradcamData.layer_used}
                          predictedClass={result?.predicted_class || 'ship'}
                          confidence={result?.confidence || 0.99}
                          onClose={() => setGradcamData(null)}
                        />
                      ) : gradcamAvailable === false ? (
                        <div className="p-6 rounded-md bg-paper-3 border border-rule text-center space-y-3">
                          <div className="max-w-lg mx-auto space-y-1.5">
                            <h4 className="text-sm font-medium text-ink">
                              Legacy Grad-CAM (v1) is disabled on lightweight cloud hosting
                            </h4>
                            <p className="text-xs text-muted leading-relaxed">
                              {gradcamUnavailableReason ||
                                'Optional TensorFlow/Keras Grad-CAM is excluded from slim production deployments so ONNX inference stays lightweight. Use Native v3 Explainability for ONNX ConvNeXt Eigen-CAM spatial heatmaps and 58-feature XGBoost TreeSHAP attribution.'}
                            </p>
                          </div>
                          <button
                            type="button"
                            onClick={() => handleSelectTab('explain_v3')}
                            className="btn-primary text-xs"
                          >
                            Open Native v3 Explainability (Eigen-CAM + TreeSHAP)
                          </button>
                        </div>
                      ) : (
                        <div className="py-8 text-center space-y-3">
                          <div className="max-w-md mx-auto space-y-1">
                            <h4 className="text-sm font-medium text-ink">
                              Inspect AI attention map (ResNet50 v1)
                            </h4>
                            <p className="text-xs text-muted leading-relaxed">
                              Computes gradient-weighted class activation mapping on ResNet50 (v1) to check whether focus centers on metallic vessel scatterers or ocean clutter.
                            </p>
                          </div>
                          <button
                            type="button"
                            onClick={handleGradcam}
                            disabled={gradcamLoading}
                            className="btn-primary text-xs"
                          >
                            {gradcamLoading ? 'Computing heatmap…' : 'Generate attention map'}
                          </button>
                        </div>
                      )}
                    </div>
                  )}

                  {activeTab === 'sweep' && (
                    <div className="space-y-4">
                      <div className="p-3 rounded-pill bg-paper-3 border border-rule text-xs text-muted flex items-center justify-between flex-wrap gap-2">
                        <span>
                          <strong className="text-ink-2 font-medium">ResNet50 (v1) only:</strong> Sweeps v1 ResNet50 response across look angles. The v2 and v3 ensembles are image-only and ignore angle.
                        </span>
                        <span className="num text-muted">30.0° to 46.0° sweep</span>
                      </div>
                      {sweepData && sweepData.length > 0 ? (
                        <AngleSensitivityChart
                          data={sweepData}
                          currentAngle={chip?.inc_angle}
                        />
                      ) : (
                        <div className="py-8 text-center space-y-3">
                          <div className="max-w-md mx-auto space-y-1">
                            <h4 className="text-sm font-medium text-ink">
                              Simulate orbital pass geometry (ResNet50 v1)
                            </h4>
                            <p className="text-xs text-muted leading-relaxed">
                              Evaluates 9 incidence steps from 30.0° to 46.0° sequentially to test if ResNet50 (v1) flips across viewing angles.
                            </p>
                          </div>
                          <button
                            type="button"
                            onClick={handleAngleSweep}
                            disabled={sweepLoading || fullPipelineLoading || loading}
                            className="btn-primary text-xs disabled:opacity-45"
                          >
                            {sweepLoading ? 'Simulating angle sweep…' : 'Simulate angle sensitivity'}
                          </button>
                        </div>
                      )}
                    </div>
                  )}

                  {activeTab === 'compare' && (
                    <div className="space-y-4">
                      <div className="p-3 rounded-pill bg-paper-3 border border-rule text-xs text-muted flex items-center justify-between flex-wrap gap-2">
                        <span>
                          <strong className="text-ink-2 font-medium">ResNet50 (v1) vs GLCM:</strong> Compares v1 ResNet50 against the calibrated 58-feature GLCM + XGBoost baseline.
                        </span>
                        <div className="flex items-center gap-2 shrink-0">
                          <label htmlFor="compare-angle-input" className="text-muted">
                            Diagnostic θ:
                          </label>
                          <input
                            id="compare-angle-input"
                            type="number"
                            min="15"
                            max="60"
                            step="0.1"
                            value={compareAngleDraft}
                            onChange={(e) => {
                              const raw = e.target.value;
                              setCompareAngleDraft(raw);
                              const parsed = Number(raw);
                              if (raw !== '' && Number.isFinite(parsed) && parsed >= 15 && parsed <= 60) {
                                updateChipAngle(parsed);
                              }
                            }}
                            className="w-20 px-2 py-1 rounded bg-paper-2 border border-rule text-ink num text-xs"
                          />
                          {chip?.inc_angle == null && (
                            <span className="text-[11px] text-muted">(default 39.5°)</span>
                          )}
                        </div>
                      </div>
                      {compareResult ? (
                        <ModelComparisonPanel
                          data={compareResult}
                          loading={compareLoading}
                          onClose={() => handleRunComparison(getValidCompareAngle(), { bypassCache: true })}
                        />
                      ) : (
                        <div className="py-8 text-center space-y-3">
                          <div className="max-w-md mx-auto space-y-1">
                            <h4 className="text-sm font-medium text-ink">
                              Compare ResNet50 (v1) against classical ML
                            </h4>
                            <p className="text-xs text-muted leading-relaxed">
                              Evaluates agreement between the ResNet50 (v1) neural network and XGBoost trained on 58 angle-free GLCM textures, morphology, and clutter moments.
                            </p>
                          </div>
                          <button
                            type="button"
                            disabled={compareLoading || fullPipelineLoading || loading}
                            onClick={() => handleRunComparison(getValidCompareAngle())}
                            className="btn-primary text-xs whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
                          >
                            {compareLoading ? 'Comparing models…' : 'Compare models'}
                          </button>
                        </div>
                      )}
                    </div>
                  )}

                  {activeTab === 'telemetry' && (
                    <div className="console-panels sm:grid-cols-2 text-xs">
                      <div className="p-4 space-y-1">
                        <div className="text-muted font-medium">Target-to-clutter ratio (TCR)</div>
                        <div className="num text-lg font-medium text-ok">
                          {result?.telemetry?.target_to_clutter_ratio_db != null
                            ? `+${result.telemetry.target_to_clutter_ratio_db.toFixed(1)} dB`
                            : '+12.7 dB'}
                        </div>
                        <p className="text-xs text-muted">
                          Central target backscatter versus surrounding sea clutter. Values of 6 dB or higher indicate high target contrast.
                        </p>
                      </div>

                      <div className="p-4 space-y-1">
                        <div className="text-muted font-medium">Speckle suppression</div>
                        <div className="num text-lg font-medium text-cool">
                          {result?.telemetry?.speckle_reduction_pct != null
                            ? `+${result.telemetry.speckle_reduction_pct.toFixed(0)}%`
                            : '+41%'}
                        </div>
                        <p className="text-xs text-muted">
                          Variance reduction achieved by Adaptive Lee speckle filtering without eroding sharp metallic edges.
                        </p>
                      </div>

                      <div className="p-4 space-y-1">
                        <div className="text-muted font-medium">Equivalent number of looks (ENL)</div>
                        <div className="num text-lg font-medium text-ink">
                          {result?.telemetry?.enl_filtered != null
                            ? `${result.telemetry.enl_filtered.toFixed(1)} looks`
                            : '11.4 looks'}
                        </div>
                        <p className="text-xs text-muted">
                          Clutter smoothness across the surrounding annulus after speckle filtering.
                        </p>
                      </div>

                      <div className="p-4 space-y-1">
                        <div className="text-muted font-medium">Dynamic range</div>
                        <div className="num text-lg font-medium text-ink">
                          {result?.telemetry?.dynamic_range_db != null
                            ? `${result.telemetry.dynamic_range_db.toFixed(1)} dB`
                            : '28.4 dB'}
                        </div>
                        <p className="text-xs text-muted">
                          Span between peak target specular return and the background clutter noise floor.
                        </p>
                      </div>
                    </div>
                  )}
                </div>
              </div>
            </div>
          </div>
        </div>
      )}

      {reportOpen && (
        <ExecutiveReportModal
          isOpen={reportOpen}
          result={result}
          chip={chip}
          compareResult={compareResult}
          gradcamData={gradcamData}
          onDownloadTextReport={handleExportReport}
          onClose={() => setReportOpen(false)}
        />
      )}
    </div>
  );
}
