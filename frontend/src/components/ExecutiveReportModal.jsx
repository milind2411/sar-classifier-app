import React, { useEffect, useRef } from 'react';
import { motion, AnimatePresence, useReducedMotion } from 'framer-motion';
import { getModelMeta, getReviewThreshold, getVoteModelMeta } from '../data/models';

/**
 * Normalizes an array of numbers to [0, 255] using 2nd and 98th percentiles.
 */
function normalizeToUint8(data) {
  const flat = data.flat();
  const sorted = [...flat].sort((a, b) => a - b);
  const p2 = sorted[Math.floor(sorted.length * 0.02)] ?? sorted[0];
  const p98 = sorted[Math.floor(sorted.length * 0.98)] ?? sorted[sorted.length - 1];
  const range = p98 - p2 || 1;

  return flat.map((val) => {
    const clamped = Math.max(p2, Math.min(p98, val));
    return Math.round(((clamped - p2) / range) * 255);
  });
}

/**
 * ExecutiveReportModal renders a maritime target classification assessment report
 * with false-color SAR imagery, sensor telemetry, and print styling.
 */
export default function ExecutiveReportModal({
  isOpen,
  onClose,
  chip,
  result,
  compareResult,
  gradcamData,
  onDownloadTextReport,
}) {
  const shouldReduceMotion = useReducedMotion();
  const canvasRef = useRef(null);
  const camCanvasRef = useRef(null);

  useEffect(() => {
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    if (isOpen) {
      window.addEventListener('keydown', handleKeyDown);
    }
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  useEffect(() => {
    if (!isOpen || !chip || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext('2d');
    const width = 75;
    const height = 75;
    canvas.width = width;
    canvas.height = height;

    const rNorm = normalizeToUint8(chip.band_1);
    const gNorm = normalizeToUint8(chip.band_2);
    const bNorm = chip.band_1.flat().map((_, idx) => Math.round((rNorm[idx] + gNorm[idx]) / 2));

    const imgData = ctx.createImageData(width, height);
    for (let i = 0; i < 75 * 75; i++) {
      const pIdx = i * 4;
      imgData.data[pIdx] = rNorm[i];
      imgData.data[pIdx + 1] = gNorm[i];
      imgData.data[pIdx + 2] = bNorm[i];
      imgData.data[pIdx + 3] = 255;
    }
    ctx.putImageData(imgData, 0, 0);
  }, [isOpen, chip]);

  useEffect(() => {
    if (!isOpen || !gradcamData?.heatmap || !camCanvasRef.current) return;
    const canvas = camCanvasRef.current;
    const ctx = canvas.getContext('2d');
    canvas.width = 75;
    canvas.height = 75;

    const heatmap = gradcamData.heatmap;
    const imgData = ctx.createImageData(75, 75);
    for (let y = 0; y < 75; y++) {
      for (let x = 0; x < 75; x++) {
        const val = heatmap[y]?.[x] ?? 0;
        const pIdx = (y * 75 + x) * 4;
        let r = 0, g = 0, b = 0;
        if (val < 0.25) {
          b = Math.round(val * 4 * 255);
        } else if (val < 0.5) {
          b = 255;
          g = Math.round((val - 0.25) * 4 * 255);
        } else if (val < 0.75) {
          g = 255;
          b = Math.round((1 - (val - 0.5) * 4) * 255);
          r = Math.round((val - 0.5) * 4 * 255);
        } else {
          r = 255;
          g = Math.round((1 - (val - 0.75) * 4) * 255);
        }
        imgData.data[pIdx] = r;
        imgData.data[pIdx + 1] = g;
        imgData.data[pIdx + 2] = b;
        imgData.data[pIdx + 3] = Math.round(val * 230 + 25);
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [isOpen, gradcamData]);

  if (!isOpen) return null;

  const isIceberg = result?.predicted_class === 'iceberg';
  const modelMeta = getModelMeta(result?.model_version, 'v1');
  const isEnsemble = modelMeta.hasEnsembleVotes;
  const activeModelName = modelMeta.fullName;
  const confidencePct = ((result?.confidence ?? 0) * 100).toFixed(1);
  const probIcebergPct = ((result?.probability_iceberg ?? 0) * 100).toFixed(2);
  const telemetry = result?.telemetry || compareResult?.telemetry;
  const timestamp = new Date().toISOString();
  const reportId = `ATR-${chip?.name ? chip.name.replace('.json', '').toUpperCase() : 'TARGET-S1'}-${Math.floor(Math.random() * 8999 + 1000)}`;

  const handlePrint = () => {
    window.print();
  };

  return (
    <AnimatePresence>
      <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-overlay overflow-y-auto print:p-0 print:bg-white print:static print:inset-auto">
        <div className="fixed inset-0 print:hidden" onClick={onClose} aria-hidden="true" />

        <motion.div
          role="dialog"
          aria-modal="true"
          aria-label="Target classification report"
          initial={shouldReduceMotion ? { opacity: 0 } : { opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          exit={shouldReduceMotion ? { opacity: 0 } : { opacity: 0, y: 10 }}
          transition={{ duration: shouldReduceMotion ? 0 : 0.18 }}
          className="relative z-10 w-full max-w-4xl max-h-[92vh] overflow-y-auto bg-paper-2 border border-rule-2 rounded-md p-6 md:p-8 space-y-6 text-ink print:bg-white print:text-black print:border-none print:shadow-none print:max-h-none print:p-2 print:space-y-4 print:text-xs"
        >
          <div className="flex items-center justify-between border-b border-rule pb-4 print:hidden">
            <div className="text-xs text-cool font-medium">
              Target classification report
            </div>
            <div className="flex items-center gap-2">
              {onDownloadTextReport && (
                <button
                  type="button"
                  onClick={onDownloadTextReport}
                  className="btn-secondary text-xs px-3 py-1.5 whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
                >
                  Raw log (.txt)
                </button>
              )}
              <button
                type="button"
                onClick={handlePrint}
                className="btn-primary text-xs px-3.5 py-1.5 whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
              >
                <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M17 17h2a2 2 0 002-2v-4a2 2 0 00-2-2H5a2 2 0 00-2 2v4a2 2 0 002 2h2m2 4h6a2 2 0 002-2v-4H7v4a2 2 0 002 2zm8-12V5a2 2 0 00-2-2H9a2 2 0 00-2 2v4h10z" />
                </svg>
                <span>Print / Save PDF</span>
              </button>
              <button
                type="button"
                onClick={onClose}
                aria-label="Close report"
                className="p-1.5 text-muted hover:text-ink rounded-md hover:bg-paper-3 border border-transparent hover:border-rule transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
                title="Close"
              >
                <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M6 18L18 6M6 6l12 12" />
                </svg>
              </button>
            </div>
          </div>

          <div className="border-b border-rule-2 pb-4 print:border-black">
            <div className="flex flex-col sm:flex-row sm:items-start justify-between gap-3">
              <div>
                <h1 className="text-xl md:text-2xl font-semibold text-ink print:text-black">
                  Target Classification Report
                </h1>
                <p className="text-xs text-muted mt-1 print:text-black">
                  Automated Dual-Polarimetric (HH+HV) C-Band Radar Verification and Assessment
                </p>
              </div>
              <div className="sm:text-right font-mono text-xs text-muted print:text-black space-y-0.5">
                <div className="font-semibold text-ink print:text-black">{reportId}</div>
                <div>{timestamp}</div>
                <div className="text-cool print:text-black">Active model: {modelMeta.pillLabel}</div>
                <div className="text-muted print:text-black">Sensor: Sentinel-1 IW (C-Band)</div>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4 print:grid-cols-3 print:gap-3">
            <div className="bg-paper-3 border border-rule rounded-md p-3 flex flex-col items-center justify-center print:border-black print:bg-white">
              <span className="text-xs font-mono text-muted mb-2 print:text-black">
                SAR False-Color Composite (HH/HV/Ratio)
              </span>
              <div className="w-[180px] h-[180px] border border-rule-2 rounded-md overflow-hidden relative print:border-black">
                <canvas
                  ref={canvasRef}
                  role="img"
                  aria-label={`Target SAR false-color composite image, predicted ${result?.predicted_class || 'target'}`}
                  className="w-full h-full"
                  style={{ imageRendering: 'pixelated' }}
                />
                <span className="absolute bottom-1 right-1 bg-paper/85 font-mono text-[11px] px-1.5 py-0.5 rounded text-ink border border-rule">
                  75x75 px
                </span>
              </div>
              <div className="mt-2 text-center text-xs text-muted print:text-black">
                <span className="num">10 m</span>/pixel nominal spacing
              </div>
            </div>

            <div className="bg-paper-3 border border-rule rounded-md p-3 flex flex-col items-center justify-center print:border-black print:bg-white">
              <span className="text-xs font-medium text-muted mb-2 print:text-black">
                Spatial Attention (Grad-CAM)
              </span>
              <div className="w-[180px] h-[180px] border border-rule-2 rounded-md overflow-hidden relative bg-paper print:border-black flex items-center justify-center">
                {gradcamData?.heatmap ? (
                  <canvas
                    ref={camCanvasRef}
                    role="img"
                    aria-label={`Grad-CAM spatial attention activation map, layer ${gradcamData?.layer_used || 'conv'}, predicted ${result?.predicted_class || 'target'}`}
                    className="w-full h-full"
                    style={{ imageRendering: 'pixelated' }}
                  />
                ) : (
                  <div className="p-3 text-center text-xs text-muted print:text-black">
                    Grad-CAM activation not generated for this session
                  </div>
                )}
                {gradcamData?.layer_used && (
                  <span className="absolute bottom-1 right-1 bg-paper/85 font-mono text-[11px] px-1.5 py-0.5 rounded text-cool border border-rule">
                    {gradcamData.layer_used}
                  </span>
                )}
              </div>
              <div className="mt-2 text-center text-xs text-muted print:text-black">
                Feature layer salience footprint
              </div>
            </div>

            <div className="bg-paper-3 border border-rule rounded-md p-4 flex flex-col justify-between space-y-3 print:border-black print:bg-white">
              <div>
                <span className="text-xs text-muted print:text-black">
                  Target classification
                </span>
                <div className="mt-1.5 flex items-center gap-2 flex-wrap">
                  <span
                    className={`inline-block px-3 py-1 rounded-md text-base font-semibold border ${isIceberg
                      ? 'bg-accent-soft text-accent border-accent/40 print:text-black print:border-black'
                      : 'bg-cool-soft text-cool border-cool/40 print:text-black print:border-black'
                      }`}
                  >
                    {result?.predicted_class === 'iceberg'
                      ? 'Iceberg'
                      : result?.predicted_class === 'ship'
                        ? 'Ship'
                        : 'Unknown'}
                  </span>
                  <span className="num text-xs text-ink-2 print:text-black">
                    ({confidencePct}% conf)
                  </span>
                  <span className="text-xs px-2 py-0.5 rounded bg-paper-2 text-ink-2 border border-rule print:border-black print:text-black">
                    {modelMeta.pillLabel}
                  </span>
                </div>

                {result?.needs_review != null && (
                  <div className={`mt-2.5 p-2.5 rounded-md text-xs border ${result.needs_review
                    ? 'bg-accent-soft border-accent/40 text-accent print:text-black print:border-black'
                    : 'bg-ok-soft border-ok/40 text-ok print:text-black print:border-black'
                    }`}>
                    <div className="font-semibold">
                      {result.needs_review ? 'Needs human review' : 'Accepted (no review needed)'}
                    </div>
                    <div className="text-xs text-ink-2 mt-0.5 print:text-black">
                      Review threshold: <span className="num">{getReviewThreshold(result, result?.model_version)}</span>, {result.needs_review ? 'confidence below threshold' : 'confidence meets threshold'}
                    </div>
                  </div>
                )}
              </div>

              {result?.models && (
                <div className="text-xs font-mono border-t border-rule pt-2 print:border-black">
                  <span className="text-muted block mb-1 print:text-black">
                    Ensemble votes ({result?.model_version || 'v3'}):
                  </span>
                  <div className="grid grid-cols-2 gap-2 text-ink-2 print:text-black">
                    {Object.entries(result.models).map(([name, m]) => {
                      const vm = getVoteModelMeta(name);
                      return (
                        <div key={name} className="p-2 bg-paper-2 rounded border border-rule print:border-black">
                          <span className="text-xs text-muted block print:text-black">{vm.shortLabel}</span>
                          <span className="num font-semibold text-ink print:text-black">{(m?.probability_iceberg * 100).toFixed(1)}%</span>
                          <span className="text-[11px] text-muted block print:text-black">raw: {(m?.raw_tta_probability * 100).toFixed(1)}%</span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}

              <div className="grid grid-cols-2 gap-2 text-xs font-mono">
                <div className="bg-paper-2 p-2 rounded border border-rule print:border-black">
                  <span className="text-muted block print:text-black">P(Iceberg)</span>
                  <span className="num font-semibold text-ink print:text-black">{probIcebergPct}%</span>
                </div>
                <div className="bg-paper-2 p-2 rounded border border-rule print:border-black">
                  <span className="text-muted block print:text-black">Incidence angle</span>
                  <span className="num font-semibold text-ink print:text-black">
                    {chip?.inc_angle != null ? `${chip.inc_angle.toFixed(1)}°` : 'N/A'}
                  </span>
                  {isEnsemble && (
                    <span className="text-[11px] text-muted block print:text-black">
                      ignored by {modelMeta.shortLabel}
                    </span>
                  )}
                </div>
                <div className="bg-paper-2 p-2 rounded border border-rule print:border-black">
                  <span className="text-muted block print:text-black">Target SNR</span>
                  <span className="num font-semibold text-cool print:text-black">
                    {telemetry?.target_to_clutter_ratio_db != null
                      ? `${telemetry.target_to_clutter_ratio_db >= 0 ? '+' : ''}${telemetry.target_to_clutter_ratio_db.toFixed(1)} dB`
                      : 'N/A'}
                  </span>
                </div>
                <div className="bg-paper-2 p-2 rounded border border-rule print:border-black">
                  <span className="text-muted block print:text-black">Ground truth</span>
                  <span className="font-semibold text-ink print:text-black">
                    {chip?.label === 1 ? 'Iceberg (1)' : chip?.label === 0 ? 'Ship (0)' : 'Unlabeled'}
                  </span>
                </div>
              </div>

              {compareResult && (
                <div className="text-xs border-t border-rule pt-2 print:border-black">
                  <span className="text-muted block print:text-black">Dual-model comparison:</span>
                  <div className="flex justify-between text-ink-2 print:text-black mt-0.5">
                    <span>ResNet50: {compareResult.resnet.predicted_class}</span>
                    <span>XGBoost: {compareResult.xgboost.predicted_class}</span>
                  </div>
                </div>
              )}
            </div>
          </div>

          <div className="bg-paper-3 border border-rule rounded-md p-4 print:border-black print:bg-white">
            <h3 className="text-xs font-semibold text-ink mb-2 flex items-center gap-2 print:text-black">
              <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4 text-cool print:text-black" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 3v2m6-2v2M9 19v2m6-2v2M5 9H3m2 6H3m18-6h-2m2 6h-2M7 19h10a2 2 0 002-2V7a2 2 0 00-2-2H7a2 2 0 00-2 2v10a2 2 0 002 2zM9 9h6v6H9V9z" />
              </svg>
              Radiometric Signal Analysis and Quality Audit
            </h3>
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
              <div className="p-2 rounded bg-paper-2 border border-rule print:border-black">
                <span className="text-muted block print:text-black">Speckle supp.</span>
                <span className="num font-semibold text-ink print:text-black">
                  {telemetry?.speckle_reduction_pct != null
                    ? `+${telemetry.speckle_reduction_pct.toFixed(1)}%`
                    : 'N/A'}
                </span>
              </div>
              <div className="p-2 rounded bg-paper-2 border border-rule print:border-black">
                <span className="text-muted block print:text-black">Filtered ENL</span>
                <span className="num font-semibold text-ink print:text-black">
                  {telemetry?.enl_filtered != null ? `${telemetry.enl_filtered.toFixed(2)} looks` : 'N/A'}
                </span>
              </div>
              <div className="p-2 rounded bg-paper-2 border border-rule print:border-black">
                <span className="text-muted block print:text-black">Cross-pol delta (HH-HV)</span>
                <span className="num font-semibold text-ink print:text-black">
                  {telemetry?.cross_pol_delta_db != null
                    ? `${telemetry.cross_pol_delta_db >= 0 ? '+' : ''}${telemetry.cross_pol_delta_db.toFixed(1)} dB`
                    : 'N/A'}
                </span>
              </div>
              <div className="p-2 rounded bg-paper-2 border border-rule print:border-black">
                <span className="text-muted block print:text-black">Contrast rating</span>
                <span className="font-semibold text-cool print:text-black">
                  {telemetry?.target_contrast_assessment || 'Normal'}
                </span>
              </div>
            </div>
          </div>

          <div className="bg-paper-3 border border-rule rounded-md p-4 print:border-black print:bg-white space-y-2">
            <h3 className="text-xs font-semibold text-ink print:text-black">
              Operational Notes and Assessment
            </h3>
            {isIceberg ? (
              <div className="text-xs space-y-1.5 text-ink-2 print:text-black">
                <div className="flex items-start gap-2">
                  <span className="font-semibold text-accent print:text-black shrink-0">Hazard note:</span>
                  <span>
                    High radar backscatter and volumetric scattering signature indicate active sea ice or glacial iceberg mass.
                  </span>
                </div>
                <div className="flex items-start gap-2">
                  <span className="font-semibold text-cool print:text-black shrink-0">Recommended check:</span>
                  <span>
                    Verify radar target coordinates against regional ice patrol and drift forecast charts before clearing nearby lanes.
                  </span>
                </div>
              </div>
            ) : (
              <div className="text-xs space-y-1.5 text-ink-2 print:text-black">
                <div className="flex items-start gap-2">
                  <span className="font-semibold text-cool print:text-black shrink-0">Vessel signature:</span>
                  <span>
                    Anisotropic dihedral/trihedral corner reflections and linear hull geometry indicate a maritime surface vessel.
                  </span>
                </div>
                <div className="flex items-start gap-2">
                  <span className="font-semibold text-cool print:text-black shrink-0">Recommended check:</span>
                  <span>
                    Correlate target coordinates with AIS transponder feeds and review low-confidence predictions manually.
                  </span>
                </div>
              </div>
            )}
          </div>

          <div className="border-t border-rule pt-3 flex flex-col sm:flex-row items-center justify-between gap-2 text-xs text-muted print:border-black print:text-black">
            <div>SAR Vision Maritime Classifier | {activeModelName}</div>
            <div>Automated model inference record</div>
          </div>
        </motion.div>
      </div>
    </AnimatePresence>
  );
}
