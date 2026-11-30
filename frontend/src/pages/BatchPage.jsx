import { useState, useCallback, useRef, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion } from 'framer-motion';
import { useChip } from '../context/ChipContext';
import { predictBatch, loadSampleChip, submitPredictionReview, downloadAuditCsv } from '../api';
import { bandsToFalseColor } from '../colormap';
import useDocumentTitle from '../hooks/useDocumentTitle';
import { MODEL_OPTIONS, getModelMeta, getReviewThreshold, isEnsembleVersion } from '../data/models';

function ChipThumbnail({ band1, band2, targetName = 'Target', predictedClass }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!canvasRef.current || !band1 || !band2) return;
    try {
      const imgData = bandsToFalseColor(band1, band2);
      const canvas = canvasRef.current;
      const ctx = canvas.getContext('2d');

      const offscreen = document.createElement('canvas');
      offscreen.width = 75;
      offscreen.height = 75;
      const offCtx = offscreen.getContext('2d');
      offCtx.putImageData(imgData, 0, 0);

      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);
    } catch {
      // Fallback
    }
  }, [band1, band2]);

  const label = predictedClass
    ? `SAR chip thumbnail for ${targetName}, predicted ${predictedClass}`
    : `SAR chip thumbnail preview for ${targetName}`;

  return (
    <canvas
      ref={canvasRef}
      width={40}
      height={40}
      role="img"
      aria-label={label}
      className="w-10 h-10 rounded border border-rule-2 bg-paper shrink-0"
      title={label}
    />
  );
}

export default function BatchPage({ onInspectChip }) {
  useDocumentTitle('Batch ATR | SAR Classifier');
  const navigate = useNavigate();
  const { loadChip, containerVariants, itemVariants, sampleDatasets, selectedModel, setSelectedModel, modelsInfo } = useChip();
  const availableOptions = (() => {
    const allowed = modelsInfo?.available_models;
    if (!allowed || allowed.length === 0) return MODEL_OPTIONS;
    const filtered = MODEL_OPTIONS.filter((m) => allowed.includes(m.id));
    return filtered.length > 0 ? filtered : MODEL_OPTIONS;
  })();

  const [chips, setChips] = useState([]);
  const [results, setResults] = useState([]);
  const [loading, setLoading] = useState(false);
  const [reviewSavingIdx, setReviewSavingIdx] = useState(null);
  const [error, setError] = useState(null);
  const fileInputRef = useRef(null);

  const handleBatchReview = useCallback(async (idx, res, analystLabel) => {
    setReviewSavingIdx(idx);
    try {
      let updated = null;
      if (res?.prediction_id != null) {
        updated = await submitPredictionReview(res.prediction_id, analystLabel);
      }
      setResults((prev) =>
        prev.map((item, i) =>
          i === idx
            ? {
              ...item,
              analyst_label: updated?.analyst_label || analystLabel,
              reviewed_at: updated?.reviewed_at || new Date().toISOString(),
            }
            : item,
        ),
      );
    } catch (err) {
      setError(`Review update failed: ${err.message}`);
    } finally {
      setReviewSavingIdx(null);
    }
  }, []);

  const handleLoadSampleBatch = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const targets = sampleDatasets || [];
      const fetchedChips = await Promise.all(targets.map((s) => loadSampleChip(s.id)));
      const loadedChips = targets.map((s, idx) => ({
        ...fetchedChips[idx],
        name: `${s.id}.json`,
        title: s.title,
        trueLabel: s.target_type,
      }));

      setChips(loadedChips);

      const payload = loadedChips.map((c) => ({
        band_1: c.band_1,
        band_2: c.band_2,
        inc_angle: c.inc_angle,
      }));

      const batchRes = await predictBatch(payload, selectedModel);
      setResults(batchRes.results);
    } catch (err) {
      setError(`Batch loading failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  }, [sampleDatasets, selectedModel]);

  const handleFilesSelected = useCallback(async (e) => {
    const files = Array.from(e.target.files || []);
    if (files.length === 0) return;

    if (files.length > 50) {
      setError('Batch limit is 50 chips per execution. Please select 50 or fewer files.');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const parsedChips = [];
      for (const file of files) {
        if (!file.name.endsWith('.json')) {
          throw new Error(`File ${file.name} is not a .json chip. Currently JSON batch upload is supported.`);
        }
        const text = await file.text();
        const json = JSON.parse(text);
        if (!json.band_1 || !json.band_2) {
          throw new Error(`File ${file.name} is missing required fields (band_1, band_2).`);
        }
        const rawAngle = json.inc_angle;
        const parsedAngle =
          rawAngle != null && String(rawAngle).toLowerCase() !== 'na' && rawAngle !== '' && Number.isFinite(Number(rawAngle))
            ? Number(rawAngle)
            : null;
        if (selectedModel === 'v1' && parsedAngle == null) {
          throw new Error(`File ${file.name} is missing inc_angle (required when model=v1).`);
        }
        parsedChips.push({
          ...json,
          inc_angle: parsedAngle,
          name: file.name,
        });
      }

      setChips(parsedChips);

      const payload = parsedChips.map((c) => ({
        band_1: c.band_1,
        band_2: c.band_2,
        inc_angle: c.inc_angle,
      }));

      const batchRes = await predictBatch(payload, selectedModel);
      setResults(batchRes.results);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  }, [selectedModel]);

  const handleInspectInConsole = useCallback(
    (index) => {
      const selectedChip = chips[index];
      if (selectedChip) {
        loadChip(selectedChip);
        if (onInspectChip) {
          onInspectChip(selectedChip);
        } else {
          navigate('/app');
        }
      }
    },
    [chips, loadChip, navigate, onInspectChip],
  );

  const handleExportCsv = useCallback(() => {
    if (results.length === 0) return;

    const headers = [
      'Index',
      'Filename',
      'Model_Version',
      'Predicted_Class',
      'Needs_Review',
      'Probability_Iceberg',
      'Confidence',
      'Incidence_Angle_Deg',
      'SNR_TCR_dB',
      'Contrast_Assessment',
      'Speckle_Reduction_Pct',
      'ENL_Filtered',
      'Cross_Pol_Delta_dB',
    ];

    const rows = results.map((r, i) => {
      const c = chips[i] || {};
      const t = r.telemetry || {};
      return [
        i + 1,
        `"${c.name || `chip_${i + 1}`}"`,
        r.model_version || selectedModel,
        r.predicted_class,
        r.needs_review ? 'YES' : 'NO',
        r.probability_iceberg.toFixed(4),
        (r.confidence * 100).toFixed(2),
        c.inc_angle != null ? c.inc_angle.toFixed(2) : '',
        t.target_to_clutter_ratio_db != null ? t.target_to_clutter_ratio_db.toFixed(2) : '',
        `"${t.target_contrast_assessment || 'N/A'}"`,
        t.speckle_reduction_pct != null ? t.speckle_reduction_pct.toFixed(1) : '',
        t.enl_filtered != null ? t.enl_filtered.toFixed(2) : '',
        t.cross_pol_delta_db != null ? t.cross_pol_delta_db.toFixed(2) : '',
      ].join(',');
    });

    const csvContent = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `SAR_Batch_ATR_Report_${Date.now()}.csv`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }, [chips, results, selectedModel]);

  const stats = {
    total: results.length,
    ships: results.filter((r) => r.predicted_class === 'ship').length,
    icebergs: results.filter((r) => r.predicted_class === 'iceberg').length,
    flaggedForReview: results.filter((r) => r.needs_review || r.conformal?.is_ambiguous).length,
    reviewThreshold:
      results.find((r) => r.review_threshold != null)?.review_threshold ??
      (selectedModel === 'v3'
        ? modelsInfo?.v3?.review_threshold
        : selectedModel === 'v3-lite'
          ? modelsInfo?.v3_lite?.review_threshold
          : null) ??
      getReviewThreshold(null, selectedModel),
    avgConfidence:
      results.length > 0
        ? (results.reduce((acc, r) => acc + r.confidence, 0) / results.length) * 100
        : 0,
    meanSnr:
      results.length > 0
        ? results.reduce((acc, r) => acc + (r.telemetry?.target_to_clutter_ratio_db || 0), 0) /
        results.length
        : 0,
    clutterAlerts: results.filter(
      (r) => (r.telemetry?.target_to_clutter_ratio_db ?? 10) < 6.0,
    ).length,
  };

  return (
    <motion.div
      variants={containerVariants}
      initial="hidden"
      animate="show"
      className="space-y-6"
    >
      <motion.div variants={itemVariants} className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-rule pb-5">
        <div>
          <h1 className="text-2xl font-semibold text-ink">
            Batch Processing Workstation
          </h1>
          <p className="text-muted text-sm mt-1 max-w-2xl">
            Evaluate up to 50 SAR chips together with automated inference and clutter telemetry.
          </p>
        </div>

        <div className="flex items-center gap-2.5 flex-wrap">
          <div className="flex items-center p-0.5 bg-paper-2 border border-rule rounded-md" role="group" aria-label="Classification model selection">
            {availableOptions.map((m) => {
              const active = selectedModel === m.id;
              const activeCls = m.usesIncAngle
                ? 'bg-cool-soft text-cool border border-cool/40 font-semibold'
                : 'bg-accent-soft text-accent border border-accent/40 font-semibold';
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => setSelectedModel(m.id)}
                  className={`px-2.5 py-1.5 rounded text-xs font-mono font-medium transition-colors whitespace-nowrap cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px ${active ? activeCls : 'text-muted hover:text-ink border border-transparent'
                    }`}
                  title={m.selectorTitle}
                >
                  {m.title}
                </button>
              );
            })}
          </div>

          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".json"
            onChange={handleFilesSelected}
            className="hidden"
          />

          <button
            type="button"
            disabled={loading}
            onClick={() => fileInputRef.current?.click()}
            className="btn-secondary text-xs whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
          >
            <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4 text-cool" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5" />
            </svg>
            <span>Upload JSON chips</span>
          </button>

          <button
            type="button"
            disabled={loading}
            onClick={handleLoadSampleBatch}
            className="btn-primary text-xs whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
          >
            {loading ? (
              <span className="w-4 h-4 border-2 border-paper border-t-transparent rounded-full motion-safe:animate-spin motion-reduce:animate-none" aria-hidden="true" />
            ) : (
              <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 00-3.375-3.375h-1.5A1.125 1.125 0 0113.5 7.125v-1.5a3.375 3.375 0 00-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 00-9-9z" />
              </svg>
            )}
            <span>Load sample batch</span>
          </button>

          {results.length > 0 && (
            <button
              type="button"
              onClick={handleExportCsv}
              className="btn-secondary text-xs whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
            >
              <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4 text-ok" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5M16.5 12L12 16.5m0 0L7.5 12m4.5 4.5V3" />
              </svg>
              <span>Export Batch CSV</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => downloadAuditCsv(false).catch((err) => setError(err.message))}
            className="btn-quiet text-xs whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
            title="Download full SQLite prediction audit log and HITL overrides as CSV"
          >
            <span>Export Audit CSV</span>
          </button>
        </div>
      </motion.div>

      {getModelMeta(selectedModel).speedNotice && (
        <motion.div variants={itemVariants} className="p-3.5 rounded-md bg-accent-soft border border-accent/35 text-ink text-xs flex items-center gap-2.5">
          <span className="w-2 h-2 rounded-full bg-accent shrink-0" aria-hidden="true" />
          <span>
            <strong>Angle-free {getModelMeta(selectedModel).title}:</strong>{' '}
            {selectedModel === 'v3'
              ? 'Immune to orbit leakage; executes the 6-model hybrid ensemble in parallel (~0.75 s per chip on CPU).'
              : selectedModel === 'v3-lite'
                ? 'Immune to orbit leakage; skips 7x7 Lee & v2 branches with 4 native models (91.83% nested-CV accuracy).'
                : 'Immune to orbit leakage; runs 8-view TTA on EfficientNetV2-S and Small CNN (~0.25 s per chip).'}
          </span>
        </motion.div>
      )}

      {error && (
        <motion.div variants={itemVariants} className="p-4 bg-bad-soft border border-bad/40 rounded-md text-bad text-xs font-mono">
          {error}
        </motion.div>
      )}

      {results.length > 0 && (
        <motion.div variants={itemVariants} className="console-panels grid-cols-2 sm:grid-cols-4 lg:grid-cols-7">
          <div className="p-4">
            <p className="text-xs text-muted">Total evaluated</p>
            <p className="num text-xl font-semibold text-ink mt-1">{stats.total}</p>
            <p className="text-xs text-muted mt-0.5">Model {selectedModel}</p>
          </div>

          <div className="p-4">
            <p className="text-xs text-cool">Ships detected</p>
            <p className="num text-xl font-semibold text-cool mt-1">{stats.ships}</p>
            <p className="text-xs text-muted mt-0.5">
              <span className="num">{((stats.ships / stats.total) * 100).toFixed(0)}%</span> of batch
            </p>
          </div>

          <div className="p-4">
            <p className="text-xs text-accent">Icebergs detected</p>
            <p className="num text-xl font-semibold text-accent mt-1">{stats.icebergs}</p>
            <p className="text-xs text-muted mt-0.5">
              <span className="num">{((stats.icebergs / stats.total) * 100).toFixed(0)}%</span> of batch
            </p>
          </div>

          <div className="p-4">
            <p className="text-xs text-accent">Needs review</p>
            <p className="num text-xl font-semibold text-accent mt-1">{stats.flaggedForReview}</p>
            <p className="text-xs text-muted mt-0.5">
              {isEnsembleVersion(selectedModel) ? `< ${stats.reviewThreshold} conf` : 'v2/v3 only'}
            </p>
          </div>

          <div className="p-4">
            <p className="text-xs text-muted">Mean confidence</p>
            <p className="num text-xl font-semibold text-ink mt-1">
              {stats.avgConfidence.toFixed(1)}%
            </p>
            <p className="text-xs text-muted mt-0.5">Model score</p>
          </div>

          <div className="p-4">
            <p className="text-xs text-muted">Mean SNR (TCR)</p>
            <p className="num text-xl font-semibold text-ink mt-1">
              {stats.meanSnr >= 0 ? '+' : ''}
              {stats.meanSnr.toFixed(1)} dB
            </p>
            <p className="text-xs text-muted mt-0.5">Target/clutter</p>
          </div>

          <div className="p-4">
            <p className="text-xs text-accent">Low contrast</p>
            <p className="num text-xl font-semibold text-accent mt-1">{stats.clutterAlerts}</p>
            <p className="text-xs text-muted mt-0.5">&lt;6 dB contrast</p>
          </div>
        </motion.div>
      )}

      <motion.div variants={itemVariants} className="console-panel overflow-hidden">
        {chips.some((c) => c.is_synthetic) && results.length > 0 && (
          <div className="px-4 py-2.5 bg-paper-3 border-b border-rule text-xs text-muted">
            <strong className="text-accent font-medium">Simulated demo batch:</strong>{' '}
            Synthetic Sentinel-1 dB chips generated client-side matching catalog schema and contrast (Kaggle competition imagery is excluded from public deployments).
          </div>
        )}
        {results.length === 0 ? (
          <div className="p-12 text-center max-w-lg mx-auto space-y-4">
            <div className="w-14 h-14 rounded-md bg-paper-3 border border-rule text-cool mx-auto flex items-center justify-center">
              <svg xmlns="http://www.w3.org/2000/svg" className="w-7 h-7" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5} aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" d="M3.75 6A2.25 2.25 0 016 3.75h2.25A2.25 2.25 0 0110.5 6v2.25a2.25 2.25 0 01-2.25 2.25H6a2.25 2.25 0 01-2.25-2.25V6zM3.75 15.75A2.25 2.25 0 016 13.5h2.25a2.25 2.25 0 012.25 2.25V18a2.25 2.25 0 01-2.25 2.25H6A2.25 2.25 0 013.75 18v-2.25zM13.5 6a2.25 2.25 0 012.25-2.25H18A2.25 2.25 0 0120.25 6v2.25A2.25 2.25 0 0118 10.5h-2.25a2.25 2.25 0 01-2.25-2.25V6zM13.5 15.75a2.25 2.25 0 012.25-2.25H18a2.25 2.25 0 012.25 2.25V18A2.25 2.25 0 0118 20.25h-2.25A2.25 2.25 0 0113.5 18v-2.25z" />
              </svg>
            </div>
            <h2 className="text-lg font-semibold text-ink">No batch loaded</h2>
            <p className="text-muted text-sm leading-relaxed">
              Upload up to 50 custom JSON chip files or run the 9 simulated/sample benchmark targets together.
            </p>
            <div className="pt-2 flex items-center justify-center gap-3 flex-wrap">
              <button
                type="button"
                onClick={handleLoadSampleBatch}
                className="btn-primary text-xs inline-flex items-center gap-2 whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
              >
                <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 00-3.375-3.375h-1.5A1.125 1.125 0 0113.5 7.125v-1.5a3.375 3.375 0 00-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 00-9-9z" />
                </svg>
                <span>Load sample batch (9)</span>
              </button>
              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="btn-secondary text-xs inline-flex items-center gap-2 whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
              >
                Upload JSON chips
              </button>
            </div>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs divide-y divide-rule">
              <thead className="bg-paper-3 text-muted font-medium">
                <tr>
                  <th className="py-3 px-4">#</th>
                  <th className="py-3 px-3">Preview</th>
                  <th className="py-3 px-4">Target file</th>
                  <th className="py-3 px-4">Class</th>
                  <th className="py-3 px-4">Review</th>
                  <th className="py-3 px-4">P(Iceberg)</th>
                  <th className="py-3 px-4">Confidence</th>
                  <th className="py-3 px-4">Angle</th>
                  <th className="py-3 px-4">SNR (dB)</th>
                  <th className="py-3 px-4 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule">
                {results.map((res, idx) => {
                  const chipData = chips[idx] || {};
                  const isShip = res.predicted_class === 'ship';
                  const pIceberg = res.probability_iceberg;
                  const snr = res.telemetry?.target_to_clutter_ratio_db;
                  const isLowContrast = snr != null && snr < 6.0;

                  return (
                    <tr
                      key={chipData.name || idx}
                      className="hover:bg-paper-3 transition-colors"
                    >
                      <td className="py-3 px-4 text-muted num">{idx + 1}</td>

                      <td className="py-2.5 px-3">
                        <ChipThumbnail
                          band1={chipData.band_1}
                          band2={chipData.band_2}
                          targetName={chipData.name || `Target #${idx + 1}`}
                          predictedClass={res.predicted_class}
                        />
                      </td>

                      <td className="py-3 px-4">
                        <div className="font-semibold text-ink truncate max-w-[160px]" title={chipData.name}>
                          {chipData.name || `chip_${idx + 1}`}
                        </div>
                        {chipData.trueLabel && (
                          <span className="text-xs text-muted">
                            Reference: {chipData.trueLabel}
                          </span>
                        )}
                      </td>

                      <td className="py-3 px-4">
                        <span className={isShip ? 'badge-ship' : 'badge-iceberg'}>
                          {isShip ? 'Ship' : 'Iceberg'}
                        </span>
                      </td>

                      <td className="py-3 px-4 space-y-1.5">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          {res.needs_review || res.conformal?.is_ambiguous ? (
                            <span className="badge border-accent/40 bg-accent-soft text-accent">
                              Needs Analyst Review
                            </span>
                          ) : isEnsembleVersion(res.model_version) ? (
                            <span className="badge badge-ok">
                              Auto-Accepted
                            </span>
                          ) : (
                            <span className="text-muted text-xs">-</span>
                          )}
                          {res.conformal && (
                            <span className="text-[11px] font-mono text-muted">
                              {res.conformal.prediction_set?.length === 1
                                ? `{${res.conformal.prediction_set[0]}}`
                                : '{Ship, Iceberg}'}
                            </span>
                          )}
                        </div>

                        {(res.needs_review || res.conformal?.is_ambiguous || res.analyst_label) && (
                          <div className="flex items-center gap-1 flex-wrap">
                            {['Ship', 'Iceberg'].map((opt) => (
                              <button
                                key={opt}
                                type="button"
                                disabled={reviewSavingIdx === idx}
                                onClick={() => handleBatchReview(idx, res, opt)}
                                className={`px-1.5 py-0.5 rounded text-[11px] border cursor-pointer transition-colors ${res.analyst_label === opt
                                  ? opt === 'Ship'
                                    ? 'bg-cool-soft border-cool text-cool font-semibold'
                                    : 'bg-accent-soft border-accent text-accent font-semibold'
                                  : 'bg-paper-2 border-rule text-muted hover:text-ink'
                                  }`}
                              >
                                {opt}
                              </button>
                            ))}
                            {res.analyst_label && (
                              <span className="text-[10px] text-ok font-medium ml-0.5">
                                Verified
                              </span>
                            )}
                          </div>
                        )}
                      </td>

                      <td className="py-3 px-4">
                        <div className="flex items-center gap-2">
                          <div className="w-16 h-1.5 rounded-full bg-paper-3 border border-rule overflow-hidden">
                            <div
                              className={`h-full w-full origin-left ${isShip ? 'bg-cool' : 'bg-accent'}`}
                              style={{ transform: `scaleX(${Math.max(0.03, pIceberg)})` }}
                            />
                          </div>
                          <span className="num text-xs text-ink-2">
                            {(pIceberg * 100).toFixed(1)}%
                          </span>
                        </div>
                      </td>

                      <td className="py-3 px-4 text-ink font-medium num">
                        {(res.confidence * 100).toFixed(1)}%
                      </td>

                      <td className="py-3 px-4 text-ink-2 num">
                        {chipData.inc_angle != null ? `${chipData.inc_angle.toFixed(1)}°` : 'N/A'}
                      </td>

                      <td className="py-3 px-4">
                        {snr != null ? (
                          <span
                            className={`num px-1.5 py-0.5 rounded text-xs font-mono border ${isLowContrast
                              ? 'bg-accent-soft border-accent/40 text-accent'
                              : 'bg-ok-soft border-ok/40 text-ok'
                              }`}
                          >
                            {snr >= 0 ? '+' : ''}
                            {snr.toFixed(1)} dB
                          </span>
                        ) : (
                          <span className="text-muted">N/A</span>
                        )}
                      </td>

                      <td className="py-3 px-4 text-right">
                        <button
                          type="button"
                          onClick={() => handleInspectInConsole(idx)}
                          title="Load this chip into the primary Analysis Workbench for deep inspection"
                          className="btn-quiet text-xs whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
                        >
                          Inspect
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </motion.div>
    </motion.div>
  );
}
