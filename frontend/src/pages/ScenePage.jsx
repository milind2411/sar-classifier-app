import { useState, useRef, useEffect, useCallback, useMemo } from 'react';
import { useNavigate } from 'react-router-dom';
import { motion, AnimatePresence, useReducedMotion } from 'framer-motion';
import { ingestScene, predict, MAX_VERCEL_PROXY_BYTES, isRelativeProxyApi } from '../api';
import { useChip } from '../context/ChipContext';
import useDocumentTitle from '../hooks/useDocumentTitle';
import { MODEL_OPTIONS, getModelMeta, getVoteModelMeta, getReviewThreshold } from '../data/models';

const CHIP_PX = 75;
const COLOR_PALETTES = {
  Gray: (v) => `rgb(${v},${v},${v})`,
  Inferno: (v) => {
    const t = v / 255;
    const r = Math.round(255 * Math.min(1, t * 2.5));
    const g = Math.round(255 * Math.max(0, Math.min(1, t * 3 - 0.5)));
    const b = Math.round(255 * Math.max(0, 1 - t * 3));
    return `rgb(${r},${g},${b})`;
  },
  Viridis: (v) => {
    const t = v / 255;
    const r = Math.round(255 * (0.267 + t * 0.4));
    const g = Math.round(255 * (0.005 + t * 0.8));
    const b = Math.round(255 * (0.329 - t * 0.1));
    return `rgb(${Math.min(255, r)},${Math.min(255, g)},${Math.min(255, b)})`;
  },
};

function renderSceneCanvas(canvas, band1Flat, rows, cols, colorFn) {
  if (!canvas) return;
  canvas.width = cols;
  canvas.height = rows;
  const ctx = canvas.getContext('2d');
  const imgData = ctx.createImageData(cols, rows);
  let mn = Infinity, mx = -Infinity;
  for (const v of band1Flat) { if (v < mn) mn = v; if (v > mx) mx = v; }
  const range = mx - mn || 1;
  for (let i = 0; i < rows * cols; i++) {
    const v = Math.round(((band1Flat[i] - mn) / range) * 255);
    const rgb = colorFn(v);
    const m = rgb.match(/\d+/g);
    imgData.data[i * 4] = +m[0];
    imgData.data[i * 4 + 1] = +m[1];
    imgData.data[i * 4 + 2] = +m[2];
    imgData.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

function renderChipThumb(canvas, band1, colorFn) {
  if (!canvas || !band1?.length) return;
  canvas.width = CHIP_PX;
  canvas.height = CHIP_PX;
  const ctx = canvas.getContext('2d');
  const imgData = ctx.createImageData(CHIP_PX, CHIP_PX);
  let mn = Infinity, mx = -Infinity;
  for (const v of band1) { if (v < mn) mn = v; if (v > mx) mx = v; }
  const range = mx - mn || 1;
  for (let i = 0; i < CHIP_PX * CHIP_PX; i++) {
    const v = Math.round(((band1[i] - mn) / range) * 255);
    const rgb = colorFn(v);
    const m = rgb.match(/\d+/g);
    imgData.data[i * 4] = +m[0];
    imgData.data[i * 4 + 1] = +m[1];
    imgData.data[i * 4 + 2] = +m[2];
    imgData.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
}

function targetColor(verdict) {
  if (!verdict) return 'var(--color-muted)';
  return verdict === 'ship' ? 'var(--color-cool)' : 'var(--color-accent)';
}

export default function ScenePage() {
  useDocumentTitle('Scene Viewer | SAR Classifier');
  const shouldReduceMotion = useReducedMotion();
  const navigate = useNavigate();
  const { loadChip, selectedModel, setSelectedModel, modelsInfo } = useChip();
  const availableOptions = (() => {
    const allowed = modelsInfo?.available_models;
    if (!allowed || allowed.length === 0) return MODEL_OPTIONS;
    const filtered = MODEL_OPTIONS.filter((m) => allowed.includes(m.id));
    return filtered.length > 0 ? filtered : MODEL_OPTIONS;
  })();

  const [dragOver, setDragOver] = useState(false);
  const [file, setFile] = useState(null);

  const [params, setParams] = useState({
    threshold_factor: 14.0,
    min_snr_db: 3.0,
    overlap: 0.5,
    guard_size: 3,
    train_size: 8,
    max_targets: 100,
  });
  const [showParams, setShowParams] = useState(false);

  const [manifest, setManifest] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [progress, setProgress] = useState(null);
  const [verdicts, setVerdicts] = useState({});

  const sceneCanvasRef = useRef(null);
  const fileInputRef = useRef(null);
  const [colormap, setColormap] = useState('Inferno');
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const isPanning = useRef(false);
  const panStart = useRef({ mx: 0, my: 0, px: 0, py: 0 });
  const [selectedTarget, setSelectedTarget] = useState(null);
  const [hoveredTarget, setHoveredTarget] = useState(null);

  const sceneBand1Ref = useRef(null);
  const sceneRowsRef = useRef(0);
  const sceneColsRef = useRef(0);

  useEffect(() => {
    if (sceneBand1Ref.current && sceneCanvasRef.current) {
      renderSceneCanvas(
        sceneCanvasRef.current,
        sceneBand1Ref.current,
        sceneRowsRef.current,
        sceneColsRef.current,
        COLOR_PALETTES[colormap],
      );
    }
  }, [colormap, manifest]);

  const handleIngest = useCallback(async (f) => {
    if (!f) return;
    if (isRelativeProxyApi() && f.size > MAX_VERCEL_PROXY_BYTES) {
      const sizeMb = (f.size / (1024 * 1024)).toFixed(1);
      setError(
        `Scene file "${f.name}" (${sizeMb} MB) exceeds the 4 MB public Vercel proxy upload limit. Crop or downsample the scene under 4 MB, or run the Docker/local backend (supports up to 50 MB).`,
      );
      setLoading(false);
      setProgress(null);
      return;
    }
    setLoading(true);
    setError(null);
    setManifest(null);
    setVerdicts({});
    setSelectedTarget(null);
    setZoom(1);
    setPan({ x: 0, y: 0 });
    sceneBand1Ref.current = null;

    try {
      const result = await ingestScene(f, params);
      setManifest(result);
    } catch (err) {
      setError(err.message || 'Scene ingestion failed.');
    } finally {
      setLoading(false);
      setProgress(null);
    }
  }, [params]);

  useEffect(() => {
    if (file) handleIngest(file);
  }, [file]); // eslint-disable-line

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setDragOver(false);
    const f = e.dataTransfer.files[0];
    if (f) setFile(f);
  }, []);

  const handleFileInput = (e) => {
    const f = e.target.files[0];
    if (f) setFile(f);
  };

  const handleBatchClassify = useCallback(async () => {
    if (!manifest?.targets?.length) return;
    setProgress({ done: 0, total: manifest.targets.length });
    const newVerdicts = {};

    for (let i = 0; i < manifest.targets.length; i++) {
      const t = manifest.targets[i];
      try {
        const data = await predict(t.band_1, t.band_2, t.inc_angle, selectedModel);
        newVerdicts[t.target_id] = {
          predicted_class: data.predicted_class,
          confidence: data.confidence,
          needs_review: data.needs_review,
          review_threshold: data.review_threshold,
          model_version: data.model_version,
          models: data.models,
          conformal: data.conformal,
        };
      } catch {
        // Keep partial verdicts when one target fails
      }
      setProgress({ done: i + 1, total: manifest.targets.length });
      setVerdicts({ ...newVerdicts });
    }
    setProgress(null);
  }, [manifest, selectedModel]);

  const handleTriage = useCallback((target) => {
    loadChip({
      band_1: target.band_1,
      band_2: target.band_2,
      inc_angle: target.inc_angle,
      name: `Scene Target ${target.target_id}`,
      label: null,
    });
    navigate('/app');
  }, [loadChip, navigate]);

  const handleWheel = (e) => {
    e.preventDefault();
    setZoom((z) => Math.max(0.3, Math.min(10, z * (e.deltaY < 0 ? 1.15 : 0.87))));
  };

  const handleMouseDown = (e) => {
    if (e.button !== 0) return;
    isPanning.current = true;
    panStart.current = { mx: e.clientX, my: e.clientY, px: pan.x, py: pan.y };
  };

  const handleMouseMove = (e) => {
    if (!isPanning.current) return;
    setPan({
      x: panStart.current.px + (e.clientX - panStart.current.mx),
      y: panStart.current.py + (e.clientY - panStart.current.my),
    });
  };

  const handleMouseUp = () => {
    isPanning.current = false;
  };

  const BoundingBoxOverlay = useMemo(() => {
    if (!manifest) return null;
    const { scene_rows, scene_cols, targets } = manifest;

    return (
      <svg
        role="img"
        aria-label="CA-CFAR detected target bounding boxes"
        style={{
          position: 'absolute',
          top: 0,
          left: 0,
          width: scene_cols * zoom,
          height: scene_rows * zoom,
          pointerEvents: 'none',
          overflow: 'visible',
        }}
      >
        {targets.map((t) => {
          const verdict = verdicts[t.target_id];
          const color = targetColor(verdict?.predicted_class);
          const x = t.col * zoom;
          const y = t.row * zoom;
          const w = t.chip_cols * zoom;
          const h = t.chip_rows * zoom;
          const isHov = hoveredTarget === t.target_id;
          const isSel = selectedTarget?.target_id === t.target_id;
          return (
            <g key={t.target_id} style={{ pointerEvents: 'all' }}>
              <rect
                x={x}
                y={y}
                width={w}
                height={h}
                fill="transparent"
                stroke={color}
                strokeWidth={isSel ? 2.5 : isHov ? 2 : 1.5}
                strokeDasharray={verdict ? 'none' : '4 2'}
                opacity={isSel ? 1 : isHov ? 0.9 : 0.75}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoveredTarget(t.target_id)}
                onMouseLeave={() => setHoveredTarget(null)}
                onClick={() => setSelectedTarget(t)}
              />
              <rect
                x={x}
                y={y - 14}
                width={verdict ? 70 : 38}
                height={14}
                rx={2}
                fill={color}
                opacity={0.92}
              />
              <text
                x={x + 4}
                y={y - 3}
                fontSize={9}
                fill="var(--color-paper)"
                fontFamily="monospace"
                fontWeight="bold"
              >
                {t.target_id}{verdict ? ` ${verdict.predicted_class}` : ''}
              </text>
            </g>
          );
        })}
      </svg>
    );
  }, [manifest, verdicts, zoom, hoveredTarget, selectedTarget]);

  const stats = useMemo(() => {
    if (!manifest) return null;
    const ships = Object.values(verdicts).filter((v) => v.predicted_class === 'ship').length;
    const icebergs = Object.values(verdicts).filter((v) => v.predicted_class === 'iceberg').length;
    const flagged = Object.values(verdicts).filter((v) => v.needs_review).length;
    const classified = ships + icebergs;
    return { ships, icebergs, flagged, classified, total: manifest.targets.length };
  }, [manifest, verdicts]);

  return (
    <div className="min-h-screen flex flex-col gap-6">
      <div className="border-b border-rule pb-5 flex items-center gap-3">
        <div className="w-9 h-9 rounded-md bg-paper-2 border border-rule flex items-center justify-center shrink-0">
          <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4 text-cool" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.75} aria-hidden="true">
            <rect x="3" y="3" width="7" height="7" rx="1" />
            <rect x="14" y="3" width="7" height="7" rx="1" />
            <rect x="3" y="14" width="7" height="7" rx="1" />
            <path strokeLinecap="round" strokeLinejoin="round" d="M14 17.5h7M17.5 14v7" />
          </svg>
        </div>
        <div>
          <h1 className="text-2xl font-semibold text-ink">
            Scene Viewer and ATR Workbench
          </h1>
          <p className="text-xs text-muted mt-0.5">
            Sentinel-1 full-scene raster ingestion with CA-CFAR prescreening and chip triage
          </p>
        </div>
      </div>

      {!manifest && (
        <motion.div
          initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="flex flex-col gap-4"
        >
          <div
            className={`relative border-2 border-dashed rounded-md p-10 flex flex-col items-center gap-4 text-center transition-colors ${dragOver
              ? 'border-cool bg-cool-soft'
              : 'border-rule-2 bg-paper-2 hover:bg-paper-3'
              } ${loading ? 'opacity-60 pointer-events-none' : ''}`}
            onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
            onDragLeave={() => setDragOver(false)}
            onDrop={handleDrop}
          >
            <input
              ref={fileInputRef}
              id="scene-file-input"
              type="file"
              accept=".npz,.json,.tif,.tiff"
              className="hidden"
              onChange={handleFileInput}
            />

            {loading ? (
              <div className="flex flex-col items-center gap-3">
                <svg className="w-9 h-9 text-cool motion-safe:animate-spin motion-reduce:animate-none" fill="none" viewBox="0 0 24 24" aria-hidden="true">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                </svg>
                <p className="text-ink font-medium">Running CA-CFAR prescreener…</p>
                <p className="text-xs text-muted">Scanning raster and extracting 75x75 chips</p>
              </div>
            ) : (
              <>
                <div className="w-12 h-12 rounded-md bg-paper-3 border border-rule flex items-center justify-center">
                  <svg xmlns="http://www.w3.org/2000/svg" className="w-6 h-6 text-cool" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5} aria-hidden="true">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M3 7h18M3 12h18M3 17h18" />
                    <rect x="9" y="4" width="6" height="6" rx="1" />
                  </svg>
                </div>
                <div>
                  <p className="text-ink font-semibold text-base">Drop a SAR scene file</p>
                  <p className="text-muted text-sm mt-1">
                    Accepts <code className="text-cool">.npz</code>, <code className="text-cool">.json</code>, or dual-band GeoTIFF (<code className="text-cool">.tif/.tiff</code>) — up to 4 MB via Vercel proxy (50 MB direct Docker/local)
                  </p>
                  <p className="text-muted text-xs mt-1">
                    Must contain <code className="text-ink-2">band_1</code> (HH) &amp; <code className="text-ink-2">band_2</code> (HV) 2-D rasters (GeoTIFF ground spacing &amp; bounds auto-extracted)
                  </p>
                </div>

                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="btn-secondary text-xs whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
                >
                  Browse scene file
                </button>

                {file && (
                  <div className="flex items-center gap-2 px-3 py-1.5 bg-paper-3 border border-rule rounded-md text-xs text-cool font-mono">
                    <svg xmlns="http://www.w3.org/2000/svg" className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                      <path strokeLinecap="round" strokeLinejoin="round" d="M9 12h6m-6 4h6m2 5H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
                    </svg>
                    {file.name} ({(file.size / 1024).toFixed(1)} KB)
                  </div>
                )}
              </>
            )}
          </div>

          <div className="border border-rule rounded-md overflow-hidden bg-paper-2">
            <button
              type="button"
              onClick={() => setShowParams((p) => !p)}
              aria-expanded={showParams}
              className="w-full flex items-center justify-between px-4 py-3 text-sm text-ink-2 hover:bg-paper-3 transition-colors cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
            >
              <span className="flex items-center gap-2">
                <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4 text-muted" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z" />
                  <path strokeLinecap="round" strokeLinejoin="round" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
                </svg>
                <span>CA-CFAR parameters</span>
              </span>
              <svg xmlns="http://www.w3.org/2000/svg" className={`w-4 h-4 text-muted transition-transform ${showParams ? 'rotate-180' : ''}`} fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" d="M19 9l-7 7-7-7" />
              </svg>
            </button>
            <AnimatePresence>
              {showParams && (
                <motion.div
                  initial={{ height: 0 }}
                  animate={{ height: 'auto' }}
                  exit={{ height: 0 }}
                  className="overflow-hidden"
                >
                  <div className="px-4 pb-4 pt-2 grid grid-cols-2 sm:grid-cols-3 gap-3 border-t border-rule">
                    {[
                      { key: 'threshold_factor', label: 'Threshold (dB)', min: 1, max: 40, step: 0.5, hint: 'Higher = fewer detections' },
                      { key: 'min_snr_db', label: 'Min SNR (dB)', min: 0, max: 20, step: 0.5, hint: 'Minimum CFAR SNR to keep' },
                      { key: 'overlap', label: 'Tile overlap', min: 0, max: 0.9, step: 0.1, hint: 'Sliding window overlap' },
                      { key: 'guard_size', label: 'Guard half-size', min: 1, max: 10, step: 1, hint: 'Pixels around CUT' },
                      { key: 'train_size', label: 'Train half-size', min: 2, max: 20, step: 1, hint: 'Clutter estimation window' },
                      { key: 'max_targets', label: 'Max targets', min: 1, max: 200, step: 1, hint: 'Cap after NMS' },
                    ].map(({ key, label, min, max, step, hint }) => (
                      <div key={key} className="flex flex-col gap-1">
                        <label htmlFor={`cfar-${key}`} className="text-xs text-muted flex items-center justify-between">
                          <span>{label}</span>
                          <span className="num font-mono text-ink-2">{params[key]}</span>
                        </label>
                        <input
                          id={`cfar-${key}`}
                          type="range"
                          min={min}
                          max={max}
                          step={step}
                          value={params[key]}
                          onChange={(e) => setParams((p) => ({ ...p, [key]: +e.target.value }))}
                          className="w-full h-1.5 cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool"
                        />
                        <span className="text-xs text-muted">{hint}</span>
                      </div>
                    ))}
                  </div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {error && (
            <div className="px-4 py-3 bg-bad-soft border border-bad/40 rounded-md text-bad text-sm">
              {error}
            </div>
          )}
        </motion.div>
      )}

      {manifest && (
        <motion.div
          initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
          animate={{ opacity: 1, y: 0 }}
          className="flex flex-col gap-4"
        >
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => {
                setManifest(null);
                setFile(null);
                setError(null);
                setVerdicts({});
                setSelectedTarget(null);
              }}
              className="btn-secondary text-xs whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
            >
              <svg xmlns="http://www.w3.org/2000/svg" className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12" />
              </svg>
              <span>New scene</span>
            </button>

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
                    className={`px-2 py-1 rounded text-xs font-medium transition-colors whitespace-nowrap cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px ${active ? activeCls : 'text-muted hover:text-ink border border-transparent'
                      }`}
                    title={m.selectorTitle}
                  >
                    {m.pillLabel}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={handleBatchClassify}
              disabled={!!progress}
              className="btn-primary text-xs whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
            >
              {progress ? (
                <svg className="w-3.5 h-3.5 motion-safe:animate-spin motion-reduce:animate-none" fill="none" viewBox="0 0 24 24" aria-hidden="true">
                  <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
                  <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
                </svg>
              ) : (
                <svg xmlns="http://www.w3.org/2000/svg" className="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M9 5H7a2 2 0 00-2 2v12a2 2 0 002 2h10a2 2 0 002-2V7a2 2 0 00-2-2h-2M9 5a2 2 0 002 2h2a2 2 0 002-2M9 5a2 2 0 012-2h2a2 2 0 012 2" />
                </svg>
              )}
              <span>{progress ? `${progress.done}/${progress.total}` : `Run ATR (${manifest.targets.length})`}</span>
            </button>

            <div className="flex items-center gap-1.5" role="group" aria-label="Scene colormap">
              <span className="text-xs text-muted">Colormap:</span>
              {Object.keys(COLOR_PALETTES).map((cm) => (
                <button
                  key={cm}
                  type="button"
                  onClick={() => setColormap(cm)}
                  className={`px-2 py-1 text-xs rounded border transition-colors whitespace-nowrap cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px ${colormap === cm
                    ? 'bg-cool-soft border-cool/40 text-cool'
                    : 'text-muted bg-paper-2 border-rule hover:text-ink'
                    }`}
                >
                  {cm}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1 ml-auto" role="group" aria-label="Zoom controls">
              <button
                type="button"
                aria-label="Zoom out"
                onClick={() => setZoom((z) => Math.max(0.3, z * 0.8))}
                className="w-7 h-7 flex items-center justify-center rounded bg-paper-2 border border-rule text-ink-2 hover:bg-paper-3 text-sm cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
              >
                -
              </button>
              <span className="num text-xs font-mono text-muted w-12 text-center">{(zoom * 100).toFixed(0)}%</span>
              <button
                type="button"
                aria-label="Zoom in"
                onClick={() => setZoom((z) => Math.min(10, z * 1.25))}
                className="w-7 h-7 flex items-center justify-center rounded bg-paper-2 border border-rule text-ink-2 hover:bg-paper-3 text-sm cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
              >
                +
              </button>
              <button
                type="button"
                onClick={() => { setZoom(1); setPan({ x: 0, y: 0 }); }}
                className="px-2 h-7 text-xs rounded bg-paper-2 border border-rule text-muted hover:text-ink hover:bg-paper-3 ml-1 whitespace-nowrap cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
              >
                Reset
              </button>
            </div>
          </div>

          {getModelMeta(selectedModel).speedNotice && (
            <div className="p-3 rounded-md bg-accent-soft border border-accent/35 text-ink text-xs flex items-center gap-2.5">
              <span className="w-2 h-2 rounded-full bg-accent shrink-0" aria-hidden="true" />
              <span>
                <strong>Speed notice for Model {selectedModel}:</strong>{' '}
                {selectedModel === 'v3'
                  ? `The v3 hybrid ensemble runs 6-model 8-view TTA (~0.75 s per chip on CPU). Classifying ${manifest.targets.length} targets takes roughly ${Math.max(2, Math.round(manifest.targets.length * 0.8))} seconds.`
                  : selectedModel === 'v3-lite'
                    ? `v3-lite skips 7x7 Lee and legacy v2 branches (4 native models). Classifying ${manifest.targets.length} targets takes roughly ${Math.max(1, Math.round(manifest.targets.length * 0.6))} seconds.`
                    : `The v2 ensemble runs 8-view TTA per chip (~0.25 s each). Classifying ${manifest.targets.length} targets takes roughly ${Math.max(1, manifest.targets.length * 0.25).toFixed(1)} seconds.`}
              </span>
            </div>
          )}

          {stats && (
            <div className="console-panels grid-cols-2 sm:grid-cols-3 lg:grid-cols-6">
              {[
                { label: 'Scene size', value: `${manifest.scene_rows}x${manifest.scene_cols} px`, color: 'text-ink' },
                { label: 'Pixel spacing', value: `${(manifest.pixel_spacing_m ?? 10).toFixed(1)} m/px`, color: 'text-ink-2' },
                { label: 'CFAR detections', value: manifest.num_detections, color: 'text-ink-2' },
                { label: 'Ships detected', value: stats.ships, color: 'text-cool' },
                { label: 'Icebergs detected', value: stats.icebergs, color: 'text-accent' },
                { label: 'Needs review', value: stats.flagged, color: 'text-accent' },
              ].map(({ label, value, color }) => (
                <div key={label} className="p-3">
                  <p className="text-xs text-muted">{label}</p>
                  <p className={`num text-lg font-semibold mt-1 ${color}`}>{value}</p>
                </div>
              ))}
            </div>
          )}

          {progress && (
            <div className="w-full bg-paper-3 border border-rule rounded-full h-1.5 overflow-hidden">
              <div
                className="h-full w-full origin-left bg-cool transition-transform duration-150 motion-reduce:transition-none"
                style={{ transform: `scaleX(${progress.done / progress.total})` }}
              />
            </div>
          )}

          <div className="flex flex-col lg:flex-row gap-4 min-h-[520px]">
            <div
              className="flex-1 relative overflow-hidden rounded-md border border-rule bg-paper min-h-[420px] cursor-grab active:cursor-grabbing"
              onWheel={handleWheel}
              onMouseDown={handleMouseDown}
              onMouseMove={handleMouseMove}
              onMouseUp={handleMouseUp}
              onMouseLeave={handleMouseUp}
              style={{ userSelect: 'none' }}
            >
              <div
                style={{
                  transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
                  transformOrigin: '0 0',
                  position: 'absolute',
                  top: 0,
                  left: 0,
                }}
              >
                <canvas
                  ref={sceneCanvasRef}
                  role="img"
                  aria-label="Uploaded wide-area Sentinel-1 backscatter scene canvas"
                  style={{ display: 'block', imageRendering: 'pixelated' }}
                />
                {BoundingBoxOverlay}
              </div>

              <div className="absolute top-3 left-3 flex items-center gap-2 pointer-events-none">
                <span className="px-2 py-1 bg-paper-2 border border-rule rounded text-xs text-cool">
                  Scene viewer
                </span>
                <span className="px-2 py-1 bg-paper-2 border border-rule rounded text-xs text-muted">
                  <span className="num">{manifest.targets.length}</span> targets, scroll zoom, drag pan
                </span>
              </div>

              <div className="absolute bottom-3 left-3 flex items-center gap-2 pointer-events-none">
                <div className="flex items-center gap-1.5 px-2 py-1 bg-paper-2 rounded border border-rule">
                  <div className="w-3 h-0.5 bg-cool" aria-hidden="true" />
                  <span className="text-xs text-cool">Ship</span>
                </div>
                <div className="flex items-center gap-1.5 px-2 py-1 bg-paper-2 rounded border border-rule">
                  <div className="w-3 h-0.5 bg-accent" aria-hidden="true" />
                  <span className="text-xs text-accent">Iceberg</span>
                </div>
                <div className="flex items-center gap-1.5 px-2 py-1 bg-paper-2 rounded border border-rule">
                  <div className="w-3 h-0.5 border-t border-dashed border-muted" style={{ borderTopStyle: 'dashed' }} aria-hidden="true" />
                  <span className="text-xs text-muted">Unclassified</span>
                </div>
              </div>

              <SceneRenderEffect
                manifest={manifest}
                colormap={colormap}
                canvasRef={sceneCanvasRef}
                band1Ref={sceneBand1Ref}
                rowsRef={sceneRowsRef}
                colsRef={sceneColsRef}
              />
            </div>

            <div className="w-full lg:w-72 flex flex-col gap-2 overflow-y-auto pr-1 max-h-[520px]">
              {manifest.targets.length === 0 ? (
                <div className="flex flex-col items-center justify-center h-full text-center text-muted text-sm gap-2 py-12">
                  <svg xmlns="http://www.w3.org/2000/svg" className="w-9 h-9 text-muted" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.25} aria-hidden="true">
                    <path strokeLinecap="round" strokeLinejoin="round" d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z" />
                  </svg>
                  <p>No CFAR targets detected.</p>
                  <p className="text-xs text-muted">Try lowering the threshold factor.</p>
                </div>
              ) : (
                manifest.targets.map((t) => (
                  <TargetCard
                    key={t.target_id}
                    target={t}
                    verdict={verdicts[t.target_id]}
                    isSelected={selectedTarget?.target_id === t.target_id}
                    colormap={colormap}
                    onSelect={() => setSelectedTarget(selectedTarget?.target_id === t.target_id ? null : t)}
                    onTriage={() => handleTriage(t)}
                  />
                ))
              )}
            </div>
          </div>

          <AnimatePresence>
            {selectedTarget && (
              <TargetInspector
                target={selectedTarget}
                pixelSpacingM={manifest.pixel_spacing_m ?? 10}
                verdict={verdicts[selectedTarget.target_id]}
                colormap={colormap}
                onTriage={() => handleTriage(selectedTarget)}
                onClose={() => setSelectedTarget(null)}
              />
            )}
          </AnimatePresence>
        </motion.div>
      )}
    </div>
  );
}

function SceneRenderEffect({ manifest, colormap, canvasRef, band1Ref, rowsRef, colsRef }) {
  useEffect(() => {
    if (!manifest) return;
    const rows = manifest.scene_rows;
    const cols = manifest.scene_cols;
    const band1Flat = new Float32Array(rows * cols);

    for (const t of manifest.targets) {
      for (let r = 0; r < t.chip_rows; r++) {
        for (let c = 0; c < t.chip_cols; c++) {
          const sceneIdx = (t.row + r) * cols + (t.col + c);
          const chipIdx = r * t.chip_cols + c;
          if (sceneIdx < band1Flat.length && chipIdx < t.band_1.length) {
            band1Flat[sceneIdx] = t.band_1[chipIdx];
          }
        }
      }
    }

    band1Ref.current = band1Flat;
    rowsRef.current = rows;
    colsRef.current = cols;

    renderSceneCanvas(
      canvasRef.current,
      band1Flat,
      rows,
      cols,
      COLOR_PALETTES[colormap],
    );
  }, [manifest, colormap]); // eslint-disable-line

  return null;
}

function TargetCard({ target, verdict, isSelected, colormap, onSelect, onTriage }) {
  const canvasRef = useRef(null);
  useEffect(() => {
    renderChipThumb(canvasRef.current, target.band_1, COLOR_PALETTES[colormap]);
  }, [target, colormap]);

  return (
    <div
      className={`p-2.5 rounded-md border transition-colors ${isSelected
        ? 'border-cool/50 bg-cool-soft'
        : 'border-rule bg-paper-2 hover:border-rule-2 hover:bg-paper-3'
        }`}
    >
      <div className="flex items-center justify-between gap-2">
        <button
          type="button"
          onClick={onSelect}
          className="flex flex-1 min-w-0 items-center gap-2.5 text-left cursor-pointer whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
        >
          <canvas
            ref={canvasRef}
            width={40}
            height={40}
            role="img"
            aria-label={`Scene thumbnail for target ${target.target_id}`}
            className="rounded border border-rule-2 shrink-0"
            style={{ imageRendering: 'pixelated', width: 40, height: 40 }}
          />
          <span className="text-xs font-mono font-semibold text-ink truncate">{target.target_id}</span>
        </button>

        <button
          type="button"
          onClick={onTriage}
          title="Send to Analysis Workbench"
          aria-label={`Open target ${target.target_id} in Analysis Workbench`}
          className="shrink-0 w-6 h-6 flex items-center justify-center rounded bg-paper-3 border border-rule text-cool hover:border-cool/50 transition-colors cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
        >
          <svg xmlns="http://www.w3.org/2000/svg" className="w-3 h-3" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
            <path strokeLinecap="round" strokeLinejoin="round" d="M9 5l7 7-7 7" />
          </svg>
        </button>
      </div>

      <div className="mt-2 pl-[50px] space-y-1">
        {(verdict?.needs_review || verdict) && (
          <div className="flex items-center gap-1 flex-wrap">
            {verdict?.needs_review && (
              <span className="text-[11px] px-1.5 py-0.5 rounded bg-accent-soft text-accent border border-accent/40">
                Review
              </span>
            )}
            {verdict && (
              <span className={verdict.predicted_class === 'ship' ? 'badge-ship' : 'badge-iceberg'}>
                {verdict.predicted_class === 'ship' ? 'Ship' : 'Iceberg'}
              </span>
            )}
          </div>
        )}
        <p className="num text-xs text-muted">
          ({target.center_row}, {target.center_col}), {target.cfar_snr_db.toFixed(1)} dB SNR
        </p>
        {verdict && (
          <p className="num text-xs text-ink-2">{(verdict.confidence * 100).toFixed(1)}% conf</p>
        )}
      </div>
    </div>
  );
}

function TargetInspector({ target, pixelSpacingM = 10, verdict, colormap, onTriage, onClose }) {
  const shouldReduceMotion = useReducedMotion();
  const canvasRef = useRef(null);
  useEffect(() => {
    renderChipThumb(canvasRef.current, target.band_1, COLOR_PALETTES[colormap]);
  }, [target, colormap]);
  const footprintW = Math.round(target.chip_cols * pixelSpacingM);
  const footprintH = Math.round(target.chip_rows * pixelSpacingM);

  return (
    <motion.div
      initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={shouldReduceMotion ? false : { opacity: 0, y: 6 }}
      className="console-panel p-5"
    >
      <div className="flex flex-col sm:flex-row items-start gap-4">
        <canvas
          ref={canvasRef}
          width={75}
          height={75}
          role="img"
          aria-label={`Zoomed SAR preview for target ${target.target_id}`}
          className="rounded-md border border-rule-2 shrink-0"
          style={{ imageRendering: 'pixelated', width: 112, height: 112 }}
        />

        <div className="flex-1 w-full">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="text-base font-semibold text-ink font-mono">{target.target_id}</h2>
              <p className="text-xs text-muted">Scene position ({target.center_row}, {target.center_col}) px</p>
            </div>
            <div className="flex items-center gap-2">
              {verdict && (
                <div className="text-right">
                  <p className={`text-base font-semibold ${verdict.predicted_class === 'ship' ? 'text-cool' : 'text-accent'}`}>
                    {verdict.predicted_class === 'ship' ? 'Ship' : 'Iceberg'}
                  </p>
                  <p className="num text-xs text-muted">{(verdict.confidence * 100).toFixed(1)}% confidence</p>
                </div>
              )}
              <button
                type="button"
                onClick={onClose}
                aria-label="Close target inspector"
                className="w-7 h-7 flex items-center justify-center rounded-md bg-paper-3 border border-rule text-muted hover:text-ink transition-colors cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
              >
                <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                  <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
                </svg>
              </button>
            </div>
          </div>

          {verdict?.needs_review === true && (
            <div className="mb-3 px-3 py-2 rounded-md bg-accent-soft border border-accent/35 text-accent text-xs flex items-center justify-between">
              <span className="font-semibold flex items-center gap-1.5">
                <svg className="w-4 h-4 shrink-0" fill="none" viewBox="0 0 24 24" stroke="currentColor" aria-hidden="true">
                  <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M12 9v2m0 4h.01m-6.938 4h13.856c1.54 0 2.502-1.667 1.732-3L13.732 4c-.77-1.333-2.694-1.333-3.464 0L3.34 16c-.77 1.333.192 3 1.732 3z" />
                </svg>
                Needs Analyst Review
              </span>
              <span className="num text-xs text-ink-2">
                Threshold {getReviewThreshold(verdict, verdict?.model_version || selectedModel)}
              </span>
            </div>
          )}
          {verdict?.needs_review === false && (
            <div className="mb-3 px-3 py-2 rounded-md bg-ok-soft border border-ok/35 text-ok text-xs flex items-center justify-between">
              <span className="font-semibold">Auto-Accepted</span>
              <span className="num text-xs text-ink-2">
                Threshold {getReviewThreshold(verdict, verdict?.model_version || selectedModel)}
              </span>
            </div>
          )}

          {verdict?.conformal && (
            <div className="mb-3 px-3 py-1.5 rounded-md bg-paper-3 border border-rule text-xs flex items-center justify-between gap-2">
              <span className="text-muted">Conformal set:</span>
              <span className={`font-mono font-semibold ${verdict.conformal.is_ambiguous ? 'text-accent' : 'text-ink'}`}>
                {verdict.conformal.prediction_set?.length === 1
                  ? `{${verdict.conformal.prediction_set[0]}}`
                  : '{Ship, Iceberg} — Escalate'}
              </span>
            </div>
          )}

          {verdict?.models && (
            <div className="mb-3 grid grid-cols-2 gap-2 text-xs bg-paper-3 border border-rule p-2.5 rounded-md">
              {Object.entries(verdict.models).map(([name, vote]) => (
                <div key={name}>
                  <span className="text-muted">{getVoteModelMeta(name).shortLabel}: </span>
                  <span className="num text-ink">{((vote?.probability_iceberg ?? 0) * 100).toFixed(1)}% ice</span>
                </div>
              ))}
            </div>
          )}

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-4">
            {[
              { label: 'CFAR SNR', value: `${target.cfar_snr_db.toFixed(1)} dB` },
              {
                label: 'Target size',
                value:
                  target.estimated_length_m != null
                    ? `${target.estimated_length_m.toFixed(0)} m (${target.estimated_area_m2 != null ? `${Math.round(target.estimated_area_m2).toLocaleString()} m²` : 'cluster'})`
                    : `${target.chip_rows}x${target.chip_cols} px`,
              },
              { label: 'Chip footprint', value: `${footprintH}x${footprintW} m (${pixelSpacingM.toFixed(1)} m/px)` },
              { label: 'Incidence angle', value: `${target.inc_angle.toFixed(1)}°` },
            ].map(({ label, value }) => (
              <div key={label} className="bg-paper-3 border border-rule rounded-md p-2.5">
                <p className="text-xs text-muted">{label}</p>
                <p className="num text-sm font-mono text-ink mt-0.5">{value}</p>
              </div>
            ))}
          </div>

          <button
            type="button"
            onClick={onTriage}
            className="btn-primary text-xs whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
          >
            <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M9 17v-2m3 2v-4m3 4v-6m2 10H7a2 2 0 01-2-2V5a2 2 0 012-2h5.586a1 1 0 01.707.293l5.414 5.414a1 1 0 01.293.707V19a2 2 0 01-2 2z" />
            </svg>
            <span>Inspect in workbench</span>
          </button>
        </div>
      </div>
    </motion.div>
  );
}
