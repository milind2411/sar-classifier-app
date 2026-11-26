import { useRef, useEffect, useState, useMemo, useCallback } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import { heatmapToImageData } from '../colormap';
import SplitCurtainViewer from './SplitCurtainViewer';

function HeatmapLegendBar({ colormap }) {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ramp = Array.from({ length: 75 }, () =>
      Array.from({ length: 75 }, (_, x) => x / 74),
    );
    const imgData = heatmapToImageData(ramp, colormap);
    const off = document.createElement('canvas');
    off.width = 75;
    off.height = 75;
    off.getContext('2d').putImageData(imgData, 0, 0);
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  }, [colormap]);

  return (
    <canvas
      ref={ref}
      width={300}
      height={8}
      role="img"
      aria-label={`Grad-CAM ${colormap} attention colorbar from 0% to 100%`}
      className="w-full h-2 rounded-sm border border-rule bg-paper-3 block"
    />
  );
}

/**
 * Dedicated Grad-CAM Explainability Panel.
 */
export default function GradCamPanel({
  heatmap,
  band1,
  band2,
  layerName = 'conv3_block4_3_conv',
  predictedClass = 'ship',
  confidence = 0.99,
  onClose,
}) {
  const canvasRef = useRef(null);
  const [colormap, setColormap] = useState('turbo'); // 'turbo' | 'inferno' | 'jet'
  const [smooth, setSmooth] = useState(false);
  const [mode, setMode] = useState('standalone'); // 'standalone' | 'curtain'
  const [hoverInfo, setHoverInfo] = useState(null);

  const stats = useMemo(() => {
    if (!heatmap) return { min: 0, max: 0, mean: 0 };
    let min = Infinity;
    let max = -Infinity;
    let sum = 0;
    let count = 0;
    for (let y = 0; y < heatmap.length; y++) {
      for (let x = 0; x < heatmap[y].length; x++) {
        const v = heatmap[y][x];
        if (v < min) min = v;
        if (v > max) max = v;
        sum += v;
        count++;
      }
    }
    return {
      min,
      max,
      mean: count > 0 ? sum / count : 0,
    };
  }, [heatmap]);

  useEffect(() => {
    if (!heatmap) return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const imgData = heatmapToImageData(heatmap, colormap);

    const offscreen = new OffscreenCanvas(75, 75);
    offscreen.getContext('2d').putImageData(imgData, 0, 0);

    ctx.imageSmoothingEnabled = smooth;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);
  }, [heatmap, colormap, smooth]);

  const handleMouseMove = useCallback(
    (e) => {
      const canvas = canvasRef.current;
      if (!canvas || !heatmap) return;
      const rect = canvas.getBoundingClientRect();
      const clientX = e.clientX - rect.left;
      const clientY = e.clientY - rect.top;

      const scaleX = 75 / rect.width;
      const scaleY = 75 / rect.height;
      const x = Math.max(0, Math.min(74, Math.floor(clientX * scaleX)));
      const y = Math.max(0, Math.min(74, Math.floor(clientY * scaleY)));

      const val = heatmap[y]?.[x] ?? 0;
      setHoverInfo({ x, y, val });
    },
    [heatmap],
  );

  const handleMouseLeave = useCallback(() => {
    setHoverInfo(null);
  }, []);

  if (!heatmap) return null;

  const isIceberg = predictedClass === 'iceberg';
  const shouldReduceMotion = useReducedMotion();

  return (
    <motion.div
      initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
      transition={{ duration: 0.22 }}
      className="console-panel p-5 space-y-4"
    >
      {/* Header */}
      <div className="flex items-start justify-between gap-2">
        <div>
          <div className="flex items-center gap-2 flex-wrap">
            <h2 className="text-base font-medium text-ink">Grad-CAM spatial attention</h2>
            <code className="badge font-mono text-cool">{layerName}</code>
          </div>
          <p className="text-muted text-xs mt-0.5">
            Explaining predicted{' '}
            <span className={isIceberg ? 'text-accent font-medium' : 'text-cool font-medium'}>
              {isIceberg ? 'Iceberg' : 'Ship'}
            </span>{' '}
            (<span className="num">{((confidence || 0) * 100).toFixed(1)}%</span> confidence)
          </p>
        </div>
        {onClose && (
          <button
            type="button"
            onClick={onClose}
            aria-label="Dismiss Grad-CAM"
            className="text-muted hover:text-ink transition-colors duration-micro p-1.5 rounded-pill hover:bg-paper-3 cursor-pointer"
            title="Dismiss Grad-CAM"
          >
            <svg
              className="w-4 h-4"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <line x1="18" y1="6" x2="6" y2="18" />
              <line x1="6" y1="6" x2="18" y2="18" />
            </svg>
          </button>
        )}
      </div>

      {/* Control Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        {band1 && band2 && (
          <div className="flex items-center gap-1 bg-paper-3 p-1 rounded-pill border border-rule">
            <button
              type="button"
              onClick={() => setMode('standalone')}
              className={`px-2.5 py-1 rounded-pill font-medium transition-colors duration-micro cursor-pointer ${
                mode === 'standalone'
                  ? 'bg-cool-soft text-cool'
                  : 'text-muted hover:text-ink'
              }`}
            >
              Standalone CAM
            </button>
            <button
              type="button"
              onClick={() => setMode('curtain')}
              className={`px-2.5 py-1 rounded-pill font-medium transition-colors duration-micro cursor-pointer ${
                mode === 'curtain'
                  ? 'bg-accent-soft text-accent'
                  : 'text-muted hover:text-ink'
              }`}
            >
              Split-curtain wipe
            </button>
          </div>
        )}

        <div className="flex items-center gap-1 bg-paper-3 p-1 rounded-pill border border-rule">
          {[
            { id: 'turbo', label: 'Turbo' },
            { id: 'inferno', label: 'Inferno' },
            { id: 'jet', label: 'Jet' },
          ].map((cm) => (
            <button
              key={cm.id}
              type="button"
              onClick={() => setColormap(cm.id)}
              className={`px-2.5 py-1 rounded-pill font-medium transition-colors duration-micro cursor-pointer ${
                colormap === cm.id
                  ? 'bg-paper-2 text-ink border border-rule-2'
                  : 'text-muted hover:text-ink border border-transparent'
              }`}
            >
              {cm.label}
            </button>
          ))}
        </div>

        {mode === 'standalone' && (
          <button
            type="button"
            onClick={() => setSmooth((prev) => !prev)}
            className={`px-2.5 py-1 rounded-pill border transition-colors duration-micro cursor-pointer ${
              smooth
                ? 'bg-paper-2 text-ink border-rule-2'
                : 'bg-paper-3 text-muted border-rule hover:text-ink'
            }`}
          >
            {smooth ? 'Contour' : '75 × 75 grid'}
          </button>
        )}
      </div>

      {/* Canvas & Scale */}
      <div className="flex flex-col items-center gap-2.5">
        {mode === 'curtain' && band1 && band2 ? (
          <SplitCurtainViewer
            band1={band1}
            band2={band2}
            gradcamHeatmap={heatmap}
            colormap={colormap}
          />
        ) : (
          <div className="flex flex-col items-center gap-2">
            <div className="chip-canvas-container relative">
              <canvas
                ref={canvasRef}
                role="img"
                aria-label={`Grad-CAM spatial attention heatmap for predicted ${predictedClass}, using ${colormap} colormap`}
                width={300}
                height={300}
                onMouseMove={handleMouseMove}
                onMouseLeave={handleMouseLeave}
                className="w-full h-full cursor-crosshair"
              />
            </div>

            <div className="w-full max-w-[300px] text-center text-xs py-1 px-2.5 rounded-pill bg-paper-3 border border-rule min-h-[28px] flex items-center justify-center">
              {hoverInfo ? (
                <span className="num text-ink-2">
                  X:{hoverInfo.x} Y:{hoverInfo.y} · Attention:{' '}
                  <strong className="text-cool">{(hoverInfo.val * 100).toFixed(1)}%</strong>
                </span>
              ) : (
                <span className="text-muted">Hover heatmap to inspect pixel attention</span>
              )}
            </div>
          </div>
        )}

        <div className="w-full max-w-[300px] space-y-1">
          <HeatmapLegendBar colormap={colormap} />
          <div className="flex justify-between num text-[11px] text-muted">
            <span>0% background</span>
            <span>50%</span>
            <span>100% peak</span>
          </div>
        </div>
      </div>

      {/* Activation Metrics */}
      <dl className="console-panels grid-cols-2 text-center m-0">
        <div className="p-3">
          <dt className="text-xs text-muted">Peak activation</dt>
          <dd className="num text-lg font-medium text-cool mt-0.5">
            {(stats.max * 100).toFixed(1)}%
          </dd>
        </div>
        <div className="p-3">
          <dt className="text-xs text-muted">Mean activation</dt>
          <dd className="num text-lg font-medium text-ink mt-0.5">
            {(stats.mean * 100).toFixed(1)}%
          </dd>
        </div>
      </dl>

      <div className="p-3 rounded-pill bg-paper-3 border border-rule text-xs text-ink-2 leading-relaxed">
        {isIceberg ? (
          <span>
            <strong className="text-ink font-medium">Iceberg attribution:</strong> Gradient highlights broad volumetric backscatter and rough surface edges characteristic of glacial ice.
          </span>
        ) : (
          <span>
            <strong className="text-ink font-medium">Ship attribution:</strong> Gradient focuses on concentrated corner reflections from the metallic superstructure against surrounding sea clutter.
          </span>
        )}
      </div>
    </motion.div>
  );
}
