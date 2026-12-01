import { useEffect, useMemo, useRef, useState } from 'react';
import { bandsToFalseColor } from '../colormap';

function formatFeatureName(raw) {
  return String(raw || '')
    .replace(/^glcm_/, 'GLCM ')
    .replace(/^lee7_/, 'Lee7 ')
    .replace(/_/g, ' ')
    .replace(/\bhh\b/gi, 'HH')
    .replace(/\bhv\b/gi, 'HV')
    .replace(/\btcr\b/gi, 'TCR')
    .replace(/\bpbr\b/gi, 'PBR');
}

export function computeEigenCamStats(eigencam) {
  const hm = eigencam?.heatmap;
  const flat = [];
  if (Array.isArray(hm)) {
    for (const entry of hm) {
      if (Array.isArray(entry)) {
        for (const v of entry) {
          const num = Number(v);
          if (Number.isFinite(num)) flat.push(num);
        }
      } else {
        const num = Number(entry);
        if (Number.isFinite(num)) flat.push(num);
      }
    }
  }

  if (flat.length > 0) {
    let rawMax = 0;
    for (const v of flat) {
      if (v > rawMax) rawMax = v;
    }
    const scale = rawMax > 1.001 ? 1 / rawMax : 1;
    let max = 0;
    let sum = 0;
    let hot = 0;
    for (const v of flat) {
      const norm = Math.max(0, Math.min(1, v * scale));
      if (norm > max) max = norm;
      if (norm >= 0.5) hot += 1;
      sum += norm;
    }
    const mean = sum / flat.length;
    return {
      max,
      mean,
      meanPct: mean * 100,
      hotspotPct: (hot / flat.length) * 100,
    };
  }

  const backendFocus = Number(eigencam?.active_focus_pct);
  const backendMeanPct = Number(eigencam?.mean_activation_pct);
  if (Number.isFinite(backendFocus) && Number.isFinite(backendMeanPct)) {
    return {
      max: backendMeanPct > 0 ? 1 : 0,
      mean: backendMeanPct / 100,
      meanPct: backendMeanPct,
      hotspotPct: backendFocus,
    };
  }

  return { max: 0, mean: 0, meanPct: 0, hotspotPct: 0 };
}

export default function ExplainV3Panel({
  explainData,
  band1,
  band2,
  loading,
  onCompute,
  onReset,
}) {
  const baseCanvasRef = useRef(null);
  const [overlayOpacity, setOverlayOpacity] = useState(0.85);
  const [viewMode, setViewMode] = useState('overlay'); // 'overlay' | 'heatmap' | 'radar'

  useEffect(() => {
    const canvas = baseCanvasRef.current;
    if (!canvas || !band1 || !band2) return;
    try {
      const imgData = bandsToFalseColor(band1, band2);
      const offscreen = document.createElement('canvas');
      offscreen.width = 75;
      offscreen.height = 75;
      offscreen.getContext('2d').putImageData(imgData, 0, 0);

      const ctx = canvas.getContext('2d');
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);
    } catch {
      // Ignore canvas failure on synthetic incomplete buffers
    }
  }, [band1, band2, explainData]);

  const camStats = useMemo(() => computeEigenCamStats(explainData?.eigencam), [explainData]);

  const shapBars = useMemo(() => {
    const ts = explainData?.tree_shap;
    if (!ts) return { rows: [], maxAbs: 1 };
    const seen = new Set();
    const combined = [];
    for (const item of [...(ts.top_positive || []).slice(0, 5), ...(ts.top_negative || []).slice(0, 5)]) {
      if (!seen.has(item.feature)) {
        seen.add(item.feature);
        combined.push(item);
      }
    }
    combined.sort((a, b) => Math.abs(b.shap_value) - Math.abs(a.shap_value));
    const sliced = combined.slice(0, 10);
    const maxAbs = Math.max(0.01, ...sliced.map((d) => Math.abs(d.shap_value)));
    return { rows: sliced, maxAbs };
  }, [explainData]);

  if (!explainData) {
    return (
      <div className="space-y-4">
        <div className="p-3 rounded-pill bg-paper-3 border border-rule text-xs text-muted flex items-center justify-between flex-wrap gap-2">
          <span>
            <strong className="text-ink-2 font-medium">TensorFlow-free v3 Explainability:</strong> ConvNeXt-Tiny ONNX Eigen-CAM + 58-feature XGBoost TreeSHAP.
          </span>
          <span className="num text-cool font-mono">~50 ms CPU · zero TF</span>
        </div>

        <div className="py-8 text-center space-y-3">
          <div className="max-w-md mx-auto space-y-1">
            <h4 className="text-sm font-medium text-ink">
              Inspect Native v3 Spatial &amp; Physical Attribution
            </h4>
            <p className="text-xs text-muted leading-relaxed">
              Extracts rank-1 SVD Eigen-CAM spatial hotspots from the ConvNeXt-Tiny ONNX backbone alongside exact Shapley feature contributions from the angle-free XGBoost branch.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onCompute({ bypassCache: false })}
            disabled={loading}
            className="btn-primary text-xs"
          >
            {loading ? 'Computing Eigen-CAM + TreeSHAP…' : 'Explain v3 prediction'}
          </button>
        </div>
      </div>
    );
  }

  const { tree_shap: treeShap, eigencam } = explainData;

  return (
    <div className="space-y-4">
      {/* Header strip */}
      <div className="p-3 rounded-pill bg-paper-3 border border-rule text-xs flex items-center justify-between flex-wrap gap-2">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="font-medium text-ink-2">Native v3 Explainability</span>
          <span className="badge text-cool font-mono">
            Eigen-CAM {eigencam.latency_ms?.toFixed?.(1) ?? eigencam.latency_ms} ms
          </span>
          <span className="badge text-accent font-mono">
            TreeSHAP {treeShap.latency_ms?.toFixed?.(1) ?? treeShap.latency_ms} ms
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => onCompute({ bypassCache: true })}
            disabled={loading}
            className="btn-quiet text-xs min-h-[28px] px-2.5"
          >
            Refresh
          </button>
          {onReset && (
            <button type="button" onClick={onReset} className="btn-quiet text-xs min-h-[28px] px-2.5">
              Reset
            </button>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {/* Left: ONNX Eigen-CAM Radar Overlay */}
        <div className="bg-paper-3 border border-rule rounded-md p-4 space-y-3 min-w-0">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="min-w-0">
              <h4 className="text-sm font-medium text-ink">ConvNeXt-Tiny Eigen-CAM</h4>
              <p className="text-[11px] text-muted font-mono truncate max-w-[260px]" title={eigencam.layer_used}>
                Rank-1 SVD ({eigencam.spatial_shape ? `${eigencam.spatial_shape[2]}x${eigencam.spatial_shape[3]} -> 75x75` : '4x4 -> 75x75'})
              </p>
            </div>
            <div className="flex items-center p-0.5 bg-paper-2 border border-rule rounded text-[11px]">
              {[
                { id: 'overlay', label: 'Overlay' },
                { id: 'heatmap', label: 'CAM only' },
                { id: 'radar', label: 'SAR only' },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setViewMode(opt.id)}
                  className={`px-2 py-0.5 rounded cursor-pointer transition-colors ${viewMode === opt.id ? 'bg-cool-soft text-cool font-medium' : 'text-muted hover:text-ink'
                    }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="flex flex-col sm:flex-row xl:flex-col items-center xl:items-stretch gap-4 min-w-0">
            <div className="relative w-[200px] h-[200px] rounded-md border border-rule-2 bg-paper overflow-hidden shrink-0 mx-auto sm:mx-0 xl:mx-auto">
              <canvas
                ref={baseCanvasRef}
                width={200}
                height={200}
                role="img"
                aria-label="Sentinel-1 false-color SAR chip base layer"
                className="w-full h-full block"
                style={{
                  imageRendering: 'pixelated',
                  opacity: viewMode === 'heatmap' ? 0.15 : 1,
                }}
              />
              {viewMode !== 'radar' && eigencam.overlay_png_base64 && (
                <img
                  src={eigencam.overlay_png_base64}
                  alt="ConvNeXt ONNX Eigen-CAM spatial salience overlay"
                  className="absolute inset-0 w-full h-full pointer-events-none"
                  style={{
                    imageRendering: 'bilinear',
                    opacity: viewMode === 'heatmap' ? 1 : overlayOpacity,
                  }}
                />
              )}
            </div>

            <div className="min-w-0 flex-1 w-full space-y-2.5 text-xs">
              <div>
                <div className="flex justify-between text-muted mb-1">
                  <label htmlFor="eigencam-opacity">Overlay opacity</label>
                  <span className="num font-mono text-ink">{Math.round(overlayOpacity * 100)}%</span>
                </div>
                <input
                  id="eigencam-opacity"
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={overlayOpacity}
                  onChange={(e) => setOverlayOpacity(Number(e.target.value))}
                  className="w-full h-1.5 cursor-pointer"
                />
              </div>

              <dl className="grid grid-cols-2 gap-2 m-0 min-w-0">
                <div className="min-w-0 p-2.5 rounded bg-paper-2 border border-rule">
                  <dt className="text-[11px] text-muted leading-snug break-words">Active focus area</dt>
                  <dd className="num text-sm font-semibold text-ink mt-0.5">
                    {camStats.hotspotPct.toFixed(1)}%
                  </dd>
                </div>
                <div className="min-w-0 p-2.5 rounded bg-paper-2 border border-rule">
                  <dt className="text-[11px] text-muted leading-snug break-words">Mean activation</dt>
                  <dd className="num text-sm font-semibold text-cool mt-0.5">
                    {camStats.meanPct.toFixed(1)}%
                  </dd>
                </div>
                <div className="min-w-0 p-2.5 rounded bg-paper-2 border border-rule col-span-2">
                  <dt className="text-[11px] text-muted leading-snug break-words">ConvNeXt raw logit</dt>
                  <dd className="num text-sm font-mono text-ink mt-0.5">
                    {eigencam.convnext_raw_logit != null
                      ? `${eigencam.convnext_raw_logit >= 0 ? '+' : ''}${eigencam.convnext_raw_logit.toFixed(3)}`
                      : 'N/A'}
                  </dd>
                </div>
              </dl>
            </div>
          </div>
        </div>

        {/* Right: XGBoost TreeSHAP Diverging Bar Chart */}
        <div className="bg-paper-3 border border-rule rounded-md p-4 space-y-3">
          <div className="flex items-start justify-between gap-2 flex-wrap">
            <div>
              <h4 className="text-sm font-medium text-ink">XGBoost TreeSHAP Drivers</h4>
              <p className="text-[11px] text-muted">
                Exact log-odds pushes: <span className="text-cool font-medium">&larr; Ship</span> vs{' '}
                <span className="text-accent font-medium">Iceberg &rarr;</span>
              </p>
            </div>
            <div className="text-right font-mono text-[11px] text-ink-2">
              <div>
                Margin:{' '}
                <span className="num text-ink font-semibold">
                  {treeShap.raw_margin >= 0 ? '+' : ''}
                  {treeShap.raw_margin.toFixed(3)}
                </span>
              </div>
              <div className="text-muted">
                Bias {treeShap.base_bias.toFixed(3)} &rarr; {(treeShap.shap_probability * 100).toFixed(1)}%
              </div>
            </div>
          </div>

          <div className="space-y-2 pt-1">
            {shapBars.rows.map((row) => {
              const isIcebergPush = row.shap_value >= 0;
              const pct = Math.min(100, (Math.abs(row.shap_value) / shapBars.maxAbs) * 100);
              return (
                <div key={row.feature} className="space-y-0.5 text-[11px]">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-ink-2 truncate" title={`${row.feature} = ${row.value.toFixed(4)}`}>
                      {formatFeatureName(row.feature)}{' '}
                      <span className="text-muted num font-mono">({row.value.toFixed(2)})</span>
                    </span>
                    <span
                      className={`num font-mono font-medium shrink-0 ${isIcebergPush ? 'text-accent' : 'text-cool'
                        }`}
                    >
                      {isIcebergPush ? '+' : ''}
                      {row.shap_value.toFixed(3)}
                    </span>
                  </div>

                  {/* Diverging bidirectional track around exact center zero-axis */}
                  <div className="grid grid-cols-2 h-2 bg-paper-2 border border-rule rounded-sm overflow-hidden">
                    <div className="flex justify-end border-r border-rule-2">
                      {!isIcebergPush && (
                        <div
                          className="h-full bg-cool"
                          style={{ width: `${Math.max(4, pct).toFixed(1)}%` }}
                        />
                      )}
                    </div>
                    <div className="flex justify-start">
                      {isIcebergPush && (
                        <div
                          className="h-full bg-accent"
                          style={{ width: `${Math.max(4, pct).toFixed(1)}%` }}
                        />
                      )}
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
}
