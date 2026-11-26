import { useRef, useEffect, useState, useMemo, useCallback } from 'react';
import { bandsToFalseColor, channelToImageData } from '../colormap';

function ViridisLegendBar() {
  const ref = useRef(null);
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const ramp = new Float32Array(75 * 75);
    for (let y = 0; y < 75; y++) {
      for (let x = 0; x < 75; x++) {
        ramp[y * 75 + x] = x / 74;
      }
    }
    const imgData = channelToImageData(ramp);
    const off = document.createElement('canvas');
    off.width = 75;
    off.height = 75;
    off.getContext('2d').putImageData(imgData, 0, 0);
    const ctx = canvas.getContext('2d');
    ctx.drawImage(off, 0, 0, canvas.width, canvas.height);
  }, []);

  return (
    <canvas
      ref={ref}
      width={80}
      height={8}
      role="img"
      aria-label="Viridis intensity scale from low to high"
      className="w-20 h-2 rounded-sm border border-rule inline-block"
    />
  );
}

/**
 * Enhanced SAR Chip Canvas with zoom, pan, 10 m/px ruler, channel switching, and pixel inspection.
 */
export default function ChipCanvas({ band1, band2 }) {
  const canvasRef = useRef(null);
  const containerRef = useRef(null);

  const [viewMode, setViewMode] = useState('composite'); // 'composite' | 'hh' | 'hv' | 'ratio'
  const [hoverInfo, setHoverInfo] = useState(null);

  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [isPanning, setIsPanning] = useState(false);
  const [dragStart, setDragStart] = useState({ x: 0, y: 0 });

  const [rulerActive, setRulerActive] = useState(false);
  const [rulerPoints, setRulerPoints] = useState(null);
  const [isMeasuring, setIsMeasuring] = useState(false);
  const [showRulerTooltip, setShowRulerTooltip] = useState(false);

  const normalizedBands = useMemo(() => {
    if (!band1 || !band2) return null;

    const norm = (arr) => {
      let min = Infinity;
      let max = -Infinity;
      for (let i = 0; i < arr.length; i++) {
        if (arr[i] < min) min = arr[i];
        if (arr[i] > max) max = arr[i];
      }
      const range = max - min || 1;
      const res = new Float32Array(arr.length);
      for (let i = 0; i < arr.length; i++) {
        res[i] = (arr[i] - min) / range;
      }
      return res;
    };

    const ratio = new Float32Array(band1.length);
    for (let i = 0; i < band1.length; i++) {
      ratio[i] = band1[i] - band2[i];
    }

    return {
      hhNorm: norm(band1),
      hvNorm: norm(band2),
      ratioNorm: norm(ratio),
      ratioRaw: ratio,
    };
  }, [band1, band2]);

  useEffect(() => {
    if (!band1 || !band2 || !normalizedBands) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');

    let baseImage;
    if (viewMode === 'composite') {
      baseImage = bandsToFalseColor(band1, band2);
    } else if (viewMode === 'hh') {
      baseImage = channelToImageData(normalizedBands.hhNorm);
    } else if (viewMode === 'hv') {
      baseImage = channelToImageData(normalizedBands.hvNorm);
    } else {
      baseImage = channelToImageData(normalizedBands.ratioNorm);
    }

    const offscreen = document.createElement('canvas');
    offscreen.width = 75;
    offscreen.height = 75;
    offscreen.getContext('2d').putImageData(baseImage, 0, 0);

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    ctx.save();
    ctx.translate(canvas.width / 2 + pan.x, canvas.height / 2 + pan.y);
    ctx.scale(zoom, zoom);
    ctx.translate(-canvas.width / 2, -canvas.height / 2);

    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(offscreen, 0, 0, canvas.width, canvas.height);

    if (zoom >= 4) {
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.1)';
      ctx.lineWidth = 0.5 / zoom;
      const step = canvas.width / 75;
      for (let i = 0; i <= 75; i++) {
        ctx.beginPath();
        ctx.moveTo(i * step, 0);
        ctx.lineTo(i * step, canvas.height);
        ctx.stroke();

        ctx.beginPath();
        ctx.moveTo(0, i * step);
        ctx.lineTo(canvas.width, i * step);
        ctx.stroke();
      }
    }

    if (rulerPoints?.start && rulerPoints?.end) {
      const { start, end } = rulerPoints;
      const step = canvas.width / 75;
      const sx = (start.x + 0.5) * step;
      const sy = (start.y + 0.5) * step;
      const ex = (end.x + 0.5) * step;
      const ey = (end.y + 0.5) * step;

      ctx.strokeStyle = '#79b8ff';
      ctx.lineWidth = 2 / zoom;
      ctx.beginPath();
      ctx.moveTo(sx, sy);
      ctx.lineTo(ex, ey);
      ctx.stroke();

      const crossSize = 4 / zoom;
      [{ x: sx, y: sy }, { x: ex, y: ey }].forEach((pt) => {
        ctx.strokeStyle = '#f5b841';
        ctx.lineWidth = 1.5 / zoom;
        ctx.beginPath();
        ctx.arc(pt.x, pt.y, crossSize, 0, Math.PI * 2);
        ctx.stroke();
      });
    }

    ctx.restore();
  }, [band1, band2, normalizedBands, viewMode, zoom, pan, rulerPoints]);

  const clientToPixelCoords = useCallback(
    (clientX, clientY) => {
      const canvas = canvasRef.current;
      if (!canvas) return null;
      const rect = canvas.getBoundingClientRect();
      const rawX = clientX - rect.left;
      const rawY = clientY - rect.top;

      const cx = canvas.width / 2;
      const cy = canvas.height / 2;
      const transformedX = (rawX - cx - pan.x) / zoom + cx;
      const transformedY = (rawY - cy - pan.y) / zoom + cy;

      const px = Math.floor((transformedX / canvas.width) * 75);
      const py = Math.floor((transformedY / canvas.height) * 75);

      if (px >= 0 && px < 75 && py >= 0 && py < 75) {
        return { px, py };
      }
      return null;
    },
    [zoom, pan],
  );

  const handleMouseDown = (e) => {
    if (rulerActive) {
      const coords = clientToPixelCoords(e.clientX, e.clientY);
      if (coords) {
        setIsMeasuring(true);
        setRulerPoints({
          start: { x: coords.px, y: coords.py },
          end: { x: coords.px, y: coords.py },
        });
      }
    } else {
      setIsPanning(true);
      setDragStart({ x: e.clientX - pan.x, y: e.clientY - pan.y });
    }
  };

  const handleMouseMove = (e) => {
    const coords = clientToPixelCoords(e.clientX, e.clientY);
    if (coords && band1 && band2) {
      const idx = coords.py * 75 + coords.px;
      setHoverInfo({
        x: coords.px,
        y: coords.py,
        hh: band1[idx],
        hv: band2[idx],
      });
    } else {
      setHoverInfo(null);
    }

    if (rulerActive && isMeasuring && rulerPoints?.start && coords) {
      setRulerPoints((prev) => ({
        ...prev,
        end: { x: coords.px, y: coords.py },
      }));
    } else if (isPanning && !rulerActive) {
      setPan({
        x: e.clientX - dragStart.x,
        y: e.clientY - dragStart.y,
      });
    }
  };

  const handleMouseUp = () => {
    setIsPanning(false);
    setIsMeasuring(false);
  };

  const handleWheel = (e) => {
    e.preventDefault();
    const delta = e.deltaY < 0 ? 0.25 : -0.25;
    setZoom((prev) => Math.min(10.0, Math.max(1.0, parseFloat((prev + delta).toFixed(2)))));
  };

  const resetView = () => {
    setZoom(1.0);
    setPan({ x: 0, y: 0 });
    setRulerPoints(null);
  };

  const measurement = useMemo(() => {
    if (!rulerPoints?.start || !rulerPoints?.end) return null;
    const dx = rulerPoints.end.x - rulerPoints.start.x;
    const dy = rulerPoints.end.y - rulerPoints.start.y;
    const pixelDistance = Math.hypot(dx, dy);
    const lengthMeters = pixelDistance * 10.0;
    let heading = (Math.atan2(dy, dx) * 180) / Math.PI;
    if (heading < 0) heading += 360;

    return {
      pixels: pixelDistance.toFixed(1),
      meters: lengthMeters.toFixed(1),
      heading: heading.toFixed(0),
      dxMeters: (Math.abs(dx) * 10).toFixed(0),
      dyMeters: (Math.abs(dy) * 10).toFixed(0),
    };
  }, [rulerPoints]);

  if (!band1 || !band2) {
    return (
      <div className="chip-canvas-container flex items-center justify-center">
        <p className="text-muted text-sm">No chip loaded</p>
      </div>
    );
  }

  return (
    <div className="flex flex-col items-center gap-3 w-full">
      {/* Channel Selection & Ruler Toggle */}
      <div className="flex flex-wrap items-center justify-between gap-2 w-full max-w-[340px]">
        <div
          role="group"
          aria-label="Radar channel view"
          className="flex bg-paper-3 p-1 rounded-pill border border-rule gap-1 text-xs"
        >
          {[
            { id: 'composite', label: 'Composite' },
            { id: 'hh', label: 'HH' },
            { id: 'hv', label: 'HV' },
            { id: 'ratio', label: 'HH−HV' },
          ].map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setViewMode(tab.id)}
              className={`px-2.5 py-1 rounded-pill font-medium transition-colors duration-micro cursor-pointer ${viewMode === tab.id
                ? 'bg-cool-soft text-cool border border-rule-2'
                : 'text-muted hover:text-ink border border-transparent'
                }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        <button
          type="button"
          onClick={() => {
            const next = !rulerActive;
            setRulerActive(next);
            if (next) {
              setRulerPoints({ start: { x: 26, y: 26 }, end: { x: 49, y: 47 } });
            } else {
              setRulerPoints(null);
              setShowRulerTooltip(false);
            }
          }}
          title="Toggle target measurement ruler (10m/pixel scale)"
          className={`px-2.5 py-1 rounded-pill text-xs font-medium border transition-colors duration-micro flex items-center gap-1.5 cursor-pointer ${rulerActive
            ? 'bg-accent-soft border-accent text-accent'
            : 'bg-paper-3 border-rule text-muted hover:text-ink hover:border-rule-2'
            }`}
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
            <path strokeLinecap="round" strokeLinejoin="round" d="M3 13.125C3 12.504 3.504 12 4.125 12h2.25c.621 0 1.125.504 1.125 1.125v6.75C7.5 20.496 6.996 21 6.375 21h-2.25A1.125 1.125 0 013 19.875v-6.75zM9.75 8.625c0-.621.504-1.125 1.125-1.125h2.25c.621 0 1.125.504 1.125 1.125v11.25c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V8.625zM16.5 4.125c0-.621.504-1.125 1.125-1.125h2.25C20.496 3 21 3.504 21 4.125v15.75c0 .621-.504 1.125-1.125 1.125h-2.25a1.125 1.125 0 01-1.125-1.125V4.125z" />
          </svg>
          <span>{rulerActive ? 'Ruler active' : 'Ruler'}</span>
        </button>
      </div>

      {/* Canvas Container */}
      <div
        ref={containerRef}
        onWheel={handleWheel}
        className="chip-canvas-container relative group"
      >
        <canvas
          ref={canvasRef}
          role="img"
          aria-label={`SAR radar chip display, ${viewMode} visualization, 75x75 pixels at nominal 10m per pixel resolution`}
          width={300}
          height={300}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={() => {
            handleMouseUp();
            setHoverInfo(null);
          }}
          className={`w-full h-full ${rulerActive
            ? 'cursor-crosshair'
            : zoom > 1
              ? isPanning
                ? 'cursor-grabbing'
                : 'cursor-grab'
              : 'cursor-crosshair'
            }`}
        />

        {/* Zoom Controls */}
        <div className="absolute top-2 right-2 flex items-center gap-1 bg-paper-3 border border-rule rounded-pill p-0.5 text-xs">
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(1.0, parseFloat((z - 0.5).toFixed(1))))}
            className="w-6 h-6 flex items-center justify-center text-ink-2 hover:text-ink hover:bg-paper-2 rounded transition-colors duration-micro cursor-pointer"
            aria-label="Zoom out"
            title="Zoom out"
          >
            -
          </button>
          <span className="num text-xs text-cool px-1 font-medium">{zoom.toFixed(1)}×</span>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(10.0, parseFloat((z + 0.5).toFixed(1))))}
            className="w-6 h-6 flex items-center justify-center text-ink-2 hover:text-ink hover:bg-paper-2 rounded transition-colors duration-micro cursor-pointer"
            aria-label="Zoom in"
            title="Zoom in"
          >
            +
          </button>
          {(zoom > 1 || pan.x !== 0 || pan.y !== 0) && (
            <button
              type="button"
              onClick={resetView}
              className="px-1.5 h-6 flex items-center justify-center text-accent hover:text-ink hover:bg-paper-2 rounded text-[11px] transition-colors duration-micro cursor-pointer"
              title="Reset view"
            >
              Reset
            </button>
          )}
        </div>

        {/* Active Ruler Measurement Readout */}
        {rulerActive && measurement && (
          <div className="absolute bottom-2 left-2 right-2 bg-paper-3 border border-accent rounded-pill p-2.5 text-xs z-20">
            <div className="flex items-center justify-between text-accent font-medium mb-1">
              <div className="flex items-center gap-1.5">
                <span>Target extent</span>
                <div className="relative inline-flex items-center">
                  <button
                    type="button"
                    onClick={() => setShowRulerTooltip((v) => !v)}
                    onMouseEnter={() => setShowRulerTooltip(true)}
                    onMouseLeave={() => setShowRulerTooltip(false)}
                    onFocus={() => setShowRulerTooltip(true)}
                    onBlur={() => setShowRulerTooltip(false)}
                    aria-label="Measurement precision note"
                    className="w-4 h-4 rounded-full bg-accent-soft text-accent border border-rule-2 flex items-center justify-center text-[11px] cursor-help"
                  >
                    i
                  </button>
                  {showRulerTooltip && (
                    <div className="absolute bottom-full left-1/2 -translate-x-1/2 mb-2 w-60 p-2.5 rounded-pill bg-paper-2 border border-rule-2 text-xs text-ink-2 z-30 leading-snug pointer-events-none">
                      <p className="font-medium text-accent mb-1">Ruler precision note</p>
                      Approximate length from 10 m nominal pixel spacing, unadjusted for spatial resolution (~20 × 22 m) or true orbital heading.
                    </div>
                  )}
                </div>
              </div>
              <span className="num text-[11px] text-muted">10 m/px</span>
            </div>
            <div className="flex items-center justify-between text-ink-2 text-[11px] num">
              <span>Length {measurement.meters} m ({measurement.pixels} px)</span>
              <span>Heading {measurement.heading}°</span>
              <span>Box {measurement.dxMeters}×{measurement.dyMeters} m</span>
            </div>
          </div>
        )}
      </div>

      {/* Pixel Inspector HUD */}
      <div className="w-full text-center text-xs py-1.5 px-3 rounded-pill bg-paper-3 border border-rule min-h-[32px] flex items-center justify-between gap-2 max-w-[340px]">
        {hoverInfo ? (
          <div className="w-full flex items-center justify-between num">
            <span className="text-cool font-medium">X:{hoverInfo.x} Y:{hoverInfo.y}</span>
            <span className="text-ink-2">HH {hoverInfo.hh.toFixed(2)} dB</span>
            <span className="text-ink-2">HV {hoverInfo.hv.toFixed(2)} dB</span>
          </div>
        ) : (
          <span className="text-muted text-xs w-full text-center">
            {rulerActive ? 'Click and drag across target to measure meters' : 'Hover canvas to inspect pixel backscatter'}
          </span>
        )}
      </div>

      {/* Legend */}
      {viewMode === 'composite' ? (
        <div className="flex gap-4 items-center text-xs text-muted">
          <span>Red: HH</span>
          <span>Green: HV</span>
          <span>Blue: Ratio</span>
        </div>
      ) : (
        <div className="text-xs text-muted flex items-center gap-2">
          <span>Viridis scale: Low</span>
          <ViridisLegendBar />
          <span>High</span>
        </div>
      )}
    </div>
  );
}
