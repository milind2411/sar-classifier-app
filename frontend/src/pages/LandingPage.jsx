import { useState, useEffect, useRef } from 'react';
import { Link } from 'react-router-dom';
import useDocumentTitle from '../hooks/useDocumentTitle';
import { loadSampleChip } from '../api';
import { bandsToFalseColor } from '../colormap';
import { SAMPLE_DATASETS } from '../data/sampleDatasets';

const HERO_SPECIMENS = ['ship_1', 'iceberg_2', 'iceberg_1'];

function HeroChipSpecimen() {
  const [selectedId, setSelectedId] = useState('ship_1');
  const [modelMode, setModelMode] = useState('v3-lite');
  const [chipData, setChipData] = useState(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const canvasRef = useRef(null);

  const meta =
    SAMPLE_DATASETS.find((d) => d.id === selectedId) || SAMPLE_DATASETS[0];

  useEffect(() => {
    let mounted = true;
    setLoadFailed(false);
    loadSampleChip(selectedId)
      .then((data) => {
        if (mounted) setChipData(data);
      })
      .catch(() => {
        if (mounted) {
          setChipData(null);
          setLoadFailed(true);
        }
      });
    return () => {
      mounted = false;
    };
  }, [selectedId]);

  useEffect(() => {
    if (!canvasRef.current || !chipData?.band_1 || !chipData?.band_2) return;
    try {
      const imgData = bandsToFalseColor(chipData.band_1, chipData.band_2);
      const offscreen = document.createElement('canvas');
      offscreen.width = 75;
      offscreen.height = 75;
      offscreen.getContext('2d').putImageData(imgData, 0, 0);

      const ctx = canvasRef.current.getContext('2d');
      ctx.imageSmoothingEnabled = false;
      ctx.clearRect(0, 0, canvasRef.current.width, canvasRef.current.height);
      ctx.drawImage(
        offscreen,
        0,
        0,
        canvasRef.current.width,
        canvasRef.current.height,
      );
    } catch {
      // Leave clean canvas frame on decode failure
    }
  }, [chipData]);

  const isIceberg = meta.target_type === 'iceberg';

  return (
    <div className="console-panels">
      {/* Top Specimen Control Bar */}
      <div className="px-5 py-3 flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-1.5" role="group" aria-label="Select radar specimen">
          {HERO_SPECIMENS.map((id) => {
            const item = SAMPLE_DATASETS.find((d) => d.id === id);
            if (!item) return null;
            const active = selectedId === id;
            return (
              <button
                key={id}
                type="button"
                onClick={() => setSelectedId(id)}
                className={`px-3 py-1.5 rounded-pill text-sm font-medium border transition-colors duration-micro cursor-pointer ${active
                  ? 'bg-cool-soft text-cool border-rule-2'
                  : 'bg-paper text-muted border-rule hover:text-ink'
                  }`}
              >
                {item.target_type === 'ship'
                  ? 'Vessel'
                  : item.id === 'iceberg_1'
                    ? 'Marginal ice'
                    : 'Tabular ice'}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5 flex-wrap" role="group" aria-label="Preview model mode">
          {['v3-lite', 'v3', 'v2', 'v1'].map((mode) => (
            <button
              key={mode}
              type="button"
              onClick={() => setModelMode(mode)}
              className={`px-2.5 py-1 rounded-pill text-xs sm:text-sm font-medium border transition-colors duration-micro cursor-pointer ${
                modelMode === mode
                  ? mode === 'v1'
                    ? 'bg-paper text-cool border-rule-2'
                    : 'bg-accent-soft text-accent border-rule-2'
                  : 'bg-paper-3 text-muted border-rule hover:text-ink'
              }`}
            >
              {mode === 'v1' ? 'ResNet50 (v1)' : mode === 'v3-lite' ? 'Fast 4-Model (v3-lite)' : `Ensemble (${mode})`}
            </button>
          ))}
        </div>
      </div>

      {/* Center Observation Plate: Real 75x75 Canvas + Measured Telemetry */}
      <div className="p-5 grid grid-cols-1 sm:grid-cols-12 gap-5 items-center">
        <div className="sm:col-span-5 flex flex-col items-center gap-2">
          <div className="w-full max-w-[220px] aspect-square rounded-pill border border-rule bg-paper-3 overflow-hidden relative flex items-center justify-center">
            {chipData ? (
              <canvas
                ref={canvasRef}
                width={220}
                height={220}
                role="img"
                aria-label={`False-color SAR specimen for ${meta.title}`}
                className="w-full h-full block"
                style={{ imageRendering: 'pixelated' }}
              />
            ) : (
              <span className="text-sm text-muted px-4 text-center">
                {loadFailed
                  ? 'Connect backend or upload a chip in Workspace'
                  : 'Loading chip channels'}
              </span>
            )}
          </div>
          <span className="text-xs text-muted text-center">
            False-color HH, HV, difference composite
            {chipData?.is_synthetic ? ' · Simulated demo chip' : ''}
          </span>
        </div>

        <div className="sm:col-span-7 space-y-4">
          <div className="flex items-baseline justify-between gap-2 border-b border-rule pb-3">
            <div>
              <h3 className="text-lg font-medium text-ink">{meta.title}</h3>
              <p className="text-sm text-muted">{meta.scenario}</p>
            </div>
            <span
              className={`badge ${isIceberg ? 'badge-iceberg' : 'badge-ship'}`}
            >
              {isIceberg ? 'Iceberg' : 'Vessel'}
            </span>
          </div>

          <dl className="grid grid-cols-2 gap-x-4 gap-y-3 text-sm">
            <div>
              <dt className="text-muted">Radar grid</dt>
              <dd className="num text-ink mt-0.5">75 × 75 px</dd>
            </div>
            <div>
              <dt className="text-muted">Contrast (TCR)</dt>
              <dd className="num text-cool mt-0.5">+{meta.tcr_db.toFixed(1)} dB</dd>
            </div>
            <div>
              <dt className="text-muted">Incidence angle</dt>
              <dd className="num text-ink mt-0.5">
                {modelMode !== 'v1' ? (
                  <span className="text-muted">{meta.inc_angle.toFixed(1)}° (ignored)</span>
                ) : (
                  `${meta.inc_angle.toFixed(1)}°`
                )}
              </dd>
            </div>
            <div>
              <dt className="text-muted">Review &amp; conformal rule</dt>
              <dd className="num text-accent mt-0.5">
                {modelMode === 'v3-lite'
                  ? 'Threshold 0.87 + Conformal'
                  : modelMode === 'v3'
                    ? 'Threshold 0.84 + Conformal'
                    : modelMode === 'v2'
                      ? 'Threshold 0.825'
                      : 'Direct 0.50'}
              </dd>
            </div>
          </dl>

          <p className="text-sm text-ink-2 border-t border-rule pt-3">
            {meta.description}
          </p>
        </div>
      </div>

      {/* Bottom Foot Strip */}
      <div className="px-5 py-3 bg-paper-3 flex items-center justify-between gap-3 flex-wrap text-sm">
        <span className="text-muted">
          Upload any `.json` or `.npz` radar chip inside the workspace.
        </span>
        <Link to="/app" className="text-cool hover:text-ink font-medium transition-colors duration-micro">
          Inspect in workspace
        </Link>
      </div>
    </div>
  );
}

export default function LandingPage() {
  useDocumentTitle('SAR Vision: Ship vs. Iceberg Classifier');

  const pipelineStages = [
    {
      title: 'Dual-polarization backscatter',
      detail:
        'Optical sensors cannot penetrate polar cloud decks or winter darkness. Spaceborne C-band radar at 5.405 GHz records co-polarized HH and cross-polarized HV matrices across a 75 × 75 pixel window alongside satellite look angle θ.',
      spec: 'Sentinel-1 IW GRDH · 10 m/px',
    },
    {
      title: 'Adaptive Lee speckle filter',
      detail:
        'Multiplicative ocean clutter is suppressed with a 5 × 5 spatial Lee filter weighted by global image variance, preserving metallic double-bounce hull edges and glacial ice facets.',
      spec: '5 × 5 kernel · unclipped variance',
    },
    {
      title: 'Angle-free ensembles & conformal review',
      detail:
        'Default Fast 4-Model (v3-lite) and Hybrid 6-Model (v3) stack ConvNeXt-Tiny, DenseNet-121, raw/Lee CNNs, and 58-feature angle-free XGBoost via L2 logistic stacking with Mondrian conformal prediction sets ({Ship}, {Iceberg}, {Ship, Iceberg}) and calibrated human review gates.',
      spec: 'v3-lite (0.87) · v3 (0.84) · v4 CROMA offline benchmark',
    },
    {
      title: 'TensorFlow-free spatial attribution & CA-CFAR scenes',
      detail:
        'Compute native ONNX ConvNeXt Eigen-CAM spatial heatmaps and exact 58-feature XGBoost TreeSHAP attributions cleanly on CPU, run v1 incidence-angle sensitivity sweeps, or scan wide-area GeoTIFF / NPZ scenes via CA-CFAR prescreening.',
      spec: 'Eigen-CAM + TreeSHAP · CA-CFAR Scene ATR',
    },
  ];

  const architectureRows = [
    {
      model: 'Fast 4-Model (v3-lite · Default)',
      inputs: '75 × 75 raw dB + hybrid power (no θ)',
      diagnostics: 'ONNX Eigen-CAM + TreeSHAP + Mondrian conformal set',
      review: 'Human review below 0.87',
      latency: '~0.4 s (CPU)',
    },
    {
      model: 'Hybrid Ensemble (v3)',
      inputs: '75 × 75 raw + 7x7 Lee (ignores θ)',
      diagnostics: '6-model stack + Eigen-CAM + TreeSHAP + Conformal',
      review: 'Human review below 0.84',
      latency: '~0.8 s (CPU)',
    },
    {
      model: 'Ensemble (v2)',
      inputs: '75 × 75 image only (ignores θ)',
      diagnostics: 'EffNetV2-S + Small CNN votes, TTA spread',
      review: 'Human review below 0.825',
      latency: '100 to 250 ms',
    },
    {
      model: 'ResNet50 fusion (v1)',
      inputs: '75 × 75 [HH, HV, HH−HV] + θ',
      diagnostics: 'Angle sweep, XGBoost compare (optional TF Grad-CAM)',
      review: 'Direct 0.50 cutoff',
      latency: 'Under 50 ms',
    },
    {
      model: 'GLCM + XGBoost (v3)',
      inputs: '58 Haralick, clutter & raw morphology (no θ)',
      diagnostics: 'TreeSHAP & comparison baseline',
      review: 'L1 stack & compare input',
      latency: 'Under 20 ms',
    },
  ];

  return (
    <div className="space-y-24 py-6 md:py-12">
      {/* ── Section 1: Settled Hero ── */}
      <section aria-labelledby="hero-heading" className="grid grid-cols-1 lg:grid-cols-12 gap-12 items-center py-4 md:py-8">
        <div className="lg:col-span-5 space-y-6">
          <h1 id="hero-heading" className="text-ink">
            Ships or icebergs in satellite radar.
          </h1>
          <p className="lead">
            Sentinel-1 C-band classification combining spatial attribution with selective human review.
          </p>
          <div className="flex flex-wrap items-center gap-3 pt-2">
            <Link to="/app" className="btn-primary">
              Open workspace
            </Link>
            <Link to="/about" className="btn-quiet">
              Read technical notes
            </Link>
          </div>
          <p className="text-sm text-muted">
            Accepts Sentinel-1 SAR chips in JSON or NumPy archive format with zero login required.
          </p>
        </div>

        <div className="lg:col-span-7">
          <HeroChipSpecimen />
        </div>
      </section>

      {/* ── Section 2: Sticky Diptych (Feature Stack) ── */}
      <section aria-labelledby="pipeline-heading" className="border-t border-rule pt-16 sticky-stack">
        <div className="pane-sticky space-y-4">
          <h2 id="pipeline-heading" className="text-ink">
            From raw decibels to calibrated decisions.
          </h2>
          <p className="lead">
            Every chip follows the same physics-preserving sequence before either model assigns a target probability.
          </p>
          <div className="pt-2">
            <Link to="/about" className="text-cool hover:text-ink font-medium transition-colors duration-micro">
              Inspect full pipeline documentation
            </Link>
          </div>
        </div>

        <ol className="pane-scroll list-none p-0 m-0">
          {pipelineStages.map((stage, idx) => (
            <li
              key={stage.title}
              className="console-panel p-6 md:p-8 space-y-3"
            >
              <div className="flex items-baseline justify-between gap-4 border-b border-rule pb-3">
                <h3 className="text-ink">{stage.title}</h3>
                <span className="num text-sm text-muted shrink-0">
                  0{idx + 1}
                </span>
              </div>
              <p className="text-ink-2 text-base leading-relaxed">
                {stage.detail}
              </p>
              <div className="num text-sm text-cool pt-1">
                {stage.spec}
              </div>
            </li>
          ))}
        </ol>
      </section>

      {/* ── Section 3: Console Architecture Comparison Table ── */}
      <section aria-labelledby="models-heading" className="border-t border-rule pt-16 space-y-8">
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-end">
          <h2 id="models-heading" className="lg:col-span-7 text-ink">
            Four serving tiers and an angle-free texture baseline.
          </h2>
          <p className="lg:col-span-5 text-ink-2 text-base">
            Default to Fast 4-Model (v3-lite) for slim 512 MB cloud serving, or switch across Hybrid (v3), Lee Ensemble (v2), and ResNet50 (v1) inside chip, batch, or scene analysis.
          </p>
        </div>

        <div className="overflow-x-auto border-t border-rule">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-rule text-sm text-muted">
                <th scope="col" className="py-3.5 pr-6 font-medium">Model</th>
                <th scope="col" className="py-3.5 px-4 font-medium">Inputs</th>
                <th scope="col" className="py-3.5 px-4 font-medium">Explainability</th>
                <th scope="col" className="py-3.5 px-4 font-medium">Decision policy</th>
                <th scope="col" className="py-3.5 pl-4 font-medium text-right">CPU latency</th>
              </tr>
            </thead>
            <tbody>
              {architectureRows.map((row) => (
                <tr key={row.model} className="border-b border-rule text-base">
                  <td className="py-4 pr-6 font-medium text-ink whitespace-nowrap">
                    {row.model}
                  </td>
                  <td className="py-4 px-4 num text-sm text-ink-2">{row.inputs}</td>
                  <td className="py-4 px-4 text-sm text-muted">{row.diagnostics}</td>
                  <td className="py-4 px-4 text-sm text-accent">{row.review}</td>
                  <td className="py-4 pl-4 num text-sm text-cool text-right whitespace-nowrap">
                    {row.latency}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* ── Section 4: Evaluation Disclosure & Close ── */}
      <section
        aria-labelledby="evaluation-heading"
        className="bg-paper-3 border border-rule rounded-card p-8 md:p-12 space-y-8"
      >
        <div className="grid grid-cols-1 md:grid-cols-3 gap-8 border-b border-rule pb-8">
          <div className="space-y-1">
            <span className="num text-3xl md:text-4xl font-medium text-ink block">
              91.8%
            </span>
            <span className="text-sm text-muted block">
              v3-lite angle-grouped 5-fold CV accuracy (0.976 AUC)
            </span>
          </div>
          <div className="md:border-l md:border-rule md:pl-8 space-y-1">
            <span className="num text-3xl md:text-4xl font-medium text-cool block">
              97.3%
            </span>
            <span className="text-sm text-muted block">
              Accuracy on v3-lite chips accepted above the 0.87 threshold
            </span>
          </div>
          <div className="md:border-l md:border-rule md:pl-8 space-y-1">
            <span className="num text-3xl md:text-4xl font-medium text-accent block">
              82.9%
            </span>
            <span className="text-sm text-muted block">
              Accepted automatically with conformal uncertainty escalation
            </span>
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center">
          <div className="lg:col-span-8 space-y-2">
            <h2 id="evaluation-heading" className="text-2xl md:text-3xl font-medium text-ink">
              Evaluation boundaries
            </h2>
            <p className="text-base text-ink-2 leading-relaxed">
              Evaluated with coarse angle-grouped 5-fold nested CV on Statoil/C-CORE (N=1,604; no independent held-out test set): default v3-lite reaches 91.83% overall accuracy (0.976 AUC) and accepts 82.9% of chips at 97.29% selective accuracy, while v3 reaches 91.58% and the offline GPU CROMA benchmark (v4) reaches 92.14%.
            </p>
          </div>
          <div className="lg:col-span-4 flex flex-wrap lg:justify-end gap-3">
            <Link to="/app" className="btn-primary">
              Launch workspace
            </Link>
            <Link to="/scene" className="btn-quiet">
              Scan wide scenes
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
