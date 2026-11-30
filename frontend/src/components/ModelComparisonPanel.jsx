import { motion, useReducedMotion } from 'framer-motion';

/**
 * ModelComparisonPanel renders the multi-model comparison output from
 * POST /api/predict/compare.
 *
 * Props:
 *   data    ModelComparisonOutput (resnet, xgboost, consensus, texture_highlights, top_classical_features)
 *   onClose () => void
 */

const FEATURE_META = {
  hv_peak_to_mean: { label: 'HV Peak-to-Mean', tip: 'Cross-pol peak intensity relative to chip background mean' },
  glcm_hh_correlation_d2: { label: 'HH GLCM Correlation d=2', tip: 'Linear dependency of HH grey-levels across 2-pixel spacing' },
  hv_max: { label: 'HV Peak Backscatter', tip: 'Maximum cross-pol backscatter amplitude (dB) on Lee-filtered HV' },
  glcm_hv_energy_d2: { label: 'HV GLCM Energy d=2', tip: 'Spatial uniformity of cross-pol backscatter at 2-pixel spacing' },
  raw_pbr_hv: { label: 'Raw HV Peak-to-Background', tip: 'Unfiltered HV target peak above outer clutter annulus mean (dB)' },
  hv_kurt: { label: 'HV Kurtosis', tip: 'Tail extremity of HV distribution — sharp target spikes from superstructures' },
  glcm_hv_energy_d1: { label: 'HV GLCM Energy d=1', tip: 'Texture homogeneity of cross-pol backscatter at 1-pixel spacing' },
  raw_pbr_hh: { label: 'Raw HH Peak-to-Background', tip: 'Unfiltered HH target peak above outer clutter annulus mean (dB)' },
  raw_tcr_db: { label: 'Raw Linear TCR (dB)', tip: 'Target-to-clutter contrast ratio in linear power domain (25x25 vs annulus)' },
  lee7_atten_hh_db: { label: 'Lee Peak Attenuation (HH)', tip: 'dB drop between raw HH peak and 7x7 Lee-filtered peak (sharp ship indicator)' },
  morph_area: { label: 'Target Footprint Area', tip: 'Connected-component pixel area above clutter mean + 3 sigma in raw HH' },
  hh_glcm_energy_d2: { label: 'HH GLCM Energy d=2', tip: 'Textural uniformity in HH at 2-pixel distance. Higher = smoother (ice). Lower = chaotic (vessel deck).' },
  hh_glcm_energy_d1: { label: 'HH GLCM Energy d=1', tip: 'Textural uniformity at 1-pixel distance. Ships show lower energy due to complex metal structures.' },
  hh_skewness: { label: 'HH Skewness', tip: 'Asymmetry of HH backscatter distribution. Positive skew = bright corner reflectors (metallic ships).' },
  hv_kurtosis: { label: 'HV Kurtosis', tip: 'Peakedness of HV distribution. High kurtosis = rare bright spikes from vessel superstructures.' },
  hv_glcm_contrast_d2: { label: 'HV GLCM Contrast d=2', tip: 'Local HV intensity variation at 2px. High contrast = complex texture (ships). Low = uniform (ice).' },
  hh_peak_to_mean: { label: 'HH Peak-to-Mean', tip: 'Max / mean HH backscatter ratio. Large ratio = intense specular reflection from metallic hull.' },
  inc_angle: { label: 'Incidence Angle', tip: 'Satellite look angle (deg). Near range (30 deg) increases clutter; far range (46 deg) reduces specular reflection.' },
};

function ProbBar({ prob, isIceberg }) {
  const clamped = Math.max(0, Math.min(1, Number(prob) || 0));
  return (
    <div className="space-y-1">
      <div className="flex justify-between text-xs text-muted">
        <span>Ship</span>
        <span>Iceberg</span>
      </div>
      <div className="h-2 bg-paper-3 border border-rule rounded-full overflow-hidden">
        <div
          className={`h-full w-full origin-left transition-transform duration-300 motion-reduce:transition-none ${isIceberg ? 'bg-accent' : 'bg-cool'
            }`}
          style={{ transform: `scaleX(${clamped})` }}
        />
      </div>
    </div>
  );
}

function FeatureBar({ value, max }) {
  const ratio = Math.min(Math.abs(value) / (max || 1), 1);
  const isNeg = value < 0;
  return (
    <div className="h-1.5 bg-paper-3 border border-rule rounded-full overflow-hidden">
      <div
        className={`h-full w-full origin-left ${isNeg ? 'bg-accent' : 'bg-cool'}`}
        style={{ transform: `scaleX(${ratio})` }}
      />
    </div>
  );
}

function ModelCard({ model, accentClass, borderClass }) {
  const isIceberg = model.predicted_class === 'iceberg';
  const pct = (model.confidence * 100).toFixed(1);
  const prob = (model.probability_iceberg * 100).toFixed(1);

  return (
    <div className={`console-panel p-5 border-l-4 ${borderClass} space-y-4`}>
      <div className="flex items-start justify-between gap-2">
        <div>
          <h3 className="text-base font-semibold text-ink leading-tight">{model.model_name}</h3>
          <p className={`text-xs mt-0.5 ${accentClass}`}>
            {model.model_type === 'deep_learning' ? 'Deep learning' : 'Classical ML'}
          </p>
        </div>
        <span className={isIceberg ? 'badge-iceberg' : 'badge-ship'}>
          {isIceberg ? 'Iceberg' : 'Ship'}
        </span>
      </div>

      <div className="grid grid-cols-2 gap-3">
        <div className="bg-paper-3 border border-rule rounded-md p-3">
          <div className={`num text-xl font-semibold ${isIceberg ? 'text-accent' : 'text-cool'}`}>
            {pct}%
          </div>
          <div className="text-xs text-muted mt-0.5">Confidence</div>
        </div>
        <div className="bg-paper-3 border border-rule rounded-md p-3">
          <div className="num text-xl font-semibold text-ink">{prob}%</div>
          <div className="text-xs text-muted mt-0.5">P(Iceberg)</div>
        </div>
      </div>

      <ProbBar prob={model.probability_iceberg} isIceberg={isIceberg} />

      <div className="flex justify-end">
        <span className="px-2 py-0.5 rounded bg-paper-3 border border-rule text-muted text-xs num">
          {model.latency_ms.toFixed(1)} ms
        </span>
      </div>
    </div>
  );
}

function ConsensusBanner({ consensus }) {
  const { agreement, consensus_class, confidence_delta, lead_model } = consensus;
  const isAgreed = agreement;
  const deltaRatio = Math.min(Math.max(confidence_delta * 2, 0), 1);

  return (
    <div
      className={`rounded-md border px-5 py-4 bg-paper-2 ${isAgreed ? 'border-ok/40' : 'border-accent/40'
        }`}
    >
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2.5">
          <div
            className={`w-8 h-8 rounded-md flex items-center justify-center ${isAgreed ? 'bg-ok-soft text-ok' : 'bg-accent-soft text-accent'
              }`}
          >
            {isAgreed ? (
              <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <polyline points="20 6 9 17 4 12" />
              </svg>
            ) : (
              <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z" />
                <line x1="12" y1="9" x2="12" y2="13" />
                <line x1="12" y1="17" x2="12.01" y2="17" />
              </svg>
            )}
          </div>
          <div>
            <p className={`text-sm font-semibold ${isAgreed ? 'text-ok' : 'text-accent'}`}>
              {isAgreed
                ? `Models agree: ${consensus_class === 'iceberg' ? 'Iceberg' : 'Ship'}`
                : 'Models disagree'}
            </p>
            <p className="text-xs text-muted mt-0.5">
              Lead model: <span className="text-ink-2">{lead_model}</span>
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="text-xs text-muted">Confidence gap</span>
          <span
            className={`num text-sm font-semibold ${confidence_delta < 0.1 ? 'text-ok' : confidence_delta < 0.25 ? 'text-accent' : 'text-bad'
              }`}
          >
            {(confidence_delta * 100).toFixed(1)}%
          </span>
        </div>
      </div>

      <div className="mt-3">
        <div className="h-1.5 bg-paper-3 border border-rule rounded-full overflow-hidden">
          <div
            className={`h-full w-full origin-left transition-transform duration-300 motion-reduce:transition-none ${confidence_delta < 0.1 ? 'bg-ok' : confidence_delta < 0.25 ? 'bg-accent' : 'bg-bad'
              }`}
            style={{ transform: `scaleX(${deltaRatio})` }}
          />
        </div>
        <div className="flex justify-between text-xs text-muted mt-1">
          <span>0% (agreement)</span>
          <span>50%+ (large difference)</span>
        </div>
      </div>
    </div>
  );
}

function TextureInspector({ features }) {
  const entries = Object.entries(features);
  const absVals = entries.map(([, v]) => Math.abs(v));
  const maxVal = Math.max(...absVals, 1);

  return (
    <div className="console-panel p-5">
      <h3 className="text-sm font-semibold text-ink mb-4">
        Radar texture features (GLCM + clutter)
      </h3>
      <div className="space-y-3">
        {entries.map(([key, value]) => {
          const meta = FEATURE_META[key] || { label: key, tip: '' };
          return (
            <div key={key} title={meta.tip} className="space-y-1 cursor-help">
              <div className="flex justify-between items-center">
                <span className="text-xs text-ink-2 font-medium">{meta.label}</span>
                <span className="text-xs font-mono num text-ink ml-2 shrink-0">
                  {typeof value === 'number' && value % 1 !== 0 ? value.toFixed(4) : value}
                </span>
              </div>
              <FeatureBar value={value} max={maxVal} />
            </div>
          );
        })}
      </div>
      <p className="text-xs text-muted mt-3">Hover a feature for physical interpretation.</p>
    </div>
  );
}

function RadarTelemetryCard({ telemetry }) {
  if (!telemetry) return null;
  const snr = telemetry.target_to_clutter_ratio_db;
  const isHighContrast = snr >= 6.0;

  return (
    <div className="console-panel p-4 flex items-center justify-between gap-4">
      <div className="flex items-center gap-3">
        <div className={`w-8 h-8 rounded-md flex items-center justify-center ${isHighContrast ? 'bg-ok-soft text-ok' : 'bg-accent-soft text-accent'}`}>
          <svg className="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9" />
            <path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5" />
            <circle cx="12" cy="12" r="2" />
            <path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5" />
            <path d="M19.1 4.9C23 8.8 23 15.1 19.1 19" />
          </svg>
        </div>
        <div>
          <div className="flex items-center gap-2">
            <span className="text-xs font-semibold text-ink">Radar SNR (TCR):</span>
            <span className={`num text-xs font-semibold ${isHighContrast ? 'text-ok' : 'text-accent'}`}>
              {snr >= 0 ? `+${snr.toFixed(1)}` : snr.toFixed(1)} dB
            </span>
          </div>
          <p className="text-xs text-muted">
            {telemetry.target_contrast_assessment}, filtered ENL {telemetry.enl_filtered.toFixed(1)} looks
          </p>
        </div>
      </div>
      <div className="text-right shrink-0">
        <span className="text-xs text-muted block">Speckle supp.</span>
        <span className="num text-xs font-semibold text-ok">+{telemetry.speckle_reduction_pct.toFixed(0)}%</span>
      </div>
    </div>
  );
}

export default function ModelComparisonPanel({ data, onClose, loading = false }) {
  const shouldReduceMotion = useReducedMotion();
  if (!data) return null;

  const { resnet, xgboost, consensus, top_classical_features, telemetry } = data;

  return (
    <motion.div
      initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      exit={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
      transition={{ duration: 0.25, ease: [0.16, 1, 0.3, 1] }}
      className="space-y-4"
    >
      <div className="flex items-center justify-between">
        <h2 className="text-base font-semibold text-ink">
          Model Comparison
        </h2>
        {onClose && (
          <button
            type="button"
            disabled={loading}
            onClick={onClose}
            className="btn-quiet text-xs px-2.5 py-1 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
          >
            {loading ? 'Comparing…' : 'Refresh'}
          </button>
        )}
      </div>

      <div className="grid sm:grid-cols-2 gap-4">
        <ModelCard
          model={resnet}
          accentClass="text-cool"
          borderClass="border-cool"
        />
        <ModelCard
          model={xgboost}
          accentClass="text-accent"
          borderClass="border-accent"
        />
      </div>

      <ConsensusBanner consensus={consensus} />

      {telemetry && <RadarTelemetryCard telemetry={telemetry} />}

      <TextureInspector features={top_classical_features} />
    </motion.div>
  );
}
