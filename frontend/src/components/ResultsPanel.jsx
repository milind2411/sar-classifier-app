import { useState, useEffect } from 'react';
import { motion, useMotionValue, useSpring, useReducedMotion } from 'framer-motion';
import { useChip } from '../context/ChipContext';
import {
  DEFAULT_V3_LITE_WEIGHTS,
  DEFAULT_V3_WEIGHTS,
  getModelMeta,
  getReviewThreshold,
  getVoteModelMeta,
} from '../data/models';

function AnimatedNumber({ value, decimals = 1, suffix = '%' }) {
  const shouldReduceMotion = useReducedMotion();
  const motionVal = useMotionValue(0);
  const springVal = useSpring(motionVal, { damping: 24, stiffness: 120 });
  const [display, setDisplay] = useState(() => (shouldReduceMotion ? value.toFixed(decimals) : '0.0'));

  useEffect(() => {
    if (shouldReduceMotion) {
      setDisplay(value.toFixed(decimals));
      return;
    }
    motionVal.set(value);
  }, [value, motionVal, shouldReduceMotion, decimals]);

  useEffect(() => {
    if (shouldReduceMotion) return;
    const unsubscribe = springVal.on('change', (latest) => {
      setDisplay(latest.toFixed(decimals));
    });
    return () => unsubscribe();
  }, [springVal, decimals, shouldReduceMotion]);

  return (
    <span className="num">
      {display}
      {suffix}
    </span>
  );
}

export default function ResultsPanel({
  result,
  loading,
  onExportReport,
  onExecutiveReport,
  chipName,
  chip,
}) {
  const shouldReduceMotion = useReducedMotion();
  const { selectedModel, modelsInfo, handleReviewPrediction, reviewSaving } = useChip();
  const [noteDraft, setNoteDraft] = useState('');
  const activeModelVersion = result?.model_version || selectedModel;
  const modelMeta = getModelMeta(activeModelVersion);
  const isEnsemble = modelMeta.hasEnsembleVotes;
  const activeWeights =
    activeModelVersion === 'v3-lite'
      ? modelsInfo?.v3_lite?.weights || DEFAULT_V3_LITE_WEIGHTS
      : modelsInfo?.v3?.weights || DEFAULT_V3_WEIGHTS;
  const dynamicThreshold =
    result?.review_threshold ??
    (activeModelVersion === 'v3'
      ? modelsInfo?.v3?.review_threshold
      : activeModelVersion === 'v3-lite'
        ? modelsInfo?.v3_lite?.review_threshold
        : null) ??
    getReviewThreshold(result, activeModelVersion);

  useEffect(() => {
    setNoteDraft(result?.analyst_notes || '');
  }, [result?.prediction_id, result?.probability_iceberg]);

  // Standby state: Target loaded but unclassified
  if (!result && !loading) {
    return (
      <div className="console-panel p-6 space-y-4">
        <div className="flex items-center justify-between border-b border-rule pb-3">
          <h2 className="text-sm font-medium text-ink">
            Target ready for analysis
          </h2>
          {chipName && (
            <span className="badge font-mono text-ink-2">
              {chipName}
            </span>
          )}
        </div>

        <p className="text-muted text-sm leading-relaxed">
          Radar target arrays are loaded in memory. Run classification to evaluate neural features, GLCM textures, and clutter telemetry.
        </p>

        <dl className="grid grid-cols-2 gap-3 text-xs pt-1 m-0">
          <div className="bg-paper-3 border border-rule rounded-pill p-3">
            <dt className="text-muted">Channel</dt>
            <dd className="num text-ink mt-0.5">Dual-Pol (HH + HV)</dd>
          </div>
          <div className="bg-paper-3 border border-rule rounded-pill p-3">
            <dt className="text-muted">Resolution</dt>
            <dd className="num text-ink mt-0.5">10 m / px nominal</dd>
          </div>
        </dl>
      </div>
    );
  }

  // Loading state
  if (loading) {
    return (
      <div className="console-panel p-8 flex flex-col items-center justify-center space-y-3 text-center">
        <div className="w-8 h-8 rounded-full border-2 border-rule border-t-cool motion-safe:animate-spin motion-reduce:animate-none" aria-hidden="true" />
        <p className="text-sm font-medium text-ink">
          Classifying radar target…
        </p>
        <p className="text-xs text-muted">
          {modelMeta.evalNotice}
        </p>
      </div>
    );
  }

  const isIceberg = result.predicted_class === 'iceberg';
  const confidenceValue = result.confidence * 100;
  const probValue = result.probability_iceberg * 100;
  const telemetry = result.telemetry;
  const snr = telemetry?.target_to_clutter_ratio_db ?? 0;

  return (
    <motion.div
      initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.22 }}
      className="console-panel p-5 space-y-4"
    >
      {/* ── Primary Verdict Header ── */}
      <div className="flex items-start justify-between gap-3 border-b border-rule pb-3.5">
        <div className="space-y-1">
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-xs font-medium text-muted">
              Primary classification
            </span>
            <span className="badge text-xs text-ink-2">
              {modelMeta.badgeLabel}
            </span>
            {isEnsemble && result.needs_review === true && (
              <span className="badge bg-accent-soft border-accent text-accent font-medium">
                Needs Analyst Review
              </span>
            )}
            {isEnsemble && result.needs_review === false && (
              <span className="badge badge-ok font-medium">
                Auto-Accepted
              </span>
            )}
          </div>

          <h2 className="text-xl font-medium text-ink">
            {isIceberg ? 'Glacial iceberg' : 'Surface vessel'}
          </h2>

          <p className="text-xs text-muted">
            {isIceberg
              ? 'Volumetric microwave backscatter characteristic of glacial ice.'
              : 'Direct corner-reflector and specular scatter from a metallic ship hull.'}
          </p>
        </div>

        {/* Badge & Confidence Score */}
        <div className="text-right shrink-0">
          <span className={`badge ${isIceberg ? 'badge-iceberg' : 'badge-ship'}`}>
            {isIceberg ? 'Iceberg' : 'Vessel'}
          </span>
          <div className="num text-lg font-medium text-ink mt-1.5">
            <AnimatedNumber value={confidenceValue} decimals={1} />
          </div>
          <span className="text-xs text-muted block">Confidence</span>
        </div>
      </div>

      {/* ── Selective Triage Banner: Needs Analyst Review vs Auto-Accepted ── */}
      {result.needs_review === true && (
        <div
          role="alert"
          className="p-3.5 rounded-pill bg-accent-soft border border-accent text-ink flex items-start gap-3"
        >
          <div className="w-7 h-7 rounded-pill bg-paper-3 border border-rule-2 flex items-center justify-center text-accent shrink-0 mt-0.5">
            <svg
              xmlns="http://www.w3.org/2000/svg"
              className="w-4 h-4"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
              strokeWidth={2}
              aria-hidden="true"
            >
              <path strokeLinecap="round" strokeLinejoin="round" d="M12 9v3.75m-9.303 3.376c-.866 1.5.217 3.374 1.948 3.374h14.71c1.73 0 2.813-1.874 1.948-3.374L13.949 3.378c-.866-1.5-3.032-1.5-3.898 0L2.697 16.126zM12 15.75h.007v.008H12v-.008z" />
            </svg>
          </div>
          <div className="space-y-1">
            <div className="flex items-center gap-2 flex-wrap">
              <span className="font-medium text-sm text-accent">
                Needs Analyst Review
              </span>
              <span className="badge num text-accent border-rule-2">
                Threshold {dynamicThreshold}
              </span>
            </div>
            <p className="text-xs text-ink-2 leading-relaxed">
              Confidence ({(result.confidence * 100).toFixed(1)}%) falls below the selective review threshold ({dynamicThreshold}). Target signature is flagged for analyst verification.
            </p>
          </div>
        </div>
      )}

      {result.needs_review === false && (
        <div
          role="status"
          className="px-3.5 py-2.5 rounded-pill bg-ok-soft border border-ok/35 text-ink flex items-center justify-between gap-2 text-xs"
        >
          <span className="font-medium text-ok flex items-center gap-1.5">
            <span className="w-2 h-2 rounded-full bg-ok shrink-0" aria-hidden="true" />
            Auto-Accepted ({(result.confidence * 100).toFixed(1)}% &ge; {dynamicThreshold} gate)
          </span>
          <span className="text-muted">High-confidence automated pass</span>
        </div>
      )}

      {/* ── Mondrian Conformal Prediction Set Guarantee ── */}
      {result.conformal && (
        <div
          className={`px-3.5 py-2.5 rounded-pill border text-xs flex items-center justify-between gap-2 flex-wrap ${
            result.conformal.is_ambiguous
              ? 'bg-accent-soft border-accent/45 text-ink'
              : 'bg-paper-3 border-rule text-ink'
          }`}
        >
          <div className="flex items-center gap-2 flex-wrap">
            <span className="text-muted">Conformal set:</span>
            {result.conformal.prediction_set?.length === 1 ? (
              <span
                className={`badge font-mono font-semibold ${
                  result.conformal.prediction_set[0] === 'Iceberg' ? 'badge-iceberg' : 'badge-ship'
                }`}
              >
                {`{${result.conformal.prediction_set[0]}}`}
              </span>
            ) : (
              <span className="badge font-mono font-semibold border-accent bg-accent-soft text-accent">
                {result.conformal.prediction_set?.length === 2
                  ? '{Ship, Iceberg} — Escalate'
                  : '{} — Escalate'}
              </span>
            )}
          </div>
          <span className="num text-[11px] font-mono text-muted">
            &alpha;_ice = {((result.conformal.alpha_iceberg ?? 0.02) * 100).toFixed(0)}% · &alpha;_ship ={' '}
            {((result.conformal.alpha_ship ?? 0.05) * 100).toFixed(0)}%
          </span>
        </div>
      )}

      {/* ── Quick HITL Triage (Confirm / Override) for Flagged or Ambiguous Targets ── */}
      {(result.needs_review === true || result.conformal?.is_ambiguous === true || result.analyst_label) && (
        <div className="p-3 rounded-md bg-paper-3 border border-rule-2 space-y-2 text-xs">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <span className="font-medium text-ink-2">Analyst HITL Triage</span>
            {result.analyst_label ? (
              <span className="badge badge-ok font-medium">
                Verified: {result.analyst_label}
              </span>
            ) : (
              <span className="text-[11px] text-accent">Awaiting operator verification</span>
            )}
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            {['Ship', 'Iceberg'].map((labelOption) => {
              const isModelPick =
                result.predicted_class?.toLowerCase() === labelOption.toLowerCase();
              const isChosen = result.analyst_label === labelOption;
              return (
                <button
                  key={labelOption}
                  type="button"
                  disabled={reviewSaving}
                  onClick={() => handleReviewPrediction(result.prediction_id ?? null, labelOption, noteDraft)}
                  className={`px-3 py-1.5 rounded text-xs font-medium border transition-colors cursor-pointer disabled:opacity-50 ${
                    isChosen
                      ? labelOption === 'Ship'
                        ? 'bg-cool-soft border-cool text-cool font-semibold'
                        : 'bg-accent-soft border-accent text-accent font-semibold'
                      : 'bg-paper-2 border-rule text-ink-2 hover:border-rule-2 hover:text-ink'
                  }`}
                >
                  {isModelPick ? `Confirm ${labelOption}` : `Override: ${labelOption}`}
                </button>
              );
            })}

            <input
              type="text"
              value={noteDraft}
              onChange={(e) => setNoteDraft(e.target.value)}
              placeholder="Optional triage note…"
              aria-label="Analyst review note"
              className="flex-1 min-w-[140px] px-2.5 py-1 rounded bg-paper-2 border border-rule text-ink text-xs"
            />
          </div>
        </div>
      )}

      {/* ── Per-Model Votes & Meta-Learner Weights for v2 / v3 / v3-lite Ensemble ── */}
      {result.models && (
        <div className="space-y-2 pt-1 border-t border-rule">
          <div className="flex items-center justify-between text-xs text-muted">
            <span className="font-medium text-ink-2">
              {activeModelVersion === 'v3'
                ? '6-Model Hybrid Vote Breakdown (v3)'
                : activeModelVersion === 'v3-lite'
                  ? '4-Model Native Vote Breakdown (v3-lite)'
                  : `Ensemble model votes (${activeModelVersion})`}
            </span>
            <span>8-view TTA calibrated</span>
          </div>
          <div className="bg-paper-3 border border-rule rounded-pill divide-y divide-rule text-xs overflow-hidden">
            {Object.entries(result.models)
              .sort(([a], [b]) => (activeWeights[b] ?? 0) - (activeWeights[a] ?? 0))
              .map(([name, vote]) => {
                const vm = getVoteModelMeta(name);
                const prob = vote?.probability_iceberg ?? 0;
                const voteIceberg = prob >= 0.5;
                const weightVal =
                  activeModelVersion === 'v3' || activeModelVersion === 'v3-lite'
                    ? activeWeights[name]
                    : 0.5;
                return (
                  <div key={name} className="px-3 py-2 flex items-center gap-2.5">
                    <div className="w-28 sm:w-32 shrink-0">
                      <div className="text-ink font-medium truncate" title={vm.label}>
                        {vm.shortLabel}
                      </div>
                      <div className="text-[11px] text-muted truncate">
                        {vm.subtitle}
                        {weightVal != null ? ` · Wt ${Number(weightVal).toFixed(3)}` : ''}
                      </div>
                    </div>

                    <span className={`badge shrink-0 ${voteIceberg ? 'badge-iceberg' : 'badge-ship'}`}>
                      {voteIceberg ? 'Iceberg' : 'Ship'}
                    </span>

                    <div className="flex-1 h-1.5 bg-paper-2 rounded-full overflow-hidden border border-rule">
                      <div
                        className={`h-full origin-left ${voteIceberg ? 'bg-accent' : 'bg-cool'}`}
                        style={{ width: `${Math.max(4, prob * 100).toFixed(1)}%` }}
                      />
                    </div>

                    <div className="w-16 text-right shrink-0">
                      <div className="num font-medium text-ink">{(prob * 100).toFixed(1)}%</div>
                      <div className="num text-[10px] text-muted">
                        raw {((vote?.raw_tta_probability ?? 0) * 100).toFixed(0)}%
                      </div>
                    </div>
                  </div>
                );
              })}
          </div>
        </div>
      )}

      {/* ── Probability Spectrum Bar ── */}
      <div className="space-y-1.5 pt-0.5">
        <div className="flex justify-between text-xs text-muted">
          <span className={!isIceberg ? 'text-cool font-medium' : ''}>
            Ship (<span className="num">{(100 - probValue).toFixed(1)}%</span>)
          </span>
          <span className="num">Decision 50%</span>
          <span className={isIceberg ? 'text-accent font-medium' : ''}>
            Iceberg (<span className="num">{probValue.toFixed(1)}%</span>)
          </span>
        </div>

        <div className="h-2 w-full bg-paper-3 rounded-full overflow-hidden border border-rule">
          <div
            className={`h-full w-full origin-left rounded-full transition-transform duration-long ease-ease-out-expo ${isIceberg ? 'bg-accent' : 'bg-cool'
              }`}
            style={{
              transform: `scaleX(${Math.max(0.02, probValue / 100)})`,
            }}
          />
        </div>
      </div>

      {/* ── Telemetry Summary Grid ── */}
      <dl className="grid grid-cols-3 gap-2 text-xs pt-1 m-0">
        <div className="bg-paper-3 border border-rule rounded-pill p-2.5">
          <div className="flex items-center justify-between gap-1">
            <dt className="text-muted">Look angle</dt>
            {!modelMeta.usesIncAngle && (
              <span className="text-[11px] text-muted">ignored by {modelMeta.shortLabel}</span>
            )}
          </div>
          <dd className="num text-ink font-medium mt-0.5">
            {chip?.inc_angle != null ? `${Number(chip.inc_angle).toFixed(1)}°` : 'N/A'}
          </dd>
        </div>

        <div className="bg-paper-3 border border-rule rounded-pill p-2.5">
          <dt className="text-muted">Contrast (TCR)</dt>
          <dd className={`num font-medium mt-0.5 ${snr >= 6 ? 'text-ok' : 'text-accent'}`}>
            {snr >= 0 ? `+${snr.toFixed(1)}` : snr.toFixed(1)} dB
          </dd>
        </div>

        <div className="bg-paper-3 border border-rule rounded-pill p-2.5">
          <dt className="text-muted">Ground truth</dt>
          <dd className="text-ink-2 font-medium mt-0.5">
            {chip?.label != null ? (chip.label === 1 ? 'Iceberg (1)' : 'Ship (0)') : 'Unlabeled'}
          </dd>
        </div>
      </dl>

      {/* ── Report & Export Actions ── */}
      <div className="flex items-center gap-2 pt-2 border-t border-rule">
        {onExecutiveReport && (
          <button
            type="button"
            onClick={onExecutiveReport}
            className="btn-quiet flex-1 text-xs min-h-[36px] focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
          >
            <svg
              xmlns="http://www.w3.org/2000/svg"
              className="w-3.5 h-3.5 text-cool"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
              strokeWidth={1.75}
              aria-hidden="true"
            >
              <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 14.25v-2.625a3.375 3.375 0 00-3.375-3.375h-1.5A1.125 1.125 0 0113.5 7.125v-1.5a3.375 3.375 0 00-3.375-3.375H8.25m0 12.75h7.5m-7.5 3H12M10.5 2.25H5.625c-.621 0-1.125.504-1.125 1.125v17.25c0 .621.504 1.125 1.125 1.125h12.75c.621 0 1.125-.504 1.125-1.125V11.25a9 9 0 00-9-9z" />
            </svg>
            <span>Assessment brief</span>
          </button>
        )}

        {onExportReport && (
          <button
            type="button"
            onClick={onExportReport}
            className="btn-quiet text-xs min-h-[36px] focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
          >
            <svg
              xmlns="http://www.w3.org/2000/svg"
              className="w-3.5 h-3.5 text-muted"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
              strokeWidth={1.75}
              aria-hidden="true"
            >
              <path strokeLinecap="round" strokeLinejoin="round" d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5M16.5 12L12 16.5m0 0L7.5 12m4.5 4.5V3" />
            </svg>
            <span>Download log</span>
          </button>
        )}
      </div>
    </motion.div>
  );
}
