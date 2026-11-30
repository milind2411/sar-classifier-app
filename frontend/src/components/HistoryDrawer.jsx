import { useState, useEffect, useCallback } from 'react';
import { motion, AnimatePresence, useReducedMotion } from 'framer-motion';
import { Link } from 'react-router-dom';
import { getHistory, submitPredictionReview, downloadAuditCsv } from '../api';
import { getModelMeta } from '../data/models';

function formatReadableTime(isoStr) {
  if (!isoStr) return 'Unknown';
  try {
    const d = new Date(isoStr);
    if (isNaN(d.getTime())) return isoStr;
    return d.toLocaleString(undefined, {
      month: 'short',
      day: 'numeric',
      year: 'numeric',
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    });
  } catch {
    return isoStr;
  }
}

export function formatModelUsed(modelUsed) {
  if (!modelUsed) return 'ResNet50 (v1)';
  if (modelUsed === 'ensemble_v3_lite' || modelUsed === 'v3-lite') return 'Fast 4-Model (v3-lite)';
  if (modelUsed === 'ensemble_v3' || modelUsed === 'v3') return 'Ensemble (v3)';
  if (modelUsed === 'ensemble_v2' || modelUsed === 'v2') return 'Ensemble (v2)';
  if (modelUsed === 'resnet50' || modelUsed === 'v1') return 'ResNet50 (v1)';
  return modelUsed;
}

export default function HistoryDrawer({ isOpen, onClose }) {
  const shouldReduceMotion = useReducedMotion();
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [isDisabled, setIsDisabled] = useState(false);
  const [expandedId, setExpandedId] = useState(null);
  const [savingReviewId, setSavingReviewId] = useState(null);

  const handleReviewItem = useCallback(async (id, label) => {
    setSavingReviewId(id);
    try {
      const updated = await submitPredictionReview(id, label);
      setHistory((prev) => prev.map((row) => (row.id === id ? { ...row, ...updated } : row)));
    } catch (err) {
      setError(err.message || 'Failed to save review');
    } finally {
      setSavingReviewId(null);
    }
  }, []);

  const fetchHistory = useCallback(async () => {
    setLoading(true);
    setError(null);
    setIsDisabled(false);
    try {
      const data = await getHistory(50);
      setHistory(Array.isArray(data) ? data : []);
    } catch (err) {
      if (err.status === 404 || (err.message && err.message.toLowerCase().includes('disabled'))) {
        setIsDisabled(true);
      } else {
        setError(err.message || 'Failed to fetch history');
      }
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    if (isOpen) {
      fetchHistory();
    }
  }, [isOpen, fetchHistory]);

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, onClose]);

  const toggleExpand = (id) => {
    setExpandedId((prev) => (prev === id ? null : id));
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <div className="fixed inset-0 z-50 overflow-hidden">
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: shouldReduceMotion ? 0 : 0.18 }}
            onClick={onClose}
            aria-hidden="true"
            className="fixed inset-0 bg-overlay transition-opacity"
          />

          <motion.aside
            role="dialog"
            aria-modal="true"
            aria-label="Prediction History"
            initial={shouldReduceMotion ? { opacity: 0 } : { x: '100%' }}
            animate={shouldReduceMotion ? { opacity: 1 } : { x: 0 }}
            exit={shouldReduceMotion ? { opacity: 0 } : { x: '100%' }}
            transition={{ duration: shouldReduceMotion ? 0 : 0.22, ease: 'easeOut' }}
            className="fixed inset-y-0 right-0 max-w-full flex pl-10"
          >
            <div className="w-screen max-w-md sm:max-w-lg bg-paper-2 border-l border-rule flex flex-col">
              <div className="p-5 border-b border-rule flex items-center justify-between bg-paper-3">
                <div className="flex items-center gap-3">
                  <div className="w-8 h-8 rounded-md bg-cool-soft border border-cool/30 flex items-center justify-center text-cool">
                    <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                      <path strokeLinecap="round" strokeLinejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z" />
                    </svg>
                  </div>
                  <div>
                    <h2 className="text-base font-semibold text-ink flex items-center gap-2">
                      Prediction History
                      {history.length > 0 && (
                        <span className="num text-xs font-mono px-2 py-0.5 rounded bg-paper-2 border border-rule text-ink-2 font-normal">
                          {history.length} {history.length === 1 ? 'record' : 'records'}
                        </span>
                      )}
                    </h2>
                    <p className="text-xs text-muted">Telemetry audit store, newest first</p>
                  </div>
                </div>

                <div className="flex items-center gap-1.5">
                  {history.length > 0 && !isDisabled && (
                    <button
                      type="button"
                      onClick={() => downloadAuditCsv(false).catch((err) => setError(err.message))}
                      title="Export retraining-ready audit CSV"
                      className="px-2 py-1 rounded-md bg-paper-2 hover:bg-paper-3 text-ink-2 hover:text-ink border border-rule text-[11px] font-medium transition-colors whitespace-nowrap"
                    >
                      Export Audit CSV
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={fetchHistory}
                    disabled={loading}
                    title="Refresh history"
                    aria-label="Refresh history"
                    className="p-1.5 rounded-md bg-paper-2 hover:bg-paper-3 text-ink-2 hover:text-ink border border-rule transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-45"
                  >
                    <svg
                      xmlns="http://www.w3.org/2000/svg"
                      className={`w-4 h-4 ${loading ? 'motion-safe:animate-spin motion-reduce:animate-none text-cool' : ''}`}
                      fill="none"
                      viewBox="0 0 24 24"
                      stroke="currentColor"
                      strokeWidth={2}
                      aria-hidden="true"
                    >
                      <path strokeLinecap="round" strokeLinejoin="round" d="M16.023 9.348h4.992v-.001M2.985 19.644v-4.992m0 0h4.992m-4.993 0l3.181 3.183a8.25 8.25 0 0013.803-3.7M4.031 9.865a8.25 8.25 0 0113.803-3.7l3.181 3.182m0-4.991v4.99" />
                    </svg>
                  </button>
                  <button
                    type="button"
                    onClick={onClose}
                    title="Close history drawer"
                    aria-label="Close history drawer"
                    className="p-1.5 rounded-md bg-paper-2 hover:bg-paper-3 text-ink-2 hover:text-ink border border-rule transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
                  >
                    <svg xmlns="http://www.w3.org/2000/svg" className="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={2} aria-hidden="true">
                      <path strokeLinecap="round" strokeLinejoin="round" d="M6 18L18 6M6 6l12 12" />
                    </svg>
                  </button>
                </div>
              </div>

              <div className="flex-1 overflow-y-auto p-4 space-y-3">
                {loading && history.length === 0 && (
                  <div className="flex flex-col items-center justify-center py-16 text-center space-y-3">
                    <div className="w-8 h-8 rounded-full border-2 border-rule border-t-cool motion-safe:animate-spin motion-reduce:animate-none" aria-hidden="true" />
                    <span className="text-xs text-muted">Fetching prediction history…</span>
                  </div>
                )}

                {error && !isDisabled && (
                  <div className="p-4 rounded-md bg-bad-soft border border-bad/30 text-bad text-xs space-y-2">
                    <p className="font-semibold">Failed to load history</p>
                    <p>{error}</p>
                    <button
                      type="button"
                      onClick={fetchHistory}
                      className="btn-secondary text-xs focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
                    >
                      Retry
                    </button>
                  </div>
                )}

                {isDisabled && (
                  <div className="flex flex-col items-center justify-center py-20 text-center px-6 space-y-4">
                    <div className="w-12 h-12 rounded-md bg-paper-3 border border-rule flex items-center justify-center text-muted">
                      <svg xmlns="http://www.w3.org/2000/svg" className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5} aria-hidden="true">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M18.364 18.364A9 9 0 005.636 5.636m12.728 12.728A9 9 0 015.636 5.636m12.728 12.728L5.636 5.636" />
                      </svg>
                    </div>
                    <div>
                      <h3 className="text-sm font-semibold text-ink">Prediction History</h3>
                      <p className="text-xs text-muted mt-1 max-w-xs leading-relaxed">
                        History is disabled on this deployment.
                      </p>
                    </div>
                  </div>
                )}

                {!loading && !error && !isDisabled && history.length === 0 && (
                  <div className="flex flex-col items-center justify-center py-20 text-center px-6 space-y-4">
                    <div className="w-12 h-12 rounded-md bg-paper-3 border border-rule flex items-center justify-center text-muted">
                      <svg xmlns="http://www.w3.org/2000/svg" className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5} aria-hidden="true">
                        <path strokeLinecap="round" strokeLinejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z" />
                      </svg>
                    </div>
                    <div>
                      <h3 className="text-sm font-semibold text-ink">No predictions yet</h3>
                      <p className="text-xs text-muted mt-1 max-w-xs leading-relaxed">
                        No predictions recorded yet. Analyze a chip to record history here.
                      </p>
                    </div>
                    <Link
                      to="/app"
                      onClick={onClose}
                      className="btn-primary text-xs inline-flex items-center gap-2 mt-2 whitespace-nowrap focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
                    >
                      <span>Open workbench</span>
                    </Link>
                  </div>
                )}

                {!error && !isDisabled && history.length > 0 && (
                  <div className="space-y-2.5">
                    {history.map((item) => {
                      const isIceberg = item.predicted_class === 'iceberg';
                      const isExpanded = expandedId === item.id;
                      const confidencePct = (item.confidence * 100).toFixed(1);
                      const probIcebergPct = (item.probability_iceberg * 100).toFixed(1);
                      const probShipPct = ((1 - item.probability_iceberg) * 100).toFixed(1);
                      const rowReviewThreshold = getModelMeta(item.model_used, 'v1').defaultReviewThreshold;
                      const rowNeedsReview =
                        !item.analyst_label &&
                        rowReviewThreshold != null &&
                        item.confidence < rowReviewThreshold;

                      return (
                        <div
                          key={item.id}
                          className={`rounded-md border transition-colors duration-150 overflow-hidden ${
                            isExpanded
                              ? 'bg-paper-3 border-cool/50'
                              : 'bg-paper-3 border-rule hover:border-rule-2'
                          }`}
                        >
                          <button
                            type="button"
                            onClick={() => toggleExpand(item.id)}
                            aria-expanded={isExpanded}
                            className="w-full text-left p-3.5 flex items-center justify-between gap-3 cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px"
                          >
                            <div className="flex-1 min-w-0">
                              <div className="flex items-center gap-2 flex-wrap mb-1.5">
                                <span className={isIceberg ? 'badge-iceberg' : 'badge-ship'}>
                                  {isIceberg ? 'Iceberg' : 'Ship'}
                                </span>
                                <span className="text-xs text-ink">
                                  <span className="num font-semibold">{confidencePct}%</span> conf
                                </span>
                                <span className="text-xs font-mono px-1.5 py-0.5 rounded bg-paper-2 border border-rule text-ink-2">
                                  {item.inc_angle != null ? `${item.inc_angle.toFixed(1)}°` : 'N/A'}
                                </span>
                                {item.analyst_label ? (
                                  <span className="badge badge-ok text-[10px]">
                                    Verified: {item.analyst_label}
                                  </span>
                                ) : (
                                  rowNeedsReview && (
                                    <span className="badge border-accent/40 bg-accent-soft text-accent text-[10px]">
                                      Needs Review
                                    </span>
                                  )
                                )}
                              </div>

                              <div className="flex items-center gap-3 text-xs text-muted flex-wrap">
                                <span>{formatReadableTime(item.timestamp)}</span>
                                <span className="font-mono text-cool">
                                  {formatModelUsed(item.model_used)}
                                </span>
                                <span className="font-mono text-muted">
                                  {item.source || 'predict'}
                                </span>
                              </div>
                            </div>

                            <div className="flex items-center gap-2 text-muted shrink-0">
                              <span className="text-xs font-mono">#{item.id}</span>
                              <svg
                                xmlns="http://www.w3.org/2000/svg"
                                className={`w-4 h-4 transition-transform duration-150 ${isExpanded ? 'rotate-180 text-cool' : ''}`}
                                fill="none"
                                viewBox="0 0 24 24"
                                stroke="currentColor"
                                strokeWidth={2}
                                aria-hidden="true"
                              >
                                <path strokeLinecap="round" strokeLinejoin="round" d="M19.5 8.25l-7.5 7.5-7.5-7.5" />
                              </svg>
                            </div>
                          </button>

                          {rowNeedsReview && !isExpanded && (
                            <div className="px-3.5 pb-2.5 pt-0 flex items-center justify-between gap-2 text-xs">
                              <span className="text-[11px] text-accent">Quick HITL triage:</span>
                              <div className="flex items-center gap-1.5">
                                {['Ship', 'Iceberg'].map((opt) => (
                                  <button
                                    key={opt}
                                    type="button"
                                    disabled={savingReviewId === item.id}
                                    onClick={() => handleReviewItem(item.id, opt)}
                                    className="px-2 py-0.5 rounded border border-rule bg-paper-2 hover:border-rule-2 text-[11px] text-ink-2 hover:text-ink cursor-pointer"
                                  >
                                    {item.predicted_class?.toLowerCase() === opt.toLowerCase()
                                      ? `Confirm ${opt}`
                                      : `Override ${opt}`}
                                  </button>
                                ))}
                              </div>
                            </div>
                          )}

                          <AnimatePresence>
                            {isExpanded && (
                              <motion.div
                                initial={{ opacity: 0, height: 0 }}
                                animate={{ opacity: 1, height: 'auto' }}
                                exit={{ opacity: 0, height: 0 }}
                                transition={{ duration: shouldReduceMotion ? 0 : 0.18 }}
                                className="border-t border-rule bg-paper-2 p-4 space-y-3.5 text-xs font-mono"
                              >
                                <div className="grid grid-cols-2 gap-2">
                                  <div className="p-2.5 rounded-md bg-paper-3 border border-rule">
                                    <div className="text-xs text-muted font-sans">Confidence</div>
                                    <div className={`num text-base font-semibold ${isIceberg ? 'text-accent' : 'text-cool'}`}>
                                      {confidencePct}%
                                    </div>
                                  </div>
                                  <div className="p-2.5 rounded-md bg-paper-3 border border-rule">
                                    <div className="text-xs text-muted font-sans">Incidence angle</div>
                                    <div className="num text-base font-semibold text-ink">
                                      {item.inc_angle != null ? `${item.inc_angle.toFixed(2)}°` : 'N/A'}
                                    </div>
                                  </div>
                                </div>

                                <div className="space-y-1.5">
                                  <div className="flex items-center justify-between text-xs">
                                    <span className="text-muted">P(Iceberg) / P(Ship)</span>
                                    <span className="num text-ink">
                                      {probIcebergPct}% / {probShipPct}%
                                    </span>
                                  </div>
                                  <div className="w-full h-2 bg-paper-3 rounded-full overflow-hidden flex border border-rule">
                                    <div
                                      style={{ width: `${item.probability_iceberg * 100}%` }}
                                      className="h-full bg-accent"
                                      title={`Iceberg: ${probIcebergPct}%`}
                                    />
                                    <div
                                      style={{ width: `${(1 - item.probability_iceberg) * 100}%` }}
                                      className="h-full bg-cool"
                                      title={`Ship: ${probShipPct}%`}
                                    />
                                  </div>
                                </div>

                                <div className="space-y-1 pt-1 text-xs text-ink-2 border-t border-rule">
                                  <div className="flex justify-between py-0.5">
                                    <span className="text-muted">Record ID</span>
                                    <span className="text-ink">#{item.id}</span>
                                  </div>
                                  <div className="flex justify-between py-0.5">
                                    <span className="text-muted">Timestamp</span>
                                    <span className="text-ink-2">{item.timestamp}</span>
                                  </div>
                                  <div className="flex justify-between py-0.5">
                                    <span className="text-muted">Model pipeline</span>
                                    <span className="text-cool">{formatModelUsed(item.model_used)}</span>
                                  </div>
                                  <div className="flex justify-between py-0.5">
                                    <span className="text-muted">Source endpoint</span>
                                    <span className="text-ok">POST /api/{item.source}</span>
                                  </div>
                                </div>

                                <div className="pt-2 border-t border-rule font-sans space-y-1.5">
                                  <div className="flex items-center justify-between text-xs">
                                    <span className="text-muted font-medium">Analyst HITL Triage</span>
                                    {item.analyst_label && (
                                      <span className="text-ok font-medium">
                                        {item.analyst_label}
                                        {item.analyst_label.toLowerCase() !== item.predicted_class.toLowerCase() ? ' (Override)' : ' (Confirmed)'}
                                      </span>
                                    )}
                                  </div>
                                  <div className="flex items-center gap-2">
                                    {['Ship', 'Iceberg'].map((labelOpt) => {
                                      const isPick = item.predicted_class?.toLowerCase() === labelOpt.toLowerCase();
                                      const isSelected = item.analyst_label === labelOpt;
                                      return (
                                        <button
                                          key={labelOpt}
                                          type="button"
                                          disabled={savingReviewId === item.id}
                                          onClick={() => handleReviewItem(item.id, labelOpt)}
                                          className={`flex-1 py-1 px-2 rounded text-xs font-medium border cursor-pointer transition-colors disabled:opacity-50 ${
                                            isSelected
                                              ? labelOpt === 'Ship'
                                                ? 'bg-cool-soft border-cool text-cool'
                                                : 'bg-accent-soft border-accent text-accent'
                                              : 'bg-paper-3 border-rule text-ink-2 hover:text-ink'
                                          }`}
                                        >
                                          {isPick ? `Confirm ${labelOpt}` : `Override ${labelOpt}`}
                                        </button>
                                      );
                                    })}
                                  </div>
                                </div>

                                <p className="text-xs text-muted font-sans leading-relaxed pt-1">
                                  Source radar chip pixel arrays are not stored in audit logs to minimize persistence footprint; summary telemetry is recorded above.
                                </p>
                              </motion.div>
                            )}
                          </AnimatePresence>
                        </div>
                      );
                    })}
                  </div>
                )}
              </div>

              <div className="p-3 border-t border-rule text-center text-xs text-muted bg-paper-3">
                Automated audit log
              </div>
            </div>
          </motion.aside>
        </div>
      )}
    </AnimatePresence>
  );
}
