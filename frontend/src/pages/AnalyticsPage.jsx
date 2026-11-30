import { useState, useEffect, useMemo } from 'react';
import { motion } from 'framer-motion';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  LineChart,
  Line,
  ReferenceLine,
  CartesianGrid,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  Tooltip,
} from 'recharts';
import { getHistory, downloadAuditCsv } from '../api';
import { useChip } from '../context/ChipContext';
import useDocumentTitle from '../hooks/useDocumentTitle';
import BenchmarkTable from '../components/BenchmarkTable';

// Exact verified v3 5-fold nested-CV risk-coverage curve across N=1,604 chips (oof_v3_nested_probs.npy)
const V3_RISK_COVERAGE_FRONTIER = [
  { threshold: 0.50, coverage: 100.0, selectiveAccuracy: 91.58, accepted: 1604, escalated: 0, escapedErrors: 135 },
  { threshold: 0.51, coverage: 99.88, selectiveAccuracy: 91.57, accepted: 1602, escalated: 2, escapedErrors: 135 },
  { threshold: 0.52, coverage: 99.56, selectiveAccuracy: 91.73, accepted: 1597, escalated: 7, escapedErrors: 132 },
  { threshold: 0.53, coverage: 99.13, selectiveAccuracy: 91.95, accepted: 1590, escalated: 14, escapedErrors: 128 },
  { threshold: 0.54, coverage: 98.75, selectiveAccuracy: 92.05, accepted: 1584, escalated: 20, escapedErrors: 126 },
  { threshold: 0.55, coverage: 98.63, selectiveAccuracy: 92.10, accepted: 1582, escalated: 22, escapedErrors: 125 },
  { threshold: 0.56, coverage: 98.19, selectiveAccuracy: 92.19, accepted: 1575, escalated: 29, escapedErrors: 123 },
  { threshold: 0.57, coverage: 98.00, selectiveAccuracy: 92.30, accepted: 1572, escalated: 32, escapedErrors: 121 },
  { threshold: 0.58, coverage: 97.69, selectiveAccuracy: 92.47, accepted: 1567, escalated: 37, escapedErrors: 118 },
  { threshold: 0.59, coverage: 97.26, selectiveAccuracy: 92.56, accepted: 1560, escalated: 44, escapedErrors: 116 },
  { threshold: 0.60, coverage: 97.07, selectiveAccuracy: 92.61, accepted: 1557, escalated: 47, escapedErrors: 115 },
  { threshold: 0.61, coverage: 96.88, selectiveAccuracy: 92.66, accepted: 1554, escalated: 50, escapedErrors: 114 },
  { threshold: 0.62, coverage: 96.38, selectiveAccuracy: 92.95, accepted: 1546, escalated: 58, escapedErrors: 109 },
  { threshold: 0.63, coverage: 95.89, selectiveAccuracy: 93.17, accepted: 1538, escalated: 66, escapedErrors: 105 },
  { threshold: 0.64, coverage: 95.20, selectiveAccuracy: 93.32, accepted: 1527, escalated: 77, escapedErrors: 102 },
  { threshold: 0.65, coverage: 94.89, selectiveAccuracy: 93.50, accepted: 1522, escalated: 82, escapedErrors: 99 },
  { threshold: 0.66, coverage: 94.26, selectiveAccuracy: 93.72, accepted: 1512, escalated: 92, escapedErrors: 95 },
  { threshold: 0.67, coverage: 93.89, selectiveAccuracy: 93.89, accepted: 1506, escalated: 98, escapedErrors: 92 },
  { threshold: 0.68, coverage: 93.33, selectiveAccuracy: 94.05, accepted: 1497, escalated: 107, escapedErrors: 89 },
  { threshold: 0.69, coverage: 92.96, selectiveAccuracy: 94.23, accepted: 1491, escalated: 113, escapedErrors: 86 },
  { threshold: 0.70, coverage: 92.71, selectiveAccuracy: 94.35, accepted: 1487, escalated: 117, escapedErrors: 84 },
  { threshold: 0.71, coverage: 92.08, selectiveAccuracy: 94.45, accepted: 1477, escalated: 127, escapedErrors: 82 },
  { threshold: 0.72, coverage: 91.21, selectiveAccuracy: 94.74, accepted: 1463, escalated: 141, escapedErrors: 77 },
  { threshold: 0.73, coverage: 90.71, selectiveAccuracy: 94.85, accepted: 1455, escalated: 149, escapedErrors: 75 },
  { threshold: 0.74, coverage: 90.21, selectiveAccuracy: 95.16, accepted: 1447, escalated: 157, escapedErrors: 70 },
  { threshold: 0.75, coverage: 89.65, selectiveAccuracy: 95.48, accepted: 1438, escalated: 166, escapedErrors: 65 },
  { threshold: 0.76, coverage: 89.46, selectiveAccuracy: 95.61, accepted: 1435, escalated: 169, escapedErrors: 63 },
  { threshold: 0.77, coverage: 89.15, selectiveAccuracy: 95.66, accepted: 1430, escalated: 174, escapedErrors: 62 },
  { threshold: 0.78, coverage: 88.90, selectiveAccuracy: 95.72, accepted: 1426, escalated: 178, escapedErrors: 61 },
  { threshold: 0.79, coverage: 88.47, selectiveAccuracy: 95.91, accepted: 1419, escalated: 185, escapedErrors: 58 },
  { threshold: 0.80, coverage: 87.97, selectiveAccuracy: 96.03, accepted: 1411, escalated: 193, escapedErrors: 56 },
  { threshold: 0.81, coverage: 86.91, selectiveAccuracy: 96.20, accepted: 1394, escalated: 210, escapedErrors: 53 },
  { threshold: 0.82, coverage: 85.91, selectiveAccuracy: 96.23, accepted: 1378, escalated: 226, escapedErrors: 52 },
  { threshold: 0.83, coverage: 85.29, selectiveAccuracy: 96.49, accepted: 1368, escalated: 236, escapedErrors: 48 },
  { threshold: 0.84, coverage: 84.73, selectiveAccuracy: 96.69, accepted: 1359, escalated: 245, escapedErrors: 45 },
  { threshold: 0.85, coverage: 83.79, selectiveAccuracy: 96.88, accepted: 1344, escalated: 260, escapedErrors: 42 },
  { threshold: 0.86, coverage: 82.73, selectiveAccuracy: 97.14, accepted: 1327, escalated: 277, escapedErrors: 38 },
  { threshold: 0.87, coverage: 81.55, selectiveAccuracy: 97.55, accepted: 1308, escalated: 296, escapedErrors: 32 },
  { threshold: 0.88, coverage: 80.11, selectiveAccuracy: 97.59, accepted: 1285, escalated: 319, escapedErrors: 31 },
  { threshold: 0.89, coverage: 78.74, selectiveAccuracy: 97.62, accepted: 1263, escalated: 341, escapedErrors: 30 },
  { threshold: 0.90, coverage: 77.62, selectiveAccuracy: 97.91, accepted: 1245, escalated: 359, escapedErrors: 26 },
  { threshold: 0.91, coverage: 75.69, selectiveAccuracy: 98.11, accepted: 1214, escalated: 390, escapedErrors: 23 },
  { threshold: 0.92, coverage: 73.00, selectiveAccuracy: 98.38, accepted: 1171, escalated: 433, escapedErrors: 19 },
  { threshold: 0.93, coverage: 71.32, selectiveAccuracy: 98.51, accepted: 1144, escalated: 460, escapedErrors: 17 },
  { threshold: 0.94, coverage: 68.89, selectiveAccuracy: 98.82, accepted: 1105, escalated: 499, escapedErrors: 13 },
  { threshold: 0.95, coverage: 65.34, selectiveAccuracy: 98.95, accepted: 1048, escalated: 556, escapedErrors: 11 },
];

const PIE_COLORS = {
  ship: 'var(--color-cool)',
  iceberg: 'var(--color-accent)',
};

export default function AnalyticsPage() {
  useDocumentTitle('Analytics | SAR Classifier');
  const { containerVariants, itemVariants } = useChip();
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [isDisabled, setIsDisabled] = useState(false);
  const [filterClass, setFilterClass] = useState('all');
  const [simThreshold, setSimThreshold] = useState(0.84);
  const [exportErr, setExportErr] = useState(null);

  const frontierPoint = useMemo(() => {
    const idx = Math.max(
      0,
      Math.min(
        V3_RISK_COVERAGE_FRONTIER.length - 1,
        Math.round((simThreshold - 0.5) * 100),
      ),
    );
    return V3_RISK_COVERAGE_FRONTIER[idx];
  }, [simThreshold]);

  useEffect(() => {
    let mounted = true;
    getHistory(200)
      .then((data) => {
        if (mounted) {
          setHistory(Array.isArray(data) ? data : []);
          setLoading(false);
        }
      })
      .catch((err) => {
        if (mounted) {
          if (err.status === 404 || (err.message && err.message.toLowerCase().includes('disabled'))) {
            setIsDisabled(true);
          } else {
            setError(err.message || 'Failed to load telemetry history');
          }
          setLoading(false);
        }
      });

    return () => {
      mounted = false;
    };
  }, []);

  const stats = useMemo(() => {
    const total = history.length;
    if (total === 0) {
      return {
        total: 0,
        ships: 0,
        icebergs: 0,
        shipPct: 0,
        icebergPct: 0,
        meanConf: 0,
        highConfCount: 0,
        borderlineCount: 0,
      };
    }

    const ships = history.filter((h) => h.predicted_class === 'ship').length;
    const icebergs = history.filter((h) => h.predicted_class === 'iceberg').length;
    const meanConf = (history.reduce((acc, h) => acc + h.confidence, 0) / total) * 100;
    const highConfCount = history.filter((h) => h.confidence >= 0.9).length;
    const borderlineCount = history.filter((h) => h.confidence >= 0.5 && h.confidence < 0.7).length;

    return {
      total,
      ships,
      icebergs,
      shipPct: ((ships / total) * 100).toFixed(1),
      icebergPct: ((icebergs / total) * 100).toFixed(1),
      meanConf: meanConf.toFixed(1),
      highConfCount,
      borderlineCount,
    };
  }, [history]);

  const classDonutData = useMemo(() => {
    return [
      { name: 'Ships', value: stats.ships, color: PIE_COLORS.ship },
      { name: 'Icebergs', value: stats.icebergs, color: PIE_COLORS.iceberg },
    ];
  }, [stats]);

  const confidenceHistogram = useMemo(() => {
    const bins = [
      { range: '50-60%', count: 0 },
      { range: '60-70%', count: 0 },
      { range: '70-80%', count: 0 },
      { range: '80-90%', count: 0 },
      { range: '90-100%', count: 0 },
    ];

    history.forEach((item) => {
      const c = item.confidence * 100;
      if (c < 60) bins[0].count++;
      else if (c < 70) bins[1].count++;
      else if (c < 80) bins[2].count++;
      else if (c < 90) bins[3].count++;
      else bins[4].count++;
    });

    return bins;
  }, [history]);

  const angleSpread = useMemo(() => {
    const bins = [
      { range: '30-34°', count: 0 },
      { range: '34-38°', count: 0 },
      { range: '38-42°', count: 0 },
      { range: '42-46°', count: 0 },
    ];

    history.forEach((item) => {
      const ang = item.inc_angle;
      if (ang != null) {
        if (ang < 34) bins[0].count++;
        else if (ang < 38) bins[1].count++;
        else if (ang < 42) bins[2].count++;
        else bins[3].count++;
      }
    });

    return bins;
  }, [history]);

  const filteredHistory = useMemo(() => {
    if (filterClass === 'all') return history;
    return history.filter((h) => h.predicted_class === filterClass);
  }, [history, filterClass]);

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
            Prediction Audit and Telemetry Analytics
          </h1>
          <p className="text-muted text-sm mt-1 max-w-2xl">
            Verified 5-fold nested-CV frontiers and benchmark comparisons, alongside live SQLite audit counts and confidence distributions
            {!loading && !isDisabled && !error ? ` (${stats.total} records)` : ''}.
          </p>
        </div>
        {!loading && !isDisabled && !error && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => downloadAuditCsv(false).catch((err) => setExportErr(err.message))}
              className="btn-secondary text-xs whitespace-nowrap"
            >
              Export Audit CSV
            </button>
          </div>
        )}
      </motion.div>

      {exportErr && (
        <div className="p-3 rounded-md bg-bad-soft border border-bad/40 text-bad text-xs">
          {exportErr}
        </div>
      )}

      {/* ── Interactive Risk-Coverage Threshold Explorer (v3 Nested-CV Frontier) ── */}
      <motion.div variants={itemVariants} className="console-panel p-5 space-y-4">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-3 border-b border-rule pb-3">
          <div>
            <h2 className="text-base font-semibold text-ink">
              Interactive Risk–Coverage Threshold Explorer (v3 Nested CV)
            </h2>
            <p className="text-xs text-muted mt-0.5">
              Slide the confidence review gate across the verified N=1,604 out-of-fold validation frontier to balance automated throughput vs. selective precision.
            </p>
          </div>
          <div className="flex items-center gap-1.5 flex-wrap">
            {[
              { label: 'Full Auto (0.50)', val: 0.50 },
              { label: 'v3 Gate (0.84)', val: 0.84 },
              { label: 'v3-lite Gate (0.87)', val: 0.87 },
              { label: 'Strict (0.95)', val: 0.95 },
            ].map((preset) => (
              <button
                key={preset.val}
                type="button"
                onClick={() => setSimThreshold(preset.val)}
                className={`px-2.5 py-1 rounded text-xs font-mono border cursor-pointer transition-colors ${Math.abs(simThreshold - preset.val) < 0.005
                  ? 'bg-accent-soft border-accent text-accent font-semibold'
                  : 'bg-paper-3 border-rule text-muted hover:text-ink'
                  }`}
              >
                {preset.label}
              </button>
            ))}
          </div>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
          <div className="lg:col-span-5 space-y-4">
            <div className="p-3.5 rounded-md bg-paper-3 border border-rule space-y-2">
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="risk-coverage-slider" className="font-medium text-ink-2">
                  Confidence Threshold Gate
                </label>
                <span className="num font-mono text-sm font-semibold text-accent">
                  {frontierPoint.threshold.toFixed(2)}
                </span>
              </div>
              <input
                id="risk-coverage-slider"
                type="range"
                min="0.50"
                max="0.95"
                step="0.01"
                value={simThreshold}
                onChange={(e) => setSimThreshold(Number(e.target.value))}
                className="w-full h-2 cursor-pointer"
              />
              <div className="flex justify-between text-[11px] font-mono text-muted">
                <span>0.50 (100% cov)</span>
                <span>0.84 default</span>
                <span>0.95 (65.3% cov)</span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2.5 text-xs">
              <div className="p-3 rounded-md bg-paper-3 border border-rule">
                <span className="text-muted">Automated Coverage</span>
                <p className="num text-lg font-semibold text-cool mt-0.5">
                  {frontierPoint.coverage.toFixed(1)}%
                </p>
                <span className="text-[11px] text-muted num">
                  {frontierPoint.accepted} / 1,604 chips accepted
                </span>
              </div>

              <div className="p-3 rounded-md bg-paper-3 border border-rule">
                <span className="text-muted">Selective Accuracy</span>
                <p className="num text-lg font-semibold text-ok mt-0.5">
                  {frontierPoint.selectiveAccuracy.toFixed(2)}%
                </p>
                <span className="text-[11px] text-muted num">
                  {frontierPoint.escapedErrors} errors in auto-pass
                </span>
              </div>

              <div className="p-3 rounded-md bg-paper-3 border border-rule col-span-2 flex items-center justify-between">
                <div>
                  <span className="text-muted block">Escalated to Analyst Review</span>
                  <span className="num text-sm font-semibold text-accent">
                    {frontierPoint.escalated} chips ({(100 - frontierPoint.coverage).toFixed(1)}%)
                  </span>
                </div>
                <span className="badge text-xs font-mono text-ink-2">
                  Errors blocked: {135 - frontierPoint.escapedErrors} / 135
                </span>
              </div>
            </div>
          </div>

          <div className="lg:col-span-7 h-56">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={V3_RISK_COVERAGE_FRONTIER} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="var(--color-rule)" strokeDasharray="3 3" />
                <XAxis
                  dataKey="threshold"
                  tickFormatter={(v) => v.toFixed(2)}
                  tick={{ fill: 'var(--color-muted)', fontSize: 10, fontFamily: 'var(--font-outlier)' }}
                />
                <YAxis
                  domain={[60, 100]}
                  tickFormatter={(v) => `${v}%`}
                  tick={{ fill: 'var(--color-muted)', fontSize: 10, fontFamily: 'var(--font-outlier)' }}
                />
                <Tooltip
                  formatter={(value, name) => [`${Number(value).toFixed(2)}%`, name]}
                  labelFormatter={(lbl) => `Threshold ${Number(lbl).toFixed(2)}`}
                  contentStyle={{
                    backgroundColor: 'var(--color-paper-2)',
                    borderColor: 'var(--color-rule-2)',
                    borderRadius: '6px',
                    color: 'var(--color-ink)',
                    fontFamily: 'var(--font-outlier)',
                    fontSize: '12px',
                  }}
                />
                <ReferenceLine
                  x={frontierPoint.threshold}
                  stroke="var(--color-ink)"
                  strokeDasharray="4 2"
                />
                <Line
                  type="monotone"
                  dataKey="selectiveAccuracy"
                  name="Selective Accuracy"
                  stroke="var(--color-ok)"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="coverage"
                  name="Automated Coverage"
                  stroke="var(--color-cool)"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </motion.div>

      {/* ── Verified Model Benchmark Comparison (v3 / v3-lite Live ONNX vs. Offline v4 CROMA) ── */}
      <motion.div variants={itemVariants}>
        <BenchmarkTable />
      </motion.div>

      {loading ? (
        <div className="console-panel p-8 flex flex-col items-center justify-center text-center space-y-3">
          <div className="w-7 h-7 rounded-full border-2 border-rule border-t-cool motion-safe:animate-spin motion-reduce:animate-none" aria-hidden="true" />
          <span className="text-xs text-muted">Loading live SQLite telemetry audit data…</span>
        </div>
      ) : isDisabled ? (
        <div className="console-panel p-6 flex items-center gap-4">
          <div className="w-10 h-10 rounded-md bg-paper-3 border border-rule flex items-center justify-center text-muted shrink-0">
            <svg xmlns="http://www.w3.org/2000/svg" className="w-5 h-5" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5} aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M18.364 18.364A9 9 0 005.636 5.636m12.728 12.728A9 9 0 015.636 5.636m12.728 12.728L5.636 5.636" />
            </svg>
          </div>
          <div>
            <h2 className="text-sm font-semibold text-ink">Live Prediction History Disabled</h2>
            <p className="text-xs text-muted mt-0.5">
              Persistent SQLite audit history is turned off on this deployment (<code className="font-mono text-cool">HISTORY_ENABLED=false</code>). Static nested-CV benchmarks and frontier tools above remain fully interactive.
            </p>
          </div>
        </div>
      ) : error ? (
        <div className="p-4 rounded-md bg-bad-soft border border-bad/40 text-bad text-sm space-y-1">
          <p className="font-semibold">Live audit telemetry unavailable</p>
          <p className="text-xs">{error}</p>
        </div>
      ) : (
        <>
          <motion.div variants={itemVariants} className="console-panels grid-cols-2 sm:grid-cols-3 lg:grid-cols-6">
        <div className="p-4">
          <p className="text-xs text-muted">Inferences logged</p>
          <p className="num text-xl font-semibold text-ink mt-1">{stats.total}</p>
          <p className="text-xs text-muted mt-0.5">Audit database</p>
        </div>

        <div className="p-4">
          <p className="text-xs text-cool">Ships detected</p>
          <p className="num text-xl font-semibold text-cool mt-1">{stats.ships}</p>
          <p className="text-xs text-muted mt-0.5"><span className="num">{stats.shipPct}%</span> of total</p>
        </div>

        <div className="p-4">
          <p className="text-xs text-accent">Icebergs detected</p>
          <p className="num text-xl font-semibold text-accent mt-1">{stats.icebergs}</p>
          <p className="text-xs text-muted mt-0.5"><span className="num">{stats.icebergPct}%</span> of total</p>
        </div>

        <div className="p-4">
          <p className="text-xs text-muted">Mean confidence</p>
          <p className="num text-xl font-semibold text-ink mt-1">{stats.meanConf}%</p>
          <p className="text-xs text-muted mt-0.5">Average certainty</p>
        </div>

        <div className="p-4">
          <p className="text-xs text-ok">High confidence</p>
          <p className="num text-xl font-semibold text-ok mt-1">{stats.highConfCount}</p>
          <p className="text-xs text-muted mt-0.5">&ge;90% certainty</p>
        </div>

        <div className="p-4">
          <p className="text-xs text-bad">Borderline contacts</p>
          <p className="num text-xl font-semibold text-bad mt-1">{stats.borderlineCount}</p>
          <p className="text-xs text-muted mt-0.5">50% to 70% certainty</p>
        </div>
      </motion.div>

      <motion.div variants={itemVariants} className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="console-panel p-5 space-y-3">
          <h2 className="text-sm font-semibold text-ink">
            Target class distribution
          </h2>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={classDonutData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={50}
                  outerRadius={75}
                  paddingAngle={4}
                  stroke="var(--color-paper-2)"
                  strokeWidth={2}
                >
                  {classDonutData.map((entry, index) => (
                    <Cell key={`cell-${index}`} fill={entry.color} />
                  ))}
                </Pie>
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--color-paper-2)',
                    borderColor: 'var(--color-rule-2)',
                    borderRadius: '6px',
                    color: 'var(--color-ink)',
                    fontFamily: 'var(--font-outlier)',
                    fontSize: '12px',
                  }}
                />
              </PieChart>
            </ResponsiveContainer>
          </div>
          <div className="flex items-center justify-center gap-6 text-xs font-mono">
            <div className="flex items-center gap-2">
              <span className="w-2.5 h-2.5 rounded-full bg-cool" aria-hidden="true" />
              <span className="text-ink-2">Ships: {stats.ships} ({stats.shipPct}%)</span>
            </div>
            <div className="flex items-center gap-2">
              <span className="w-2.5 h-2.5 rounded-full bg-accent" aria-hidden="true" />
              <span className="text-ink-2">Icebergs: {stats.icebergs} ({stats.icebergPct}%)</span>
            </div>
          </div>
        </div>

        <div className="console-panel p-5 space-y-3">
          <h2 className="text-sm font-semibold text-ink">
            Model confidence histogram
          </h2>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={confidenceHistogram} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <XAxis dataKey="range" tick={{ fill: 'var(--color-muted)', fontSize: 10, fontFamily: 'var(--font-outlier)' }} />
                <YAxis tick={{ fill: 'var(--color-muted)', fontSize: 10, fontFamily: 'var(--font-outlier)' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--color-paper-2)',
                    borderColor: 'var(--color-rule-2)',
                    borderRadius: '6px',
                    color: 'var(--color-ink)',
                    fontFamily: 'var(--font-outlier)',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="count" fill="var(--color-cool)" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="text-xs text-muted text-center">
            Distribution of model certainty across recorded passes
          </p>
        </div>

        <div className="console-panel p-5 space-y-3">
          <h2 className="text-sm font-semibold text-ink">
            Satellite incidence angle spread
          </h2>
          <div className="h-56">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={angleSpread} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <XAxis dataKey="range" tick={{ fill: 'var(--color-muted)', fontSize: 10, fontFamily: 'var(--font-outlier)' }} />
                <YAxis tick={{ fill: 'var(--color-muted)', fontSize: 10, fontFamily: 'var(--font-outlier)' }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: 'var(--color-paper-2)',
                    borderColor: 'var(--color-rule-2)',
                    borderRadius: '6px',
                    color: 'var(--color-ink)',
                    fontFamily: 'var(--font-outlier)',
                    fontSize: '12px',
                  }}
                />
                <Bar dataKey="count" fill="var(--color-accent)" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p className="text-xs text-muted text-center">
            Radar viewing geometry distribution (Sentinel-1 passes)
          </p>
        </div>
      </motion.div>

      <motion.div variants={itemVariants} className="console-panel overflow-hidden space-y-4 p-5">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <h2 className="text-base font-semibold text-ink">
            Inference audit records
          </h2>
          <div className="flex items-center gap-1 bg-paper-3 p-1 rounded-md border border-rule text-xs font-mono" role="group" aria-label="Filter inference records by predicted class">
            {['all', 'ship', 'iceberg'].map((cls) => (
              <button
                key={cls}
                type="button"
                onClick={() => setFilterClass(cls)}
                className={`px-3 py-1 rounded transition-colors capitalize whitespace-nowrap cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px ${filterClass === cls
                  ? 'bg-cool-soft text-cool font-semibold'
                  : 'text-muted hover:text-ink'
                  }`}
              >
                {cls}
              </button>
            ))}
          </div>
        </div>

        {filteredHistory.length === 0 ? (
          <div className="py-12 text-center text-muted text-xs">
            No audit records match the selected filter.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs divide-y divide-rule">
              <thead className="bg-paper-3 text-muted font-medium">
                <tr>
                  <th className="py-2.5 px-3">ID</th>
                  <th className="py-2.5 px-4">Timestamp</th>
                  <th className="py-2.5 px-4">Class</th>
                  <th className="py-2.5 px-4">Confidence</th>
                  <th className="py-2.5 px-4">P(Iceberg)</th>
                  <th className="py-2.5 px-4">Angle</th>
                  <th className="py-2.5 px-4">Pipeline</th>
                  <th className="py-2.5 px-4">Analyst Label</th>
                  <th className="py-2.5 px-4">Source</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-rule font-mono">
                {filteredHistory.slice(0, 50).map((row) => (
                  <tr key={row.id} className="hover:bg-paper-3 transition-colors">
                    <td className="py-2.5 px-3 text-muted num">#{row.id}</td>
                    <td className="py-2.5 px-4 text-ink-2">
                      {new Date(row.timestamp).toLocaleString()}
                    </td>
                    <td className="py-2.5 px-4">
                      <span className={row.predicted_class === 'ship' ? 'badge-ship' : 'badge-iceberg'}>
                        {row.predicted_class === 'ship' ? 'Ship' : 'Iceberg'}
                      </span>
                    </td>
                    <td className="py-2.5 px-4 font-semibold text-ink num">
                      {(row.confidence * 100).toFixed(1)}%
                    </td>
                    <td className="py-2.5 px-4 text-ink-2 num">
                      {(row.probability_iceberg * 100).toFixed(2)}%
                    </td>
                    <td className="py-2.5 px-4 text-muted num">
                      {row.inc_angle != null ? `${row.inc_angle.toFixed(1)}°` : 'N/A'}
                    </td>
                    <td className="py-2.5 px-4 text-cool font-mono text-xs">
                      {row.model_used === 'ensemble_v3_lite' || row.model_used === 'v3-lite'
                        ? 'Fast 4-Model (v3-lite)'
                        : row.model_used === 'ensemble_v3' || row.model_used === 'v3'
                          ? 'Ensemble (v3)'
                          : row.model_used === 'ensemble_v2' || row.model_used === 'v2'
                            ? 'Ensemble (v2)'
                            : row.model_used === 'resnet50' || row.model_used === 'v1'
                              ? 'ResNet50 (v1)'
                              : (row.model_used || 'ResNet50 (v1)')}
                    </td>
                    <td className="py-2.5 px-4 font-sans text-xs">
                      {row.analyst_label ? (
                        <span className="badge badge-ok">{row.analyst_label}</span>
                      ) : (
                        <span className="text-muted">Unreviewed</span>
                      )}
                    </td>
                    <td className="py-2.5 px-4 text-muted">{row.source}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </motion.div>
        </>
      )}
    </motion.div>
  );
}
