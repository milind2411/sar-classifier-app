import { useState, useEffect, useMemo } from 'react';
import { motion } from 'framer-motion';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  PieChart,
  Pie,
  Cell,
  XAxis,
  YAxis,
  Tooltip,
} from 'recharts';
import { getHistory } from '../api';
import { useChip } from '../context/ChipContext';
import useDocumentTitle from '../hooks/useDocumentTitle';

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

  if (loading) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[50vh] text-center space-y-3">
        <div className="w-8 h-8 rounded-full border-2 border-rule border-t-cool motion-safe:animate-spin motion-reduce:animate-none" aria-hidden="true" />
        <span className="text-xs text-muted">Loading telemetry audit data…</span>
      </div>
    );
  }

  if (isDisabled) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[50vh] text-center p-6">
        <div className="console-panel p-8 max-w-md w-full space-y-4">
          <div className="w-12 h-12 rounded-md bg-paper-3 border border-rule flex items-center justify-center mx-auto text-muted">
            <svg xmlns="http://www.w3.org/2000/svg" className="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5} aria-hidden="true">
              <path strokeLinecap="round" strokeLinejoin="round" d="M18.364 18.364A9 9 0 005.636 5.636m12.728 12.728A9 9 0 015.636 5.636m12.728 12.728L5.636 5.636" />
            </svg>
          </div>
          <div>
            <h1 className="text-lg font-semibold text-ink">Prediction History</h1>
            <p className="text-sm text-muted mt-1">History is disabled on this deployment.</p>
          </div>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[50vh] text-center p-6">
        <div className="p-4 rounded-md bg-bad-soft border border-bad/40 text-bad text-sm max-w-md w-full space-y-2">
          <p className="font-semibold">Failed to load analytics</p>
          <p className="text-xs">{error}</p>
        </div>
      </div>
    );
  }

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
            Historical evaluation counts, confidence distribution, and viewing geometry across recorded passes ({stats.total} records).
          </p>
        </div>
      </motion.div>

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
                className={`px-3 py-1 rounded transition-colors capitalize whitespace-nowrap cursor-pointer focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px ${
                  filterClass === cls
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
                      {row.model_used === 'ensemble_v3' || row.model_used === 'v3'
                        ? 'Ensemble (v3)'
                        : row.model_used === 'ensemble_v2' || row.model_used === 'v2'
                          ? 'Ensemble (v2)'
                          : row.model_used === 'resnet50' || row.model_used === 'v1'
                            ? 'ResNet50 (v1)'
                            : (row.model_used || 'ResNet50 (v1)')}
                    </td>
                    <td className="py-2.5 px-4 text-muted">{row.source}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </motion.div>
    </motion.div>
  );
}
