import { useMemo } from 'react';
import { motion, useReducedMotion } from 'framer-motion';
import {
  ComposedChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine, ReferenceArea, Area,
} from 'recharts';

/**
 * Interactive chart showing how the model's P(iceberg) changes as the
 * incidence angle input is swept, holding the chip image fixed.
 * Features dual-zone shading (Iceberg vs Ship), crossover detection, and stability analysis.
 */
export default function AngleSensitivityChart({ data, currentAngle }) {
  const shouldReduceMotion = useReducedMotion();
  const analysis = useMemo(() => {
    if (!data || data.length < 2) return null;
    let minP = 1.0;
    let maxP = 0.0;
    let crossoverPoint = null;

    for (let i = 0; i < data.length; i++) {
      const p = data[i].probability_iceberg;
      if (p < minP) minP = p;
      if (p > maxP) maxP = p;

      if (i < data.length - 1) {
        const pNext = data[i + 1].probability_iceberg;
        if ((p - 0.5) * (pNext - 0.5) <= 0 && p !== pNext) {
          const t = (0.5 - p) / (pNext - p);
          const angle = data[i].angle + t * (data[i + 1].angle - data[i].angle);
          const direction = pNext > p ? 'Ship to Iceberg' : 'Iceberg to Ship';
          crossoverPoint = { angle: parseFloat(angle.toFixed(1)), direction };
        }
      }
    }

    const isCrossing = crossoverPoint !== null;
    const allShip = maxP < 0.5;
    const allIceberg = minP >= 0.5;

    return {
      minP,
      maxP,
      crossoverPoint,
      isCrossing,
      allShip,
      allIceberg,
    };
  }, [data]);

  if (!data || data.length === 0) return null;

  return (
    <motion.div
      initial={shouldReduceMotion ? false : { opacity: 0, y: 8 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.25, ease: 'easeOut' }}
      className="console-panel p-6 space-y-4"
    >
      <div className="flex items-start justify-between gap-3">
        <div>
          <h3 className="text-lg font-semibold text-ink mb-0.5">
            Incidence Angle Sensitivity
          </h3>
          <p className="text-muted text-xs">
            Estimated P(iceberg) across viewing geometry with chip imagery held constant
          </p>
        </div>
        {analysis?.isCrossing ? (
          <span className="badge border-accent/40 bg-accent-soft text-accent shrink-0">
            Angle sensitive
          </span>
        ) : (
          <span className="badge badge-ok shrink-0">
            Angle invariant
          </span>
        )}
      </div>

      <div className="h-64">
        <ResponsiveContainer width="100%" height="100%">
          <ComposedChart data={data} margin={{ top: 10, right: 20, bottom: 5, left: 10 }}>
            <defs>
              <linearGradient id="probGradient" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="var(--color-cool)" stopOpacity={0.28} />
                <stop offset="100%" stopColor="var(--color-cool)" stopOpacity={0} />
              </linearGradient>
            </defs>

            <ReferenceArea
              y1={0.5}
              y2={1.0}
              fill="var(--color-accent)"
              fillOpacity={0.05}
            />
            <ReferenceArea
              y1={0.0}
              y2={0.5}
              fill="var(--color-cool)"
              fillOpacity={0.05}
            />

            <CartesianGrid
              strokeDasharray="3 3"
              stroke="var(--color-grid-line)"
              vertical={false}
            />
            <XAxis
              dataKey="angle"
              stroke="var(--color-muted)"
              fontSize={11}
              tickLine={false}
              label={{
                value: 'Incidence angle (deg)',
                position: 'insideBottom',
                offset: -2,
                style: { fill: 'var(--color-muted)', fontSize: 11 },
              }}
            />
            <YAxis
              domain={[0, 1]}
              stroke="var(--color-muted)"
              fontSize={11}
              tickLine={false}
              tickFormatter={(v) => `${(v * 100).toFixed(0)}%`}
              label={{
                value: 'P(iceberg)',
                angle: -90,
                position: 'insideLeft',
                offset: 10,
                style: { fill: 'var(--color-muted)', fontSize: 11 },
              }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: 'var(--color-paper-2)',
                border: '1px solid var(--color-rule-2)',
                borderRadius: '6px',
                fontSize: 12,
                color: 'var(--color-ink)',
              }}
              labelStyle={{ color: 'var(--color-muted)' }}
              formatter={(value) => [`${(value * 100).toFixed(2)}%`, 'P(iceberg)']}
              labelFormatter={(label) => `Angle: ${label}°`}
            />

            <ReferenceLine
              y={0.5}
              stroke="var(--color-accent)"
              strokeDasharray="6 4"
              strokeOpacity={0.75}
              label={{
                value: '50% threshold',
                position: 'right',
                style: { fill: 'var(--color-accent)', fontSize: 10 },
              }}
            />

            {analysis?.crossoverPoint && (
              <ReferenceLine
                x={analysis.crossoverPoint.angle}
                stroke="var(--color-accent)"
                strokeDasharray="3 3"
                label={{
                  value: `Flip: ${analysis.crossoverPoint.angle}°`,
                  position: 'insideTopLeft',
                  style: { fill: 'var(--color-accent)', fontSize: 10, fontWeight: 600 },
                }}
              />
            )}

            {currentAngle != null && (
              <ReferenceLine
                x={currentAngle}
                stroke="var(--color-ok)"
                strokeDasharray="4 3"
                strokeOpacity={0.85}
                label={{
                  value: `Observed (${currentAngle.toFixed(1)}°)`,
                  position: 'top',
                  style: { fill: 'var(--color-ok)', fontSize: 10 },
                }}
              />
            )}

            <Area
              type="monotone"
              dataKey="probability_iceberg"
              stroke="none"
              fill="url(#probGradient)"
            />
            <Line
              type="monotone"
              dataKey="probability_iceberg"
              stroke="var(--color-cool)"
              strokeWidth={2.5}
              dot={{ r: 3.5, fill: 'var(--color-paper)', stroke: 'var(--color-cool)', strokeWidth: 2 }}
              activeDot={{ r: 5.5, fill: 'var(--color-cool)', stroke: 'var(--color-ink)', strokeWidth: 2 }}
            />
          </ComposedChart>
        </ResponsiveContainer>
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 text-xs border-t border-rule">
        <div className="flex items-center gap-4 text-muted">
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-accent-soft border border-accent/50 inline-block" aria-hidden="true" />
            <span>Iceberg zone (&gt;50%)</span>
          </span>
          <span className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-sm bg-cool-soft border border-cool/50 inline-block" aria-hidden="true" />
            <span>Ship zone (&lt;50%)</span>
          </span>
        </div>
        {currentAngle != null && (
          <span className="text-ok text-xs">
            Observed pass: <span className="num">{currentAngle.toFixed(1)}°</span>
          </span>
        )}
      </div>

      <div className="p-3 rounded-md bg-paper-3 border border-rule text-xs text-ink-2 leading-relaxed">
        {analysis?.isCrossing ? (
          <span className="flex items-start gap-2">
            <svg className="w-4 h-4 shrink-0 mt-0.5 text-accent" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z" />
              <line x1="12" y1="9" x2="12" y2="13" />
              <line x1="12" y1="17" x2="12.01" y2="17" />
            </svg>
            <span>
              <strong className="text-ink">Decision boundary crossing at {analysis.crossoverPoint.angle}° ({analysis.crossoverPoint.direction}):</strong> At steeper look angles the model predicts one class and flips to the other at shallower grazing angles. Secondary verification is recommended.
            </span>
          </span>
        ) : analysis?.allShip ? (
          <span className="flex items-start gap-2">
            <svg className="w-4 h-4 shrink-0 mt-0.5 text-ok" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <polyline points="20 6 9 17 4 12" />
            </svg>
            <span>
              <strong className="text-ink">Consistent ship classification:</strong> Estimated iceberg probability remains below the 50% threshold across all evaluated incidence angles ({analysis.minP ? (analysis.minP * 100).toFixed(1) : 0}% to {(analysis.maxP * 100).toFixed(1)}%).
            </span>
          </span>
        ) : (
          <span className="flex items-start gap-2">
            <svg className="w-4 h-4 shrink-0 mt-0.5 text-accent" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <polyline points="20 6 9 17 4 12" />
            </svg>
            <span>
              <strong className="text-ink">Consistent iceberg classification:</strong> Estimated iceberg probability exceeds 50% across all evaluated incidence angles ({(analysis?.minP * 100).toFixed(1)}% to {(analysis?.maxP * 100).toFixed(1)}%).
            </span>
          </span>
        )}
      </div>
    </motion.div>
  );
}
