import { NESTED_CV_BENCHMARKS } from '../data/models';

/**
 * Renders the verified angle-free 5-fold `fold_coarse` nested-CV benchmark
 * comparison across live ONNX tiers (v3, v3-lite) and the offline GPU-tier
 * v4 (CROMA) research stack (N = 1,604).
 */
export default function BenchmarkTable() {
  return (
    <div className="console-panel p-5 space-y-4">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-2 border-b border-rule pb-3">
        <div>
          <h2 className="text-base font-semibold text-ink">
            Model Benchmark Comparison (Angle-Free 5-Fold Nested CV, N=1,604)
          </h2>
          <p className="text-xs text-muted mt-0.5">
            Strictly orbit/incidence-angle-grouped <code className="font-mono text-cool">fold_coarse</code> evaluation via{' '}
            <code className="font-mono text-ink-2">scripts/train_v4_sar_fm_colab.py --backbone croma</code>. Live Render CPU inference runs{' '}
            <code className="font-mono text-cool">v3</code> and <code className="font-mono text-cool">v3-lite</code> via ONNX Runtime;{' '}
            <code className="font-mono text-accent">v4 (CROMA)</code> is an offline GPU-tier research benchmark.
          </p>
        </div>
        <div className="flex items-center gap-1.5 flex-wrap shrink-0">
          <span className="badge font-mono text-ink-2">fold_coarse CV</span>
          <span className="badge badge-iceberg font-mono">PyTorch/CROMA Offline Only</span>
        </div>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full text-left text-xs divide-y divide-rule">
          <thead className="bg-paper-3 text-muted font-medium">
            <tr>
              <th scope="col" className="py-2.5 px-4">Model / Architecture</th>
              <th scope="col" className="py-2.5 px-4">Runtime Tier</th>
              <th scope="col" className="py-2.5 px-4 text-right">Accuracy</th>
              <th scope="col" className="py-2.5 px-4 text-right">LogLoss</th>
              <th scope="col" className="py-2.5 px-4 text-right">ROC-AUC</th>
              <th scope="col" className="py-2.5 px-4">Notes</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-rule">
            {NESTED_CV_BENCHMARKS.map((row) => (
              <tr
                key={row.id}
                className={
                  row.isHighlighted
                    ? 'bg-accent-soft/25 hover:bg-accent-soft/35 transition-colors'
                    : 'hover:bg-paper-3 transition-colors'
                }
              >
                <td className="py-2.5 px-4 font-medium text-ink whitespace-nowrap">
                  {row.label}
                </td>
                <td className="py-2.5 px-4 whitespace-nowrap">
                  <span
                    className={
                      !row.isOfflineBenchmark
                        ? row.id === 'v3'
                          ? 'badge badge-ship'
                          : 'badge bg-ok-soft text-ok border-ok/40'
                        : row.isHighlighted
                          ? 'badge badge-iceberg'
                          : 'badge'
                    }
                  >
                    {row.tier}
                  </span>
                </td>
                <td className="py-2.5 px-4 text-right font-mono num font-semibold text-ink">
                  {row.accuracyPct.toFixed(2)}%
                </td>
                <td className="py-2.5 px-4 text-right font-mono num text-ink whitespace-nowrap">
                  <span className={row.isHighlighted ? 'font-semibold text-accent' : ''}>
                    {row.logloss.toFixed(5)}
                  </span>
                  {row.deltaLogloss != null && (
                    <span className="ml-2 badge bg-ok-soft text-ok border-ok/40 font-mono">
                      {row.deltaLogloss.toFixed(5)}
                    </span>
                  )}
                </td>
                <td className="py-2.5 px-4 text-right font-mono num text-ink">
                  {row.rocAuc.toFixed(5)}
                </td>
                <td className="py-2.5 px-4 text-muted">
                  {row.notes}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="p-3 rounded-md bg-paper-3 border border-rule text-xs text-ink-2 leading-relaxed">
        <strong className="text-ink font-medium">Key takeaway:</strong> Sentinel-1 self-supervised pretraining (CROMA) adds orthogonal error diversity despite lower standalone accuracy (89.59% vs. 91.83%), cutting nested-CV LogLoss by{' '}
        <span className="font-mono text-ok">-0.01077</span> (to <span className="font-mono text-accent">0.18899</span>, clearing the <span className="font-mono">&lt; 0.1998</span> target at mean CROMA meta-weight <span className="font-mono">0.3906</span>), while per-fold temperature scaling corrects Fold-3 overconfidence. Production Render serving stays lightweight on ONNX <code className="font-mono text-cool">v3</code> and <code className="font-mono text-cool">v3-lite</code>.
      </div>
    </div>
  );
}
