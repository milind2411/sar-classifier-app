import { useState } from 'react';
import { useChip } from '../context/ChipContext';

export default function DatasetSelector({ variant = 'showcase', onSelectCustom }) {
  const { sampleDatasets, loadSample, loading, chip } = useChip();
  const [filter, setFilter] = useState('all'); // 'all' | 'ship' | 'iceberg' | 'edge'
  const [loadingId, setLoadingId] = useState(null);

  const filteredDatasets = (sampleDatasets || []).filter((item) => {
    if (filter === 'ship') return item.target_type === 'ship';
    if (filter === 'iceberg') return item.target_type === 'iceberg';
    if (filter === 'edge') return item.tags?.includes('Edge Case') || item.tcr_db < 6;
    return true;
  });

  const handleSelect = async (dataset) => {
    setLoadingId(dataset.id);
    try {
      await loadSample(dataset.id);
    } finally {
      setLoadingId(null);
    }
  };

  // ── Compact Switcher Variant (Rendered inside active Studio Workspace) ──
  if (variant === 'switcher') {
    return (
      <div className="console-panel p-2.5 flex items-center justify-between gap-3 flex-wrap">
        <span className="text-xs font-medium text-ink-2 shrink-0 pl-1">
          Select target:
        </span>

        <div className="flex items-center gap-1.5 overflow-x-auto py-0.5 max-w-full no-scrollbar">
          {(sampleDatasets || []).map((s) => {
            const isActive = chip?.name === `${s.id}.json` || chip?.id === s.id;
            const isTargetLoading = loading && loadingId === s.id;
            const isIceberg = s.target_type === 'iceberg';
            return (
              <button
                key={s.id}
                type="button"
                disabled={loading}
                onClick={() => handleSelect(s)}
                className={`px-2.5 py-1 rounded-pill text-xs transition-colors duration-micro flex items-center gap-1.5 cursor-pointer border ${isActive
                  ? isIceberg
                    ? 'bg-accent-soft border-accent text-accent font-medium'
                    : 'bg-cool-soft border-cool text-cool font-medium'
                  : 'bg-paper-3 border-rule text-ink-2 hover:text-ink hover:border-rule-2'
                  }`}
              >
                {isTargetLoading ? (
                  <span
                    aria-hidden="true"
                    className="w-2.5 h-2.5 border-2 border-cool border-t-transparent rounded-full animate-spin"
                  />
                ) : (
                  <span
                    aria-hidden="true"
                    className={`w-1.5 h-1.5 rounded-full ${isIceberg ? 'bg-accent' : 'bg-cool'
                      }`}
                  />
                )}
                <span>{s.title.replace(/ (Alpha|Bravo|Charlie|Delta|Echo|Foxtrot|Kilo|Lima|Juliet)/, '')}</span>
                <span className="num text-[11px] text-muted">{s.inc_angle}°</span>
              </button>
            );
          })}
        </div>

        {onSelectCustom && (
          <button
            type="button"
            onClick={onSelectCustom}
            className="btn-quiet min-h-[30px] px-2.5 text-xs shrink-0"
          >
            + Custom file
          </button>
        )}
      </div>
    );
  }

  // ── Full Showcase Grid Variant (Rendered in Empty State) ──
  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h3 className="text-sm font-medium text-ink flex items-center gap-2">
            <span>Sentinel-1 benchmark targets</span>
            <span className="badge num text-muted">
              {(sampleDatasets || []).length} available
            </span>
          </h3>
          <p className="text-muted text-xs mt-0.5">
            Select a curated chip to load its raw radar channels into the workspace.
          </p>
        </div>

        {/* Filter Controls */}
        <div
          role="group"
          aria-label="Filter targets"
          className="flex items-center gap-1 bg-paper-3 p-1 rounded-pill border border-rule text-xs"
        >
          {[
            { id: 'all', label: `All (${(sampleDatasets || []).length})` },
            { id: 'ship', label: 'Ships (6)' },
            { id: 'iceberg', label: 'Icebergs (3)' },
            { id: 'edge', label: 'Edge cases' },
          ].map((f) => (
            <button
              key={f.id}
              type="button"
              onClick={() => setFilter(f.id)}
              className={`px-2.5 py-1 rounded-pill transition-colors duration-micro cursor-pointer ${filter === f.id
                ? 'bg-paper-2 text-ink font-medium border border-rule-2'
                : 'text-muted hover:text-ink border border-transparent'
                }`}
            >
              {f.label}
            </button>
          ))}
        </div>
      </div>

      {/* Dataset Grid */}
      <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
        {filteredDatasets.map((target) => {
          const isIceberg = target.target_type === 'iceberg';
          const isTargetLoading = loading && loadingId === target.id;
          return (
            <div
              key={target.id}
              className="console-panel p-4 flex flex-col justify-between space-y-3"
            >
              <div className="space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className={`badge ${isIceberg ? 'badge-iceberg' : 'badge-ship'}`}>
                    {isIceberg ? 'Iceberg' : 'Vessel'}
                  </span>
                  <span className="num text-xs text-muted">
                    θ = {target.inc_angle.toFixed(1)}°
                  </span>
                </div>

                <div>
                  <h4 className="text-sm font-medium text-ink">{target.title}</h4>
                  <p className="text-xs text-muted mt-1 line-clamp-2 leading-relaxed">
                    {target.description}
                  </p>
                </div>
              </div>

              <div className="pt-2.5 border-t border-rule flex items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-1.5 text-muted">
                  <span>Contrast:</span>
                  <span className={`num font-medium ${target.tcr_db >= 6 ? 'text-ok' : 'text-accent'}`}>
                    +{target.tcr_db.toFixed(1)} dB
                  </span>
                </div>

                <button
                  type="button"
                  disabled={loading}
                  onClick={() => handleSelect(target)}
                  className="btn-quiet min-h-[30px] px-2.5 text-xs text-cool"
                >
                  {isTargetLoading ? 'Loading…' : 'Inspect'}
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
