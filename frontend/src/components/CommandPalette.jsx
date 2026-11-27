import { useState, useEffect, useRef, useMemo } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import { motion, AnimatePresence, useReducedMotion } from 'framer-motion';
import { useChip } from '../context/ChipContext';
import { MODEL_OPTIONS, getModelMeta } from '../data/models';

export default function CommandPalette({ isOpen, onClose, onOpenHistory }) {
  const shouldReduceMotion = useReducedMotion();
  const navigate = useNavigate();
  const location = useLocation();
  const {
    chip,
    loadSample,
    sampleDatasets,
    handleClassify,
    handleRunComparison,
    handleGradcam,
    handleAngleSweep,
    handleExportReport,
    result,
    selectedModel,
    setSelectedModel,
  } = useChip();

  const [query, setQuery] = useState('');
  const [selectedIndex, setSelectedIndex] = useState(0);
  const inputRef = useRef(null);
  const listRef = useRef(null);

  useEffect(() => {
    if (isOpen) {
      setQuery('');
      setSelectedIndex(0);
      setTimeout(() => inputRef.current?.focus(), 50);
    }
  }, [isOpen]);

  const commands = useMemo(() => {
    const items = [
      {
        id: 'nav-analysis',
        category: 'Navigation',
        title: 'Analysis Workstation',
        description: 'Primary single-target radar canvas, band inspector, and telemetry',
        shortcut: 'G A',
        keywords: 'app analysis console canvas radar image',
        action: () => {
          navigate('/app');
          onClose();
        },
      },
      {
        id: 'nav-batch',
        category: 'Navigation',
        title: 'Batch Processing Workstation',
        description: 'Multi-target ATR analysis (up to 50 chips)',
        shortcut: 'G B',
        keywords: 'batch upload multi chips high throughput bulk',
        action: () => {
          navigate('/batch');
          onClose();
        },
      },
      {
        id: 'nav-scene',
        category: 'Navigation',
        title: 'Full Scene ATR Workstation',
        description: 'Wide-area raster ingestion, CA-CFAR prescreening and target triage',
        shortcut: 'G S',
        keywords: 'scene cfar raster wide area surveillance prescreener triage',
        action: () => {
          navigate('/scene');
          onClose();
        },
      },
      {
        id: 'nav-analytics',
        category: 'Navigation',
        title: 'Telemetry & Prediction Analytics',
        description: 'Historical audit metrics, confidence distribution, and radar SNR telemetry',
        shortcut: 'G Y',
        keywords: 'analytics charts stats pie bar telemetry snr kpi trends audit distribution',
        action: () => {
          navigate('/analytics');
          onClose();
        },
      },
      {
        id: 'nav-compare',
        category: 'Navigation',
        title: 'Model Comparison [ResNet50 (v1)]',
        description: 'ResNet50 (v1) deep learning vs. GLCM + XGBoost baseline benchmark',
        shortcut: 'G C',
        keywords: 'compare model xgboost benchmark glcm texture resnet v1',
        action: () => {
          navigate('/app');
          onClose();
        },
      },
      {
        id: 'nav-angle',
        category: 'Navigation',
        title: 'Incidence Angle Sweep [ResNet50 (v1)]',
        description: 'Sensitivity curve across orbital angles (30 deg to 46 deg) using ResNet50 (v1)',
        shortcut: 'G S',
        keywords: 'angle sweep sensitivity orbital curve geometry resnet v1',
        action: () => {
          navigate('/app');
          onClose();
        },
      },
      {
        id: 'nav-history',
        category: 'Navigation',
        title: 'Prediction Audit History',
        description: 'View audit log of past inferences and SNR telemetry',
        shortcut: 'G H',
        keywords: 'history audit sqlite log predictions',
        action: () => {
          onClose();
          onOpenHistory?.();
        },
      },
      {
        id: 'nav-overview',
        category: 'Navigation',
        title: 'Project Overview',
        description: 'Landing overview and model evaluation disclosure',
        shortcut: 'G O',
        keywords: 'overview landing home summary hero',
        action: () => {
          navigate('/');
          onClose();
        },
      },
      {
        id: 'nav-about',
        category: 'Navigation',
        title: 'About & Technical Specifications',
        description: 'Physical radar challenge, pipeline, dataset provenance, and disclosures',
        shortcut: 'G I',
        keywords: 'about info specs architecture sentinel dataset physics disclosures',
        action: () => {
          navigate('/about');
          onClose();
        },
      },
      {
        id: 'action-classify',
        category: 'Actions',
        title: 'Run Target Classification',
        description: chip
          ? `Classify target "${chip.name || 'loaded chip'}" with active model (${getModelMeta(selectedModel).pillLabel})`
          : 'Requires a chip to be loaded first',
        disabled: !chip,
        shortcut: 'Enter',
        keywords: 'classify predict run inference model evaluate v1 v2 v3',
        action: () => {
          if (chip) {
            handleClassify();
            if (location.pathname !== '/app') navigate('/app');
            onClose();
          }
        },
      },
      {
        id: 'action-select-v1',
        category: 'Model selection',
        title: 'Select Model: ResNet50 (v1)',
        description: selectedModel === 'v1'
          ? 'Active: dual-branch ResNet50 fusion with incidence angle'
          : 'Switch active classification model to v1 ResNet50',
        shortcut: 'M 1',
        keywords: 'model v1 resnet50 switch select dual branch angle',
        action: () => {
          setSelectedModel('v1');
          onClose();
        },
      },
      {
        id: 'action-select-v2',
        category: 'Model selection',
        title: 'Select Model: Ensemble (v2)',
        description: selectedModel === 'v2'
          ? 'Active: image-only ensemble (EfficientNetV2-S + Small CNN, review threshold)'
          : 'Switch active classification model to v2 image-only ensemble',
        shortcut: 'M 2',
        keywords: 'model v2 ensemble effv2s small cnn tta review threshold switch',
        action: () => {
          setSelectedModel('v2');
          onClose();
        },
      },
      {
        id: 'action-select-v3',
        category: 'Model selection',
        title: 'Select Model: Ensemble (v3)',
        description: selectedModel === 'v3'
          ? 'Active: angle-free 6-model hybrid ensemble (CNNs + XGBoost + logistic stacking)'
          : 'Switch active classification model to v3 angle-free hybrid ensemble',
        shortcut: 'M 3',
        keywords: 'model v3 ensemble hybrid convnext densenet small cnn xgboost stack tta review threshold switch',
        action: () => {
          setSelectedModel('v3');
          onClose();
        },
      },
      {
        id: 'action-select-v3-lite',
        category: 'Model selection',
        title: 'Select Model: v3-lite (Fast 4-Model)',
        description: selectedModel === 'v3-lite'
          ? 'Active: native 4-model angle-free stack without legacy v2 branches'
          : 'Switch active classification model to v3-lite fast 4-model stack',
        shortcut: 'M L',
        keywords: 'model v3-lite lite fast native 4 model convnext densenet small cnn xgboost stack switch',
        action: () => {
          setSelectedModel('v3-lite');
          onClose();
        },
      },
      {
        id: 'action-compare',
        category: 'Actions',
        title: 'Benchmark Models (Compare) [ResNet50 (v1)]',
        description: chip
          ? 'Run ResNet50 (v1) and XGBoost simultaneously with consensus telemetry'
          : 'Requires a chip to be loaded first',
        disabled: !chip,
        shortcut: 'CMP',
        keywords: 'compare benchmark duel consensus resnet xgboost v1',
        action: () => {
          if (chip) {
            handleRunComparison();
            if (location.pathname !== '/app') navigate('/app');
            onClose();
          }
        },
      },
      {
        id: 'action-gradcam',
        category: 'Actions',
        title: 'Generate Grad-CAM Attention Map [ResNet50 (v1)]',
        description: chip
          ? 'Compute spatial attribution heatmap on ResNet50 (v1) conv3_block4_3_conv'
          : 'Requires a chip to be loaded first',
        disabled: !chip,
        shortcut: 'XAI',
        keywords: 'gradcam explainability heatmap attention xai explain resnet v1',
        action: () => {
          if (chip) {
            handleGradcam();
            if (location.pathname !== '/app') navigate('/app');
            onClose();
          }
        },
      },
      {
        id: 'action-sweep',
        category: 'Actions',
        title: 'Run Incidence Angle Sweep [ResNet50 (v1)]',
        description: chip
          ? 'Simulate ResNet50 (v1) response across 30 deg to 46 deg (v2/v3 ignore angle)'
          : 'Requires a chip to be loaded first',
        disabled: !chip,
        shortcut: 'SWP',
        keywords: 'angle sweep sensitivity simulation curve resnet v1',
        action: () => {
          if (chip) {
            handleAngleSweep();
            if (location.pathname !== '/app') navigate('/app');
            onClose();
          }
        },
      },
      {
        id: 'action-export',
        category: 'Actions',
        title: 'Export ATR Classification Report',
        description: result
          ? 'Download classification summary (.txt)'
          : 'Requires completed classification result',
        disabled: !result,
        shortcut: 'EXP',
        keywords: 'export brief report download text summary',
        action: () => {
          if (result) {
            handleExportReport();
            onClose();
          }
        },
      },
      ...(sampleDatasets || []).map((s) => ({
        id: `sample-${s.id}`,
        category: 'Datasets',
        title: `Load ${s.title}`,
        description: `${s.target_type === 'iceberg' ? 'Iceberg' : 'Ship'} | angle ${s.inc_angle}° | ${s.scenario}`,
        shortcut: s.target_type === 'iceberg' ? 'ICE' : 'SHP',
        keywords: `sample target dataset ${s.target_type} ${s.title} ${s.tags?.join(' ')} ${s.scenario}`,
        action: () => {
          loadSample(s.id);
          if (location.pathname !== '/app') navigate('/app');
          onClose();
        },
      })),
    ];

    return items;
  }, [
    chip,
    result,
    sampleDatasets,
    loadSample,
    location.pathname,
    navigate,
    handleClassify,
    handleRunComparison,
    handleGradcam,
    handleAngleSweep,
    handleExportReport,
    onClose,
    onOpenHistory,
    selectedModel,
    setSelectedModel,
  ]);

  const filteredCommands = useMemo(() => {
    if (!query.trim()) return commands;
    const q = query.toLowerCase().trim();
    return commands.filter((cmd) => {
      const titleMatch = cmd.title.toLowerCase().includes(q);
      const descMatch = cmd.description.toLowerCase().includes(q);
      const catMatch = cmd.category.toLowerCase().includes(q);
      const keyMatch = cmd.keywords?.toLowerCase().includes(q);
      return titleMatch || descMatch || catMatch || keyMatch;
    });
  }, [commands, query]);

  useEffect(() => {
    setSelectedIndex(0);
  }, [query]);

  useEffect(() => {
    if (listRef.current) {
      const activeEl = listRef.current.querySelector('[data-selected="true"]');
      if (activeEl) {
        activeEl.scrollIntoView({ block: 'nearest', behavior: shouldReduceMotion ? 'auto' : 'smooth' });
      }
    }
  }, [selectedIndex, shouldReduceMotion]);

  const handleKeyDown = (e) => {
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setSelectedIndex((prev) => (prev + 1) % Math.max(1, filteredCommands.length));
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setSelectedIndex((prev) => (prev - 1 + filteredCommands.length) % Math.max(1, filteredCommands.length));
    } else if (e.key === 'Enter') {
      e.preventDefault();
      const selected = filteredCommands[selectedIndex];
      if (selected && !selected.disabled) {
        selected.action();
      }
    } else if (e.key === 'Escape') {
      e.preventDefault();
      onClose();
    }
  };

  return (
    <AnimatePresence>
      {isOpen && (
        <div className="fixed inset-0 z-50 flex items-start justify-center pt-20 px-4 sm:px-6">
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: shouldReduceMotion ? 0 : 0.14 }}
            onClick={onClose}
            aria-hidden="true"
            className="fixed inset-0 bg-overlay"
          />

          <motion.div
            role="dialog"
            aria-modal="true"
            aria-label="Command palette"
            initial={shouldReduceMotion ? { opacity: 0 } : { opacity: 0, y: -6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={shouldReduceMotion ? { opacity: 0 } : { opacity: 0, y: -6 }}
            transition={{ duration: shouldReduceMotion ? 0 : 0.15, ease: 'easeOut' }}
            className="relative z-10 w-full max-w-2xl bg-paper-2 border border-rule-2 rounded-md overflow-hidden"
            onKeyDown={handleKeyDown}
          >
            <div className="flex items-center gap-3 px-4 py-3.5 border-b border-rule bg-paper-3">
              <svg
                xmlns="http://www.w3.org/2000/svg"
                className="w-5 h-5 text-cool shrink-0"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={2}
                aria-hidden="true"
              >
                <path strokeLinecap="round" strokeLinejoin="round" d="M21 21l-5.197-5.197m0 0A7.5 7.5 0 105.196 5.196a7.5 7.5 0 0010.607 10.607z" />
              </svg>

              <input
                ref={inputRef}
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                aria-label="Command palette search input"
                placeholder="Type a command, route, or target name..."
                className="w-full bg-transparent text-sm text-ink placeholder:text-muted focus:outline-none focus-visible:outline-none font-mono"
              />

              {chip && (
                <span className="hidden sm:inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-cool-soft border border-cool/30 text-xs font-mono text-cool shrink-0">
                  {chip.name || 'Chip loaded'}
                </span>
              )}

              <button
                type="button"
                onClick={onClose}
                className="text-xs px-2 py-0.5 rounded bg-paper-2 text-muted border border-rule hover:text-ink transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px shrink-0 cursor-pointer"
              >
                ESC
              </button>
            </div>

            <div
              ref={listRef}
              className="max-h-[380px] overflow-y-auto p-2 divide-y divide-rule"
            >
              {filteredCommands.length === 0 ? (
                <div className="py-12 text-center text-muted text-xs">
                  No commands match &ldquo;{query}&rdquo;
                </div>
              ) : (
                filteredCommands.map((cmd, idx) => {
                  const isSelected = idx === selectedIndex;
                  return (
                    <button
                      key={cmd.id}
                      type="button"
                      data-selected={isSelected}
                      disabled={cmd.disabled}
                      onClick={() => !cmd.disabled && cmd.action()}
                      onMouseEnter={() => setSelectedIndex(idx)}
                      className={`
                        w-full text-left px-3 py-2.5 rounded-md transition-colors duration-100 flex items-center justify-between gap-3 group focus-visible:outline focus-visible:outline-2 focus-visible:outline-cool active:translate-y-px disabled:opacity-40 disabled:cursor-not-allowed
                        ${cmd.disabled ? 'cursor-not-allowed' : 'cursor-pointer'}
                        ${isSelected
                          ? 'bg-cool-soft border border-cool/40 text-ink'
                          : 'hover:bg-paper-3 border border-transparent text-ink-2'
                        }
                      `}
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <span className="text-xs font-mono px-1.5 py-0.5 rounded bg-paper-3 border border-rule text-muted shrink-0">
                          {cmd.category}
                        </span>
                        <div className="min-w-0">
                          <p className="text-xs font-medium text-ink group-hover:text-cool transition-colors truncate">
                            {cmd.title}
                          </p>
                          <p className="text-xs text-muted truncate mt-0.5">
                            {cmd.description}
                          </p>
                        </div>
                      </div>

                      <div className="flex items-center gap-2 shrink-0">
                        {cmd.shortcut && (
                          <kbd className="text-xs font-mono px-1.5 py-0.5 rounded bg-paper-3 text-muted border border-rule">
                            {cmd.shortcut}
                          </kbd>
                        )}
                      </div>
                    </button>
                  );
                })
              )}
            </div>

            <div className="px-4 py-2 bg-paper-3 border-t border-rule flex items-center justify-between text-xs text-muted">
              <div className="flex items-center gap-3">
                <span>Arrows: navigate</span>
                <span>Enter: execute</span>
                <span>Esc: close</span>
              </div>
              <span className="text-cool">
                SAR Vision Console
              </span>
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
}
