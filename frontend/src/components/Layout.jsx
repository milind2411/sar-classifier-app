import { useState, useEffect } from 'react';
import { Link, NavLink, Outlet, useLocation } from 'react-router-dom';
import { useChip } from '../context/ChipContext';
import HistoryDrawer from './HistoryDrawer';
import CommandPalette from './CommandPalette';

const APP_ROUTES = ['/app', '/batch', '/scene', '/analytics'];

export default function Layout() {
  const { error } = useChip();
  const location = useLocation();
  const isAppScreen = APP_ROUTES.some((r) => location.pathname.startsWith(r));

  const [isPaletteOpen, setIsPaletteOpen] = useState(false);
  const [isHistoryOpen, setIsHistoryOpen] = useState(() => {
    return new URLSearchParams(window.location.search).get('history') === '1';
  });

  // Global ⌘K / Ctrl+K keyboard shortcut
  useEffect(() => {
    const handleGlobalKeyDown = (e) => {
      if ((e.metaKey || e.ctrlKey) && (e.key === 'k' || e.key === 'K')) {
        e.preventDefault();
        setIsPaletteOpen((prev) => !prev);
      }
    };
    window.addEventListener('keydown', handleGlobalKeyDown);
    return () => window.removeEventListener('keydown', handleGlobalKeyDown);
  }, []);

  const navLinks = [
    { to: '/', label: 'Overview' },
    { to: '/app', label: 'Workspace' },
    { to: '/batch', label: 'Batch ATR' },
    { to: '/scene', label: 'Scene ATR' },
    { to: '/analytics', label: 'Analytics' },
    { to: '/about', label: 'About' },
  ];

  return (
    <div className="min-h-screen flex flex-col relative bg-paper text-ink selection:bg-accent-soft selection:text-ink print:bg-paper print:text-ink">
      <a href="#main-content" className="skip-link">
        Skip to content
      </a>

      {/* ── Masthead Navigation ── */}
      <header className="relative z-[var(--z-sticky-nav)] border-b border-rule bg-paper-3 print:hidden">
        <div className="container-shell h-[var(--banner-height)] flex items-center justify-between gap-6">
          {/* Wordmark */}
          <Link
            to="/"
            aria-label="SAR Vision home"
            className="flex items-center gap-3 text-ink hover:text-ink-2 transition-colors duration-short shrink-0"
          >
            <span className="w-8 h-8 rounded-pill bg-paper-2 border border-rule flex items-center justify-center">
              <svg
                xmlns="http://www.w3.org/2000/svg"
                className="w-4 h-4 text-cool"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={1.75}
                aria-hidden="true"
              >
                <circle cx="12" cy="12" r="9" strokeDasharray="3 3" />
                <circle cx="12" cy="12" r="3" />
                <path strokeLinecap="round" strokeLinejoin="round" d="M12 3v3m0 12v3M3 12h3m12 0h3" />
              </svg>
            </span>
            <span className="font-display font-medium text-base tracking-tight text-ink">
              SAR Vision
            </span>
          </Link>

          {/* Inline Navigation Links */}
          <nav aria-label="Primary navigation" className="flex items-center gap-5 overflow-x-auto no-scrollbar">
            {navLinks.map((link) => (
              <NavLink
                key={link.to}
                to={link.to}
                end={link.to === '/'}
                className={({ isActive }) =>
                  `py-2 text-sm font-medium border-b-2 transition-colors duration-micro whitespace-nowrap ${isActive
                    ? 'border-accent text-ink'
                    : 'border-transparent text-muted hover:text-ink'
                  }`
                }
              >
                {link.label}
              </NavLink>
            ))}
          </nav>

          {/* Utilities: Search & History */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => setIsPaletteOpen(true)}
              title="Open Command Palette (Ctrl+K)"
              aria-label="Command palette shortcut"
              className="btn-quiet min-h-[36px] px-3 text-sm"
            >
              <svg
                xmlns="http://www.w3.org/2000/svg"
                className="w-4 h-4 text-muted"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={1.75}
                aria-hidden="true"
              >
                <path strokeLinecap="round" strokeLinejoin="round" d="M21 21l-5.197-5.197m0 0A7.5 7.5 0 105.196 5.196a7.5 7.5 0 0010.607 10.607z" />
              </svg>
              <span className="hidden sm:inline">Search</span>
              <kbd className="text-xs font-mono px-1.5 py-0.5 rounded bg-paper-3 text-muted border border-rule">
                ⌘K
              </kbd>
            </button>

            <button
              type="button"
              onClick={() => setIsHistoryOpen(true)}
              title="View Prediction History"
              aria-label="View Prediction History"
              className="btn-quiet min-h-[36px] px-3 text-sm"
            >
              <svg
                xmlns="http://www.w3.org/2000/svg"
                className="w-4 h-4 text-muted"
                fill="none"
                viewBox="0 0 24 24"
                stroke="currentColor"
                strokeWidth={1.75}
                aria-hidden="true"
              >
                <path strokeLinecap="round" strokeLinejoin="round" d="M12 6v6h4.5m4.5 0a9 9 0 11-18 0 9 9 0 0118 0z" />
              </svg>
              <span className="hidden sm:inline">History</span>
            </button>
          </div>
        </div>
      </header>

      {/* ── Main Content Outlet ── */}
      <main
        id="main-content"
        className={`relative z-[var(--z-base)] flex-1 container-shell py-8 w-full ${isAppScreen ? 'app-screen' : ''
          }`}
      >
        {error && !error.includes('runs on free hosting') && !error.includes('timed out') && (
          <div
            role="alert"
            className="mb-6 px-4 py-3 bg-bad-soft border border-bad rounded-pill text-ink text-sm"
          >
            {error}
          </div>
        )}
        <Outlet />
      </main>

      {/* ── Mast Footer ── */}
      <footer className="relative z-[var(--z-base)] border-t border-rule bg-paper-3 py-10 print:hidden">
        <div className="container-shell grid grid-cols-1 md:grid-cols-12 gap-8 items-start">
          <div className="md:col-span-6 space-y-2">
            <span className="font-display font-medium text-lg text-ink block">
              SAR Vision
            </span>
            <p className="text-sm text-muted max-w-[48ch]">
              Sentinel-1 C-band target recognition between surface vessels and glacial icebergs using angle-free ONNX ensembles (v3-lite / v3), Mondrian conformal uncertainty gates, and CA-CFAR wide-scene detection.
            </p>
          </div>

          <div className="md:col-span-6 flex flex-col sm:flex-row md:justify-end gap-6 sm:gap-10 text-sm">
            <div className="space-y-1.5">
              <div className="text-ink-2 font-medium">Documentation</div>
              <div className="flex flex-col gap-1 text-muted">
                <Link to="/about" className="hover:text-ink transition-colors duration-micro">
                  Technical specifications
                </Link>
                <Link to="/privacy" className="hover:text-ink transition-colors duration-micro">
                  Privacy policy
                </Link>
              </div>
            </div>

            <div className="space-y-1.5">
              <div className="text-ink-2 font-medium">Source</div>
              <div className="flex flex-col gap-1 text-muted">
                <a
                  href="https://github.com/milind2411/sar-classifier-app"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="inline-flex items-center gap-1.5 hover:text-ink transition-colors duration-micro"
                  title="GitHub Repository: milind2411/sar-classifier-app"
                >
                  <svg className="w-4 h-4 fill-current shrink-0" viewBox="0 0 24 24" aria-hidden="true">
                    <path
                      fillRule="evenodd"
                      clipRule="evenodd"
                      d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.53 1.032 1.53 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z"
                    />
                  </svg>
                  <span>github.com/milind2411/sar-classifier-app</span>
                </a>
                <span className="text-muted">Educational and portfolio demonstration</span>
              </div>
            </div>
          </div>
        </div>
      </footer>

      {/* ── Slide-out Prediction History Drawer ── */}
      <HistoryDrawer isOpen={isHistoryOpen} onClose={() => setIsHistoryOpen(false)} />

      {/* ── S1-ATR Command Palette (⌘K / Ctrl+K) ── */}
      <CommandPalette
        isOpen={isPaletteOpen}
        onClose={() => setIsPaletteOpen(false)}
        onOpenHistory={() => setIsHistoryOpen(true)}
      />
    </div>
  );
}
