import { Suspense, lazy } from 'react';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { ChipProvider } from './context/ChipContext';
import Layout from './components/Layout';
import LandingPage from './pages/LandingPage';

const AnalysisPage = lazy(() => import('./pages/AnalysisPage'));
const AboutPage = lazy(() => import('./pages/AboutPage'));
const BatchPage = lazy(() => import('./pages/BatchPage'));
const AnalyticsPage = lazy(() => import('./pages/AnalyticsPage'));
const PrivacyPage = lazy(() => import('./pages/PrivacyPage'));
const ScenePage = lazy(() => import('./pages/ScenePage'));
const NotFoundPage = lazy(() => import('./pages/NotFoundPage'));

function RouteLoadingFallback() {
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex flex-col items-center justify-center min-h-[45vh] text-center space-y-3"
    >
      <div
        className="w-8 h-8 rounded-full border-2 border-rule border-t-accent motion-safe:animate-spin motion-reduce:animate-none"
        aria-hidden="true"
      />
      <span className="text-xs font-mono text-muted">Loading workstation module…</span>
    </div>
  );
}

export default function App() {
  return (
    <BrowserRouter>
      <ChipProvider>
        <Suspense fallback={<RouteLoadingFallback />}>
          <Routes>
            <Route element={<Layout />}>
              <Route path="/" element={<LandingPage />} />
              <Route path="/app" element={<AnalysisPage />} />
              <Route path="/batch" element={<BatchPage />} />
              <Route path="/scene" element={<ScenePage />} />
              <Route path="/analytics" element={<AnalyticsPage />} />
              <Route path="/privacy" element={<PrivacyPage />} />
              <Route path="/compare" element={<Navigate to="/app?tab=compare" replace />} />
              <Route path="/angle" element={<Navigate to="/app?tab=sweep" replace />} />
              <Route path="/about" element={<AboutPage />} />
              <Route path="*" element={<NotFoundPage />} />
            </Route>
          </Routes>
        </Suspense>
      </ChipProvider>
    </BrowserRouter>
  );
}
