/**
 * API client for the SAR Classifier backend.
 *
 * All preprocessing (Lee filtering, normalization) happens server-side.
 * The frontend sends raw bands + angle exactly as stored in the .npy files.
 */

import { SAMPLE_DATASETS } from './data/sampleDatasets';
import { generateSyntheticSampleChip } from './data/syntheticChips';

const RAW_BASE = (import.meta.env.VITE_API_BASE_URL || '/api').trim();
const BASE = RAW_BASE.replace(/\/+$/, '');

function isJsonResponse(res) {
  const ct = (res.headers.get('content-type') || '').toLowerCase();
  return ct.includes('application/json') || ct.includes('+json');
}

async function parseJsonSafe(res, fallbackLabel = 'API response') {
  const text = await res.text();
  if (!text) return {};
  if (!isJsonResponse(res) && text.trimStart().startsWith('<')) {
    throw new Error(`${fallbackLabel} returned HTML instead of JSON (endpoint unavailable or warming up)`);
  }
  try {
    return JSON.parse(text);
  } catch {
    throw new Error(`${fallbackLabel} returned invalid JSON (HTTP ${res.status})`);
  }
}

/**
 * Derive health endpoint URL from base URL.
 * In dev: returns '/health' (proxied by Vite to http://127.0.0.1:8000).
 * With absolute VITE_API_BASE_URL: extracts origin and points to `${origin}/health`.
 */
function getHealthUrl() {
  if (BASE.startsWith('http://') || BASE.startsWith('https://')) {
    try {
      return `${new URL(BASE).origin}/health`;
    } catch {
      return '/health';
    }
  }
  return '/health';
}

/**
 * Friendly operational notice displayed when free-tier backend is sleeping or spinning up.
 */
export const COLD_START_MESSAGE =
  'The analysis engine runs on free hosting and may take about a minute to wake up. Try again shortly.';

export function formatOomSuggestion(status = 502) {
  const codeLabel = status ? `HTTP ${status}` : 'gateway disconnect';
  return `Inference failed (${codeLabel} while engine health is OK — likely a 512 MB memory limit under heavy model load). Switch to v3-lite (Fast 4-Model) for reliable inference.`;
}

export const OOM_502_SUGGESTION = formatOomSuggestion(502);

/**
 * Timeout in milliseconds sized safely above free-tier container cold start (90 seconds).
 */
export const REQUEST_TIMEOUT_MS = 90_000;

const RETRY_BACKOFF_MS = [3_000, 6_000];

let activeColdStartRetries = 0;
const coldStartRetryListeners = new Set();

function notifyColdStartRetryListeners() {
  const active = activeColdStartRetries > 0;
  coldStartRetryListeners.forEach((listener) => {
    try {
      listener(active);
    } catch {
      // ignore listener errors
    }
  });
}

export function subscribeColdStartRetries(listener) {
  coldStartRetryListeners.add(listener);
  listener(activeColdStartRetries > 0);
  return () => {
    coldStartRetryListeners.delete(listener);
  };
}

function delay(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

async function isEngineHealthyNow(timeoutMs = 4_000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(getHealthUrl(), { signal: controller.signal });
    if (!res.ok || !isJsonResponse(res)) return false;
    const data = await parseJsonSafe(res, 'Health probe');
    return data?.status === 'ok';
  } catch {
    return false;
  } finally {
    clearTimeout(timer);
  }
}

async function request(endpoint, body, timeoutMs = REQUEST_TIMEOUT_MS) {
  let isRetryingThisRequest = false;
  const markRetrying = () => {
    if (!isRetryingThisRequest) {
      isRetryingThisRequest = true;
      activeColdStartRetries += 1;
      notifyColdStartRetryListeners();
    }
  };

  try {
    for (let attempt = 0; attempt <= RETRY_BACKOFF_MS.length; attempt += 1) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);

      try {
        const res = await fetch(`${BASE}${endpoint}`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
          signal: controller.signal,
        });

        if (res.status === 503 && isJsonResponse(res)) {
          const bodyJson = await parseJsonSafe(res, endpoint).catch(() => null);
          if (bodyJson && typeof bodyJson.detail === 'string' && bodyJson.detail.trim()) {
            const featureErr = new Error(bodyJson.detail);
            featureErr.status = 503;
            featureErr.isFeatureUnavailable = true;
            featureErr.isNonRetryable = true;
            featureErr.isColdStart = false;
            throw featureErr;
          }
        }

        if (res.status === 502 || res.status === 503) {
          const healthy = await isEngineHealthyNow();
          if (healthy) {
            const oomErr = new Error(formatOomSuggestion(res.status));
            oomErr.status = res.status;
            oomErr.isColdStart = false;
            oomErr.suggestV3Lite = true;
            throw oomErr;
          }
          if (attempt < RETRY_BACKOFF_MS.length) {
            markRetrying();
            await delay(RETRY_BACKOFF_MS[attempt]);
            continue;
          }
          const retryExhaustedErr = new Error(
            res.status === 502 ? formatOomSuggestion(502) : COLD_START_MESSAGE,
          );
          retryExhaustedErr.status = res.status;
          retryExhaustedErr.isColdStart = res.status === 503;
          retryExhaustedErr.suggestV3Lite = res.status === 502;
          throw retryExhaustedErr;
        }

        if (!res.ok) {
          const detail = await parseJsonSafe(res, endpoint).catch(() => ({}));
          const err = new Error(detail.detail || `API error ${res.status}`);
          err.status = res.status;
          throw err;
        }
        return await parseJsonSafe(res, endpoint);
      } catch (err) {
        if (err.name === 'AbortError') {
          const timeoutErr = new Error(COLD_START_MESSAGE);
          timeoutErr.isTimeout = true;
          timeoutErr.isColdStart = true;
          throw timeoutErr;
        }
        const isNetworkTypeErr =
          err instanceof TypeError &&
          (err.message?.toLowerCase().includes('fetch') || err.message?.toLowerCase().includes('network'));
        if (isNetworkTypeErr) {
          const healthy = await isEngineHealthyNow();
          if (healthy) {
            // A CORS-stripped 502 from Cloudflare while /health is 200 OK points to a worker OOM crash
            const oomErr = new Error(formatOomSuggestion(502));
            oomErr.status = 502;
            oomErr.isColdStart = false;
            oomErr.suggestV3Lite = true;
            throw oomErr;
          }
          if (attempt < RETRY_BACKOFF_MS.length) {
            markRetrying();
            await delay(RETRY_BACKOFF_MS[attempt]);
            continue;
          }
          const netErr = new Error(COLD_START_MESSAGE);
          netErr.isNetworkError = true;
          netErr.isColdStart = true;
          throw netErr;
        }
        throw err;
      } finally {
        clearTimeout(timer);
      }
    }
  } finally {
    if (isRetryingThisRequest) {
      activeColdStartRetries = Math.max(0, activeColdStartRetries - 1);
      notifyColdStartRetryListeners();
    }
  }
}

/**
 * Bounded LRU in-memory inference cache (maxsize=48) keyed by
 * (endpoint, model, chipPayloadHash, inc_angle) for 0ms tab/preset revisits.
 */
export const MAX_INFERENCE_CACHE_SIZE = 48;
const inferenceCache = new Map();
const FROM_CACHE_SYM = Symbol('fromFrontendInferenceCache');
const _hashF64 = new Float64Array(1);
const _hashU32 = new Uint32Array(_hashF64.buffer);

function hashFloatArrayMix(h1Init, h2Init, arr) {
  let h1 = h1Init;
  let h2 = h2Init;
  if (!arr || typeof arr.length !== 'number') return [h1, h2];
  for (let i = 0; i < arr.length; i += 1) {
    _hashF64[0] = Number(arr[i]);
    const lo = _hashU32[0];
    const hi = _hashU32[1];
    h1 = Math.imul(h1 ^ lo, 16777619) >>> 0;
    h1 = Math.imul(h1 ^ hi, 16777619) >>> 0;
    h2 = Math.imul(h2 ^ hi, 2166136261 ^ 0x9e3779b9) >>> 0;
    h2 = Math.imul(h2 ^ lo, 16777619) >>> 0;
  }
  return [h1, h2];
}

export function computeChipPayloadHash(band_1, band_2) {
  let h1 = 2166136261;
  let h2 = 33554467;
  [h1, h2] = hashFloatArrayMix(h1, h2, band_1);
  [h1, h2] = hashFloatArrayMix(h1 ^ 0xffffffff, h2 ^ 0xa5a5a5a5, band_2);
  return `${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}

function normalizeAngleKey(inc_angle) {
  if (inc_angle != null && inc_angle !== '' && Number.isFinite(Number(inc_angle))) {
    return Number(inc_angle).toFixed(4);
  }
  return 'none';
}

function buildInferenceCacheKey(endpoint, model, chipIdentity, angleKey) {
  return JSON.stringify([endpoint, model || 'default', chipIdentity, angleKey]);
}

function cloneCacheValue(value) {
  if (value == null || typeof value !== 'object') return value;
  if (typeof structuredClone === 'function') {
    return structuredClone(value);
  }
  return JSON.parse(JSON.stringify(value));
}

function getCachedInference(cacheKey) {
  if (!inferenceCache.has(cacheKey)) return undefined;
  const val = inferenceCache.get(cacheKey);
  inferenceCache.delete(cacheKey);
  inferenceCache.set(cacheKey, val);
  return val;
}

function setCachedInference(cacheKey, value) {
  if (inferenceCache.has(cacheKey)) {
    inferenceCache.delete(cacheKey);
  }
  inferenceCache.set(cacheKey, cloneCacheValue(value));
  while (inferenceCache.size > MAX_INFERENCE_CACHE_SIZE) {
    const oldestKey = inferenceCache.keys().next().value;
    inferenceCache.delete(oldestKey);
  }
}

async function withInferenceCache(cacheKey, fetcher, options = {}) {
  if (!options?.bypassCache) {
    const hit = getCachedInference(cacheKey);
    if (hit !== undefined) {
      const cloned = cloneCacheValue(hit);
      if (cloned && typeof cloned === 'object') {
        Object.defineProperty(cloned, FROM_CACHE_SYM, { value: true, enumerable: false });
      }
      return cloned;
    }
  }
  const fresh = await fetcher();
  if (fresh != null) {
    setCachedInference(cacheKey, fresh);
  }
  return cloneCacheValue(fresh);
}

export function isFromCacheResponse(response) {
  return Boolean(response && typeof response === 'object' && response[FROM_CACHE_SYM]);
}

export function clearInferenceCache() {
  inferenceCache.clear();
}

export function getInferenceCacheSize() {
  return inferenceCache.size;
}

export function hasCachedExplainV3(band_1, band_2, model = 'v3') {
  const targetModel = model === 'v3-lite' ? 'v3-lite' : 'v3';
  const cacheKey = buildInferenceCacheKey(
    '/predict/explain-v3',
    targetModel,
    computeChipPayloadHash(band_1, band_2),
    'none',
  );
  return inferenceCache.has(cacheKey);
}

/**
 * Classify a single SAR chip.
 * @param {number[]} band_1  Flattened 75×75 HH band (5625 floats)
 * @param {number[]} band_2  Flattened 75×75 HV band (5625 floats)
 * @param {number}   inc_angle  Incidence angle in degrees
 * @param {'v1'|'v2'|'v3'|'v3-lite'} [model='v3']  Model version
 * @param {{ bypassCache?: boolean, chipId?: string }} [options]
 * @returns {Promise<object>}
 */
export function predict(band_1, band_2, inc_angle = null, model = 'v3', options = {}) {
  const query = model ? `?model=${encodeURIComponent(model)}` : '';
  const body = { band_1, band_2 };
  if (inc_angle != null && inc_angle !== '' && Number.isFinite(Number(inc_angle))) {
    body.inc_angle = Number(inc_angle);
  }
  const chipIdentity =
    band_1 != null && band_2 != null
      ? computeChipPayloadHash(band_1, band_2)
      : String(options?.chipId || 'unknown');
  const cacheKey = buildInferenceCacheKey(
    '/predict',
    model || 'default',
    chipIdentity,
    normalizeAngleKey(inc_angle),
  );
  return withInferenceCache(cacheKey, () => request(`/predict${query}`, body), options);
}

/**
 * Compute TensorFlow-free v3 explainability (ConvNeXt ONNX Eigen-CAM + XGBoost TreeSHAP).
 * @param {number[]} band_1
 * @param {number[]} band_2
 * @param {'v3'|'v3-lite'} [model='v3']
 * @param {{ bypassCache?: boolean, chipId?: string }} [options]
 */
export function explainV3(band_1, band_2, model = 'v3', options = {}) {
  const targetModel = model === 'v3-lite' ? 'v3-lite' : 'v3';
  const chipIdentity =
    band_1 != null && band_2 != null
      ? computeChipPayloadHash(band_1, band_2)
      : String(options?.chipId || 'unknown');
  const cacheKey = buildInferenceCacheKey('/predict/explain-v3', targetModel, chipIdentity, 'none');
  return withInferenceCache(
    cacheKey,
    () =>
      request(`/predict/explain-v3?model=${encodeURIComponent(targetModel)}`, {
        band_1,
        band_2,
      }),
    options,
  );
}

/**
 * Record Human-in-the-Loop analyst confirmation/override for a prediction row.
 * @param {number} predictionId
 * @param {'Ship'|'Iceberg'} analystLabel
 * @param {string|null} [analystNotes]
 */
export async function submitPredictionReview(predictionId, analystLabel, analystNotes = null) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  try {
    const res = await fetch(`${BASE}/history/${encodeURIComponent(predictionId)}/review`, {
      method: 'PATCH',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        analyst_label: analystLabel,
        analyst_notes: analystNotes || undefined,
      }),
      signal: controller.signal,
    });
    if (!res.ok) {
      const detail = await parseJsonSafe(res, 'Review update').catch(() => ({}));
      const err = new Error(detail.detail || `Review update failed (${res.status})`);
      err.status = res.status;
      throw err;
    }
    return await parseJsonSafe(res, 'Review update');
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Download retraining-ready SQLite audit history + analyst overrides as CSV.
 */
export async function downloadAuditCsv(reviewedOnly = false) {
  const qs = reviewedOnly ? '?format=csv&reviewed_only=true' : '?format=csv';
  const res = await fetch(`${BASE}/history/export${qs}`);
  if (!res.ok) {
    const detail = await parseJsonSafe(res, 'Audit export').catch(() => ({}));
    throw new Error(detail.detail || `Audit export failed (${res.status})`);
  }
  const csvText = await res.text();
  const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = `sar_audit_log_${Date.now()}.csv`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

/**
 * Sweep incidence angle while holding image content fixed.
 * @param {number[]} band_1
 * @param {number[]} band_2
 * @param {number[]} [angles]  Optional custom angle list
 * @returns {{ points: { angle: number, probability_iceberg: number }[] }}
 */
export function angleSweep(band_1, band_2, angles = null, options = {}) {
  const body = { band_1, band_2 };
  if (angles) body.angles = angles;
  const chipIdentity =
    band_1 != null && band_2 != null
      ? computeChipPayloadHash(band_1, band_2)
      : String(options?.chipId || 'unknown');
  const angleKey =
    Array.isArray(angles) && angles.length > 0
      ? angles.map((a) => Number(a).toFixed(4)).join(',')
      : 'default';
  const cacheKey = buildInferenceCacheKey('/predict/angle-sweep', 'v1', chipIdentity, angleKey);
  return withInferenceCache(cacheKey, () => request('/predict/angle-sweep', body), options);
}

/**
 * Compute Grad-CAM heatmap for explainability.
 * NOTE: First call lazy-loads TensorFlow on the backend — expect ~10s delay.
 * @param {number[]} band_1
 * @param {number[]} band_2
 * @param {number}   inc_angle
 * @returns {{ heatmap: number[][], layer_used: string }}
 */
export function gradcam(band_1, band_2, inc_angle) {
  return request('/predict/gradcam', { band_1, band_2, inc_angle });
}

/**
 * Run multi-model comparison: ResNet50 Deep Learning vs. GLCM + XGBoost Baseline.
 * @param {number[]} band_1
 * @param {number[]} band_2
 * @param {number}   inc_angle
 * @param {{ bypassCache?: boolean, chipId?: string }} [options]
 * @returns {ModelComparisonOutput}
 */
export function compare(band_1, band_2, inc_angle, options = {}) {
  const chipIdentity =
    band_1 != null && band_2 != null
      ? computeChipPayloadHash(band_1, band_2)
      : String(options?.chipId || 'unknown');
  const cacheKey = buildInferenceCacheKey(
    '/predict/compare',
    'v1+xgb',
    chipIdentity,
    normalizeAngleKey(inc_angle),
  );
  return withInferenceCache(
    cacheKey,
    () => request('/predict/compare', { band_1, band_2, inc_angle }),
    options,
  );
}

/**
 * Retrieve recent prediction history from SQLite audit store.
 * @param {number} [limit=50]  Number of records to fetch (capped at 200)
 * @returns {Promise<Array<{
 *   id: number,
 *   timestamp: string,
 *   predicted_class: 'ship' | 'iceberg',
 *   probability_iceberg: number,
 *   confidence: number,
 *   inc_angle: number,
 *   model_used: string,
 *   source: string
 * }>>}
 */
export async function getHistory(limit = 50) {
  const capped = Math.min(Math.max(1, limit), 200);
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const res = await fetch(`${BASE}/history?limit=${capped}`, {
      signal: controller.signal,
    });
    if (!res.ok) {
      const detail = await parseJsonSafe(res, 'History').catch(() => ({}));
      const err = new Error(detail.detail || `API error ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return await parseJsonSafe(res, 'History');
  } catch (err) {
    if (err.name === 'AbortError') {
      const timeoutErr = new Error(COLD_START_MESSAGE);
      timeoutErr.isTimeout = true;
      timeoutErr.isColdStart = true;
      throw timeoutErr;
    }
    if (err instanceof TypeError && (err.message?.toLowerCase().includes('fetch') || err.message?.toLowerCase().includes('network'))) {
      const netErr = new Error(COLD_START_MESSAGE);
      netErr.isNetworkError = true;
      netErr.isColdStart = true;
      throw netErr;
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Run batch prediction on up to 50 SAR chips simultaneously.
 * @param {Array<{ band_1: number[], band_2: number[], inc_angle: number }>} chips
 * @param {'v1'|'v2'|'v3'} [model='v3']  Model version ('v1', 'v2', or 'v3', default 'v3')
 * @returns {Promise<{ results: Array<object> }>}
 */
export function predictBatch(chips, model = 'v3') {
  const query = model ? `?model=${encodeURIComponent(model)}` : '';
  const timeoutMs = model === 'v3' || model === 'v3-lite' ? 180_000 : REQUEST_TIMEOUT_MS;
  const normalizedChips = chips.map((c) => {
    const entry = { band_1: c.band_1, band_2: c.band_2 };
    if (c.inc_angle != null && c.inc_angle !== '' && Number.isFinite(Number(c.inc_angle))) {
      entry.inc_angle = Number(c.inc_angle);
    }
    return entry;
  });
  return request(`/predict/batch${query}`, { chips: normalizedChips }, timeoutMs);
}

export const MAX_VERCEL_PROXY_BYTES = 4 * 1024 * 1024;

export function isRelativeProxyApi() {
  return Boolean(import.meta.env.PROD) && BASE.startsWith('/');
}

let cachedSamplesAvailable = null; // null (unknown) | true | false
let inFlightHealthPromise = null;
let sampleDiscoveryPromise = null;

export function setSamplesAvailable(available) {
  if (typeof available === 'boolean') {
    cachedSamplesAvailable = available;
  }
}

export function resetSamplesAvailabilityCache() {
  cachedSamplesAvailable = null;
  inFlightHealthPromise = null;
  sampleDiscoveryPromise = null;
}

/**
 * Fetch active model availability, resolved default model, and dynamic v3 metadata.
 */
export async function fetchModels(timeoutMs = 15_000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(`${BASE}/models`, { signal: controller.signal });
    if (!res.ok) throw new Error(`Models metadata error ${res.status}`);
    const data = await parseJsonSafe(res, 'Models metadata');
    setSamplesAvailable(data?.samples_available);
    return data;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Health check querying the backend root /health endpoint.
 * Works both via local Vite proxy ('/health') and against absolute VITE_API_BASE_URL.
 * @returns {Promise<{ status: string, samples_available?: boolean }>}
 */
export async function checkHealth(timeoutMs = 15_000) {
  const healthUrl = getHealthUrl();
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const probe = (async () => {
    try {
      const res = await fetch(healthUrl, { signal: controller.signal });
      if (!res.ok) throw new Error(`Backend unreachable (status ${res.status})`);
      const data = await parseJsonSafe(res, 'Health check');
      setSamplesAvailable(data?.samples_available);
      return data;
    } finally {
      clearTimeout(timer);
    }
  })();

  inFlightHealthPromise = probe;
  try {
    return await probe;
  } finally {
    if (inFlightHealthPromise === probe) {
      inFlightHealthPromise = null;
    }
  }
}

// Backward-compatible alias
export const healthCheck = checkHealth;

async function fetchJsonChipOrNull(url, timeoutMs = 4_000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, { signal: controller.signal });
    if (!res.ok || !isJsonResponse(res)) {
      return null;
    }
    const data = await parseJsonSafe(res, url);
    if (!data || !Array.isArray(data.band_1) || !Array.isArray(data.band_2)) {
      return null;
    }
    return data;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Fetch list of curated benchmark target datasets from backend (with local fallback).
 */
export async function fetchSamples() {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 5_000);
  try {
    const res = await fetch(`${BASE}/samples`, { signal: controller.signal });
    if (res.ok && isJsonResponse(res)) {
      return await parseJsonSafe(res, 'Samples catalog');
    }
  } catch {
    // fallback to local catalog
  } finally {
    clearTimeout(timer);
  }
  return SAMPLE_DATASETS;
}

/**
 * Load full radar chip for a given sample ID.
 * When samples_available === false (or a public deployment 404 is detected once),
 * short-circuits straight to deterministic simulated SAR demo chips.
 */
export async function loadSampleChip(sampleId) {
  if (cachedSamplesAvailable === null && inFlightHealthPromise) {
    await Promise.race([inFlightHealthPromise.catch(() => null), delay(1_500)]);
  }
  if (cachedSamplesAvailable === false) {
    return generateSyntheticSampleChip(sampleId);
  }

  if (cachedSamplesAvailable === null) {
    if (!sampleDiscoveryPromise) {
      sampleDiscoveryPromise = (async () => {
        const fromBackend = await fetchJsonChipOrNull(`${BASE}/samples/${sampleId}`, 4_000);
        if (fromBackend) {
          cachedSamplesAvailable = true;
          return { firstId: sampleId, chip: fromBackend };
        }
        const fromStatic = await fetchJsonChipOrNull(`/sample_chips/${sampleId}.json`, 4_000);
        if (fromStatic) {
          cachedSamplesAvailable = true;
          return { firstId: sampleId, chip: fromStatic };
        }
        cachedSamplesAvailable = false;
        return null;
      })().finally(() => {
        sampleDiscoveryPromise = null;
      });
    }
    const discovered = await sampleDiscoveryPromise;
    if (discovered && discovered.firstId === sampleId) {
      return discovered.chip;
    }
    if (cachedSamplesAvailable === false) {
      return generateSyntheticSampleChip(sampleId);
    }
  }

  const fromBackend = await fetchJsonChipOrNull(`${BASE}/samples/${sampleId}`, 4_000);
  if (fromBackend) {
    return fromBackend;
  }

  const fromStatic = await fetchJsonChipOrNull(`/sample_chips/${sampleId}.json`, 4_000);
  if (fromStatic) {
    return fromStatic;
  }

  return generateSyntheticSampleChip(sampleId);
}

/**
 * Upload a full SAR scene (.npz or .json) and run CFAR prescreening.
 *
 * @param {File}   file             The scene file (.npz or .json)
 * @param {Object} [params]         Optional CFAR parameters
 * @param {number} [params.overlap=0.5]
 * @param {number} [params.guard_size=3]
 * @param {number} [params.train_size=8]
 * @param {number} [params.threshold_factor=14.0]
 * @param {number} [params.min_snr_db=3.0]
 * @param {number} [params.max_targets=100]
 * @returns {Promise<SceneManifest>}
 */
export async function ingestScene(file, params = {}) {
  const {
    overlap = 0.5,
    guard_size = 3,
    train_size = 8,
    threshold_factor = 14.0,
    min_snr_db = 3.0,
    max_targets = 100,
  } = params;

  const qs = new URLSearchParams({
    overlap,
    guard_size,
    train_size,
    threshold_factor,
    min_snr_db,
    max_targets,
  }).toString();

  const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
  if (isRelativeProxyApi() && file.size > MAX_VERCEL_PROXY_BYTES) {
    throw new Error(
      `Scene file (${sizeMb} MB) exceeds the 4 MB public Vercel proxy upload limit. Crop or downsample the scene under 4 MB, or run the Docker/local backend (supports up to 50 MB).`,
    );
  }

  const formData = new FormData();
  formData.append('file', file);

  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 120_000); // 2-min timeout for large scenes

  try {
    const res = await fetch(`${BASE}/scene/ingest?${qs}`, {
      method: 'POST',
      body: formData,
      signal: controller.signal,
    });
    if (!res.ok) {
      if (res.status === 413 && file.size > MAX_VERCEL_PROXY_BYTES) {
        throw new Error(
          `Scene file (${sizeMb} MB) exceeded the hosting proxy upload limit (~4 MB on Vercel). Use a smaller cropped scene or run a direct backend (up to 50 MB).`,
        );
      }
      const detail = await parseJsonSafe(res, 'Scene ingest').catch(() => ({}));
      const err = new Error(detail.detail || `Scene ingest error ${res.status}`);
      err.status = res.status;
      throw err;
    }
    return await parseJsonSafe(res, 'Scene ingest');
  } catch (err) {
    if (err.name === 'AbortError') {
      const e = new Error('Scene ingestion timed out. Try a smaller scene or higher threshold.');
      e.isTimeout = true;
      throw e;
    }
    throw err;
  } finally {
    clearTimeout(timer);
  }
}
