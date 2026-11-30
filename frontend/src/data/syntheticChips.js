import { SAMPLE_DATASETS } from './sampleDatasets.js';

const GRID_SIZE = 75;
const TOTAL_PIXELS = GRID_SIZE * GRID_SIZE;

function hashString(str) {
  let h = 2166136261;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

function createRng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Sample 4-look Gamma speckle amplitude multiplier with unit mean.
 */
function sampleSpeckleFactor(rng, looks = 4) {
  let sum = 0;
  for (let i = 0; i < looks; i += 1) {
    sum += -Math.log(Math.max(1e-6, rng()));
  }
  return sum / looks;
}

/**
 * Generates a deterministic, physics-inspired simulated 75x75 dual-pol SAR chip
 * matching the target metadata schema (HH/HV in dB + incidence angle).
 *
 * Strictly synthetic client-side demo data: contains zero Kaggle/Statoil imagery.
 */
export function generateSyntheticSampleChip(sampleId) {
  const meta =
    SAMPLE_DATASETS.find((item) => item.id === sampleId) || SAMPLE_DATASETS[0];
  const resolvedId = meta?.id || sampleId;
  const isIceberg = meta?.target_type === 'iceberg';
  const targetTcrDb = typeof meta?.tcr_db === 'number' ? meta.tcr_db : 10.0;
  const incAngle = typeof meta?.inc_angle === 'number' ? meta.inc_angle : 39.5;
  const label = meta?.label ?? (isIceberg ? 1 : 0);

  const seed = hashString(`synthetic-sar:${resolvedId}`);
  const rng = createRng(seed);

  // Calibrate sea clutter & speckle looks to target scenario
  const isRoughSea = targetTcrDb < 7.0 || incAngle < 37.0;
  const isTabular = isIceberg && targetTcrDb >= 10.0;
  const isMarginal = isIceberg && targetTcrDb < 4.5;
  const looks = isRoughSea ? 3 : 4;
  const clutterHhDb = isIceberg
    ? isTabular
      ? -26.8
      : isMarginal
        ? -23.2
        : -23.6
    : isRoughSea
      ? -25.4
      : -28.0;
  const clutterHvDb = isIceberg
    ? isTabular
      ? -33.2
      : isMarginal
        ? -26.8
        : -30.2
    : isRoughSea
      ? -28.4
      : -31.0;
  const clutterHhPower = 10 ** (clutterHhDb / 10);
  const clutterHvPower = 10 ** (clutterHvDb / 10);

  // Target geometry & scattering physics
  const centerR = 37 + (rng() - 0.5) * 1.6;
  const centerC = 37 + (rng() - 0.5) * 1.6;
  const orientation = (rng() - 0.5) * Math.PI;
  const cosA = Math.cos(orientation);
  const sinA = Math.sin(orientation);

  const wavePhase = rng() * Math.PI * 2;
  const waveFreq = 0.22 + rng() * 0.08;

  // Desired total core power ratio matching nominal TCR_dB over central 15x15 pixels (225 px)
  const corePixels = 225;
  const desiredExcessFactor = Math.max(0.5, 10 ** (targetTcrDb / 10) - 1);
  // Broad icebergs spill part of their skirt outside 15x15; scale slightly so core TCR matches nominal catalog value
  const spilloverScale = isIceberg ? (isTabular ? 1.15 : isMarginal ? 1.0 : 1.25) : 1.0;
  const targetEnergyHh = desiredExcessFactor * corePixels * clutterHhPower * spilloverScale;

  // Build spatial target footprint weights (normalized to sum ~1 over grid)
  const footprintHh = new Float64Array(TOTAL_PIXELS);
  const footprintHv = new Float64Array(TOTAL_PIXELS);
  let sumHh = 0;
  let sumHv = 0;

  if (!isIceberg) {
    // Ship: elongated metallic hull + crisp corner-reflector superstructure spike
    const majorSigma = 2.4 + rng() * 1.1;
    const minorSigma = 1.0 + rng() * 0.28;
    const spikeOffset = (rng() - 0.5) * 1.4;

    for (let r = 0; r < GRID_SIZE; r += 1) {
      for (let c = 0; c < GRID_SIZE; c += 1) {
        const dr = r - centerR;
        const dc = c - centerC;
        const u = dr * cosA + dc * sinA;
        const v = -dr * sinA + dc * cosA;
        const hull = Math.exp(-0.5 * ((u / majorSigma) ** 2 + (v / minorSigma) ** 2));
        const duSpike = u - spikeOffset;
        const cornerSpike = 1.8 * Math.exp(-0.5 * ((duSpike ** 2 + v ** 2) / 0.72));
        const wHh = hull + cornerSpike;
        const wHv = 0.7 * hull + 0.55 * cornerSpike;
        const idx = r * GRID_SIZE + c;
        footprintHh[idx] = wHh;
        footprintHv[idx] = wHv;
        sumHh += wHh;
        sumHv += wHv;
      }
    }
  } else {
    // Iceberg: irregular diffuse glacial dome (or narrow weathered pinnacle when marginal)
    const majorSigma = isTabular ? 4.6 + rng() * 0.7 : isMarginal ? 2.6 + rng() * 0.4 : 4.2 + rng() * 0.6;
    const minorSigma = isTabular ? 3.6 + rng() * 0.6 : isMarginal ? 1.45 + rng() * 0.25 : 3.3 + rng() * 0.5;
    const lobeOffsetU = (rng() - 0.5) * 2.8;
    const lobeOffsetV = (rng() - 0.5) * 2.4;
    const ridgeOffsetU = (rng() - 0.5) * 3.2;
    const ridgeOffsetV = (rng() - 0.5) * 2.6;
    const pinnacleGain = isMarginal ? 0.75 : 0.0;

    for (let r = 0; r < GRID_SIZE; r += 1) {
      for (let c = 0; c < GRID_SIZE; c += 1) {
        const dr = r - centerR;
        const dc = c - centerC;
        const u = dr * cosA + dc * sinA;
        const v = -dr * sinA + dc * cosA;
        const r2Main = (u / majorSigma) ** 2 + (v / minorSigma) ** 2;
        const mainDome = Math.exp(-0.5 * r2Main);
        const facetLobe =
          0.42 *
          Math.exp(
            -0.5 * (((u - lobeOffsetU) / (0.72 * majorSigma)) ** 2 + ((v - lobeOffsetV) / (0.78 * minorSigma)) ** 2),
          );
        const iceRidge =
          0.26 *
          Math.exp(
            -0.5 * (((u - ridgeOffsetU) / (0.6 * majorSigma)) ** 2 + ((v - ridgeOffsetV) / (0.65 * minorSigma)) ** 2),
          );
        const pinnacleGlint = pinnacleGain * Math.exp(-0.5 * ((u ** 2 + v ** 2) / 0.85));
        const wHh = mainDome + facetLobe + iceRidge + pinnacleGlint;
        // Cross-pol volume return extends slightly deeper across diffuse glacial facets
        const wHv = 0.92 * mainDome + 1.1 * facetLobe + 1.05 * iceRidge + 0.55 * pinnacleGlint;
        const idx = r * GRID_SIZE + c;
        footprintHh[idx] = wHh;
        footprintHv[idx] = wHv;
        sumHh += wHh;
        sumHv += wHv;
      }
    }
  }

  // Generate raw linear-power sea clutter field matching Sentinel-1 IW ENL (~3.5-5 looks)
  const rawClutter1 = new Float64Array(TOTAL_PIXELS);
  const rawClutter2 = new Float64Array(TOTAL_PIXELS);
  for (let i = 0; i < TOTAL_PIXELS; i += 1) {
    rawClutter1[i] = sampleSpeckleFactor(rng, looks);
    rawClutter2[i] = sampleSpeckleFactor(rng, looks);
  }

  const targetEnergyHv = isIceberg
    ? targetEnergyHh * (isMarginal ? 0.54 : isTabular ? 0.16 : 0.19)
    : targetEnergyHh * 0.22;

  const band1 = new Array(TOTAL_PIXELS);
  const band2 = new Array(TOTAL_PIXELS);

  for (let r = 0; r < GRID_SIZE; r += 1) {
    for (let c = 0; c < GRID_SIZE; c += 1) {
      const idx = r * GRID_SIZE + c;
      const rUp = Math.max(0, r - 1);
      const rDn = Math.min(GRID_SIZE - 1, r + 1);
      const cLt = Math.max(0, c - 1);
      const cRt = Math.min(GRID_SIZE - 1, c + 1);

      const n1 =
        0.84 * rawClutter1[idx] +
        0.04 *
          (rawClutter1[rUp * GRID_SIZE + c] +
            rawClutter1[rDn * GRID_SIZE + c] +
            rawClutter1[r * GRID_SIZE + cLt] +
            rawClutter1[r * GRID_SIZE + cRt]);
      const n2 =
        0.84 * rawClutter2[idx] +
        0.04 *
          (rawClutter2[rUp * GRID_SIZE + c] +
            rawClutter2[rDn * GRID_SIZE + c] +
            rawClutter2[r * GRID_SIZE + cLt] +
            rawClutter2[r * GRID_SIZE + cRt]);

      const swell = 1 + 0.14 * Math.sin((r * 0.7 + c * 0.7) * waveFreq + wavePhase);

      const pTargetHh = (footprintHh[idx] / (sumHh || 1)) * targetEnergyHh;
      const pTargetHv = (footprintHv[idx] / (sumHv || 1)) * targetEnergyHv;
      const targetMod1 = isIceberg ? 0.58 + 0.42 * n1 : 0.78 + 0.44 * rawClutter1[idx];
      const targetMod2 = isIceberg ? 0.58 + 0.42 * n2 : 0.78 + 0.44 * rawClutter2[idx];

      const p1 = clutterHhPower * n1 * swell + pTargetHh * targetMod1;
      const p2 = clutterHvPower * n2 * swell + pTargetHv * targetMod2;

      band1[idx] = Number((10 * Math.log10(Math.max(1e-6, p1))).toFixed(4));
      band2[idx] = Number((10 * Math.log10(Math.max(1e-6, p2))).toFixed(4));
    }
  }

  return {
    id: resolvedId,
    name: `${resolvedId}.json`,
    title: meta?.title || resolvedId,
    target_type: meta?.target_type || (label === 1 ? 'iceberg' : 'ship'),
    band_1: band1,
    band_2: band2,
    inc_angle: incAngle,
    label,
    tcr_db: meta?.tcr_db,
    scenario: meta?.scenario,
    description: meta?.description,
    is_synthetic: true,
  };
}
