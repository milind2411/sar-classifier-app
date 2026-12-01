/**
 * Colormap utilities for rendering SAR chips and false-color composites.
 *
 * Uses Viridis (perceptually uniform) for single-band SAR rendering
 * and HH/HV/ratio mapping for dual-polarization composites.
 */

// ── Viridis LUT (16-stop approximation) ──────────────────────────────
const VIRIDIS = [
  [68, 1, 84],    [72, 26, 108],  [71, 47, 126],  [65, 68, 135],
  [57, 86, 140],  [49, 104, 142], [42, 120, 142],  [35, 137, 140],
  [31, 152, 132], [34, 168, 120], [53, 183, 105],  [83, 197, 83],
  [122, 209, 58], [165, 219, 38], [210, 226, 27],  [253, 231, 37],
];

function interpolateViridis(t) {
  t = Math.max(0, Math.min(1, t));
  const idx = t * (VIRIDIS.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.min(lo + 1, VIRIDIS.length - 1);
  const frac = idx - lo;
  return [
    Math.round(VIRIDIS[lo][0] + frac * (VIRIDIS[hi][0] - VIRIDIS[lo][0])),
    Math.round(VIRIDIS[lo][1] + frac * (VIRIDIS[hi][1] - VIRIDIS[lo][1])),
    Math.round(VIRIDIS[lo][2] + frac * (VIRIDIS[hi][2] - VIRIDIS[lo][2])),
  ];
}

/**
 * Render a 75×75 single-channel array to a 75×75 RGBA ImageData using Viridis.
 * @param {number[]} flatChannel  5625 floats, already min-max normalized to [0,1]
 * @returns {ImageData}
 */
export function channelToImageData(flatChannel) {
  const size = 75;
  const imageData = new ImageData(size, size);
  const data = imageData.data;
  for (let i = 0; i < size * size; i++) {
    const [r, g, b] = interpolateViridis(flatChannel[i]);
    const offset = i * 4;
    data[offset] = r;
    data[offset + 1] = g;
    data[offset + 2] = b;
    data[offset + 3] = 255;
  }
  return imageData;
}

/**
 * Render raw SAR bands as a false-color composite: R = HH, G = HV, B = HH−HV.
 * Each band is independently min-max normalized before rendering.
 * @param {number[]} band1  5625 floats (raw HH)
 * @param {number[]} band2  5625 floats (raw HV)
 * @returns {ImageData}
 */
export function bandsToFalseColor(band1, band2) {
  const size = 75;
  const norm = (arr) => {
    const min = Math.min(...arr);
    const max = Math.max(...arr);
    const range = max - min || 1;
    return arr.map((v) => (v - min) / range);
  };
  const n1 = norm(band1);
  const n2 = norm(band2);
  const ratio = band1.map((v, i) => v - band2[i]);
  const nR = norm(ratio);

  const imageData = new ImageData(size, size);
  const data = imageData.data;
  for (let i = 0; i < size * size; i++) {
    const offset = i * 4;
    data[offset] = Math.round(n1[i] * 255);
    data[offset + 1] = Math.round(n2[i] * 255);
    data[offset + 2] = Math.round(nR[i] * 255);
    data[offset + 3] = 255;
  }
  return imageData;
}

