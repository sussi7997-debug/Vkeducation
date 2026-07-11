/**
 * Ядро обработки изображения:
 *  1) extractFeatures()  — считает компактный вектор статистик (37 чисел)
 *     по УМЕНЬШЕННОЙ копии изображения (быстро, не зависит от исходного
 *     разрешения вплоть до 15 Мпк).
 *  2) paramsFromModel()  — прогоняет вектор через обученную модель ->
 *     получает параметры коррекции (баланс белого, точки контраста,
 *     гамма, коэффициент насыщенности).
 *  3) applyCorrection()  — вспомогательный алгоритм, применяющий эти
 *     параметры к пикселям ПОЛНОГО разрешения. Работает чанками по
 *     строкам с yield'ом в event loop, что даёт: (а) реальный прогресс,
 *     (б) кооперативную отмену задачи без блокировки воркера.
 */

const FEATURE_DIM = 37;
const ANALYSIS_MAX_SIDE = 384; // downscale target for feature extraction only

export function computeAnalysisSize(width, height) {
  const scale = Math.min(1, ANALYSIS_MAX_SIDE / Math.max(width, height));
  return {
    w: Math.max(1, Math.round(width * scale)),
    h: Math.max(1, Math.round(height * scale)),
  };
}

/** @param {Uint8ClampedArray} data RGBA pixel buffer of the (small) analysis image */
export function extractFeatures(data) {
  const n = data.length / 4;
  const hist = [new Float64Array(8), new Float64Array(8), new Float64Array(8)];
  const sum = [0, 0, 0];
  const sumSq = [0, 0, 0];
  const values = [new Float64Array(n), new Float64Array(n), new Float64Array(n)];
  let satSum = 0;

  for (let p = 0; p < n; p++) {
    const o = p * 4;
    const r = data[o], g = data[o + 1], b = data[o + 2];
    const ch = [r, g, b];
    for (let c = 0; c < 3; c++) {
      const v = ch[c];
      values[c][p] = v;
      sum[c] += v;
      sumSq[c] += v * v;
      hist[c][Math.min(7, (v / 32) | 0)]++;
    }
    // HSL saturation
    const mx = Math.max(r, g, b) / 255;
    const mn = Math.min(r, g, b) / 255;
    const l = (mx + mn) / 2;
    const d = mx - mn;
    const s = d === 0 ? 0 : d / (1 - Math.abs(2 * l - 1) + 1e-6);
    satSum += s;
  }

  const feats = new Float32Array(FEATURE_DIM);
  let idx = 0;
  for (let c = 0; c < 3; c++) {
    for (let k = 0; k < 8; k++) feats[idx++] = hist[c][k] / n;
  }
  const percentile = (arr, p) => {
    const sorted = Float64Array.from(arr).sort();
    const i = Math.min(sorted.length - 1, Math.max(0, Math.round((p / 100) * (sorted.length - 1))));
    return sorted[i] / 255;
  };
  for (let c = 0; c < 3; c++) {
    const mean = sum[c] / n / 255;
    const variance = sumSq[c] / n / 65025 - mean * mean;
    const std = Math.sqrt(Math.max(0, variance));
    const p1 = percentile(values[c], 1);
    const p99 = percentile(values[c], 99);
    feats[idx++] = mean;
    feats[idx++] = std;
    feats[idx++] = p1;
    feats[idx++] = p99;
  }
  feats[idx++] = satSum / n;
  return feats;
}

/** @param {Float32Array} modelOutput [wbR, wbG, wbB, blackPoint, whitePoint, gamma, satGain] */
export function paramsFromModel(modelOutput) {
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  return {
    wbGain: [
      clamp(modelOutput[0], 0.8, 1.25),
      clamp(modelOutput[1], 0.8, 1.25),
      clamp(modelOutput[2], 0.8, 1.25),
    ],
    blackPoint: clamp(modelOutput[3], 0, 0.3),
    whitePoint: clamp(modelOutput[4], 0.7, 1),
    gamma: clamp(modelOutput[5], 0.55, 1.9),
    satGain: clamp(modelOutput[6], 0.7, 1.6),
  };
}

/**
 * Применяет параметры коррекции к RGBA-буферу полного разрешения чанками.
 * @param {Uint8ClampedArray} data
 * @param {object} params
 * @param {(progress:number)=>Promise<boolean>} onChunk called after each chunk with
 *        progress in [0,1]; return value === false means "cancelled, stop now".
 */
export async function applyCorrection(data, params, onChunk) {
  const { wbGain, blackPoint, whitePoint, gamma, satGain } = params;
  const range = Math.max(whitePoint - blackPoint, 0.02);
  const n = data.length / 4;
  const CHUNK = 250000; // pixels per chunk before yielding
  let processed = 0;

  while (processed < n) {
    const end = Math.min(n, processed + CHUNK);
    for (let p = processed; p < end; p++) {
      const o = p * 4;
      let r = data[o] * wbGain[0];
      let g = data[o + 1] * wbGain[1];
      let b = data[o + 2] * wbGain[2];

      r = clampStretch(r, blackPoint, range, gamma);
      g = clampStretch(g, blackPoint, range, gamma);
      b = clampStretch(b, blackPoint, range, gamma);

      if (satGain !== 1) {
        [r, g, b] = applySaturation(r, g, b, satGain);
      }

      data[o] = r;
      data[o + 1] = g;
      data[o + 2] = b;
    }
    processed = end;
    const keepGoing = await onChunk(processed / n);
    if (keepGoing === false) return false;
  }
  return true;
}

function clampStretch(v, blackPoint, range, gamma) {
  let x = v / 255;
  x = (x - blackPoint) / range;
  x = x < 0 ? 0 : x > 1 ? 1 : x;
  x = Math.pow(x, gamma);
  return x * 255;
}

function applySaturation(r, g, b, satGain) {
  const rf = r / 255, gf = g / 255, bf = b / 255;
  const mx = Math.max(rf, gf, bf), mn = Math.min(rf, gf, bf);
  const l = (mx + mn) / 2;
  const d = mx - mn;
  if (d === 0) return [r, g, b];
  let s = d / (1 - Math.abs(2 * l - 1) + 1e-6);
  s = Math.min(1, s * satGain);

  let h;
  if (mx === rf) h = ((gf - bf) / d) % 6;
  else if (mx === gf) h = (bf - rf) / d + 2;
  else h = (rf - gf) / d + 4;
  h *= 60;
  if (h < 0) h += 360;

  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let [r1, g1, b1] =
    h < 60 ? [c, x, 0] :
    h < 120 ? [x, c, 0] :
    h < 180 ? [0, c, x] :
    h < 240 ? [0, x, c] :
    h < 300 ? [x, 0, c] : [c, 0, x];
  return [(r1 + m) * 255, (g1 + m) * 255, (b1 + m) * 255];
}
