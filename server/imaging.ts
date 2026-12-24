import jpeg from 'jpeg-js';
import zlib from 'zlib';

function crc32(buf: Buffer): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Buffer): Buffer {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crc = Buffer.alloc(4);
  crc.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crc]);
}

/** Encodes a normalized [0,1] square grayscale Float32Array into a real PNG data URL (zero native deps). */
export function buildGrayscalePngDataUrl(gray: Float32Array, size: number): string {
  let lo = Infinity;
  let hi = -Infinity;
  for (let i = 0; i < gray.length; i++) {
    if (gray[i] < lo) lo = gray[i];
    if (gray[i] > hi) hi = gray[i];
  }
  const span = Math.max(1e-6, hi - lo);
  const raw = Buffer.alloc((size + 1) * size);
  for (let y = 0; y < size; y++) {
    const rowOff = y * (size + 1);
    raw[rowOff] = 0; // filter type None
    for (let x = 0; x < size; x++) {
      const v = (gray[y * size + x] - lo) / span;
      raw[rowOff + 1 + x] = Math.max(0, Math.min(255, Math.round(v * 255)));
    }
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(size, 0);
  ihdr.writeUInt32BE(size, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 0; // color type: grayscale
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const png = Buffer.concat([
    sig,
    pngChunk('IHDR', ihdr),
    pngChunk('IDAT', zlib.deflateSync(raw)),
    pngChunk('IEND', Buffer.alloc(0)),
  ]);
  return `data:image/png;base64,${png.toString('base64')}`;
}

/** Rejects unrelated color photographs, selfies, documents, blank images, or corrupted dimensions. */
export function validateMriBuffer(buffer: Buffer): { ok: true } | { ok: false; error: string } {
  if (!buffer || buffer.length < 200) {
    return { ok: false, error: 'Uploaded file is empty or corrupted.' };
  }
  if (buffer.length > 8 * 1024 * 1024) {
    return { ok: false, error: 'Uploaded file exceeds the 8 MB limit.' };
  }
  const isJpeg = buffer[0] === 0xff && buffer[1] === 0xd8 && buffer[2] === 0xff;
  if (!isJpeg) {
    return {
      ok: false,
      error: 'Unsupported format. Please upload a valid grayscale JPEG (.jpg/.jpeg) brain MRI scan.',
    };
  }
  let decoded: ReturnType<typeof jpeg.decode>;
  try {
    decoded = jpeg.decode(buffer, { useTArray: true, formatAsRGBA: true, tolerantDecoding: false });
  } catch {
    return { ok: false, error: 'Corrupted JPEG image. Please upload an intact brain MRI file.' };
  }
  const { width, height, data } = decoded;
  if (width < 64 || height < 64) {
    return { ok: false, error: `Image resolution (${width}×${height}) is too small for brain MRI analysis.` };
  }
  const aspect = width / Math.max(1, height);
  if (aspect < 0.45 || aspect > 2.2) {
    return { ok: false, error: `Unusual aspect ratio (${aspect.toFixed(2)}). Please upload a standard 2D brain MRI slice.` };
  }
  const step = Math.max(1, Math.floor((width * height) / 2500));
  let chromaSum = 0;
  let lumSum = 0;
  let lumSqSum = 0;
  let count = 0;
  for (let p = 0; p < width * height; p += step) {
    const i = p * 4;
    const r = data[i];
    const g = data[i + 1];
    const b = data[i + 2];
    chromaSum += (Math.abs(r - g) + Math.abs(g - b) + Math.abs(r - b)) / 3;
    const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    lumSum += lum;
    lumSqSum += lum * lum;
    count++;
  }
  const meanChroma = chromaSum / Math.max(1, count);
  if (meanChroma > 14) {
    return {
      ok: false,
      error: 'Image appears to be a color photograph or selfie rather than a grayscale brain MRI slice. Please upload a valid MRI image.',
    };
  }
  const meanLum = lumSum / Math.max(1, count);
  const stdLum = Math.sqrt(Math.max(0, lumSqSum / Math.max(1, count) - meanLum * meanLum));
  if (stdLum < 0.05) {
    return { ok: false, error: 'Image has almost no visual contrast and cannot be analyzed as a brain MRI.' };
  }
  // Reject bright-corner scanned documents / white-background screenshots
  const c = Math.max(4, Math.floor(Math.min(width, height) / 12));
  let cornerSum = 0;
  let cornerCount = 0;
  const sampleCorner = (x0: number, y0: number) => {
    for (let y = y0; y < Math.min(height, y0 + c); y += 2) {
      for (let x = x0; x < Math.min(width, x0 + c); x += 2) {
        const idx = (y * width + x) * 4;
        cornerSum += (0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]) / 255;
        cornerCount++;
      }
    }
  };
  sampleCorner(0, 0);
  sampleCorner(Math.max(0, width - c), 0);
  sampleCorner(0, Math.max(0, height - c));
  sampleCorner(Math.max(0, width - c), Math.max(0, height - c));
  if (cornerCount > 0 && cornerSum / cornerCount > 0.72) {
    return {
      ok: false,
      error: 'Image has bright solid borders atypical of brain MRI scans (looks like a document or unrelated photo).',
    };
  }
  return { ok: true };
}

export const MRI_CLASSES = ['glioma', 'meningioma', 'notumor', 'pituitary'] as const;
export type MriClass = (typeof MRI_CLASSES)[number];

export interface PreprocessingStats {
  originalWidth: number;
  originalHeight: number;
  aspectRatio: number;
  isGrayscale: boolean;
  foregroundRatio: number;
  meanIntensity: number;
  stdIntensity: number;
  entropy: number;
  asymmetryScore: number; // 0..1 normalized bilateral hemisphere L1 diff
  focalHyperintensityRatio: number; // fraction of brain pixels > mean + 1.8*std
  edgeEnergyMean: number;
  tensorShape: string;
  histogram: number[]; // 16-bin normalized histogram of foreground
}

export interface ActivationRegion {
  x: number; // 0..1 normalized center x
  y: number; // 0..1 normalized center y
  radius: number; // 0..0.5 normalized radius
  intensity: number; // 0..1 peak activation
  quadrant: string;
}

export interface ExtractedImageFeatures {
  vector: number[];
  stats: PreprocessingStats;
  heatmapGrid: number[][]; // 24x24 normalized 0..1 activation map
  peakRegion: ActivationRegion;
  resized64: Float32Array;
}

export interface BaselineModelWeights {
  modelName: string;
  version: string;
  trainedAt: string;
  classes: MriClass[];
  featureCount: number;
  featureMeans: number[];
  featureStds: number[];
  weights: number[][]; // [numClasses][featureCount]
  biases: number[]; // [numClasses]
  hyperparameters: {
    epochs: number;
    learningRate: number;
    l2Lambda: number;
    trainSamples: number;
    valSamples: number;
    featureSet: string;
  };
  trainingHistory: Array<{
    epoch: number;
    trainLoss: number;
    valLoss: number;
    trainAcc: number;
    valAcc: number;
  }>;
}

function describeQuadrant(x: number, y: number): string {
  if (x >= 0.36 && x <= 0.64 && y >= 0.36 && y <= 0.72) return 'Central / Sellar-Midline';
  const lr = x < 0.5 ? 'Radiological Right (Image Left)' : 'Radiological Left (Image Right)';
  const ap = y < 0.5 ? 'Anterior' : 'Posterior';
  return `${ap} ${lr}`;
}

/**
 * Decodes an actual JPEG buffer, resizes to 64x64 grayscale via bilinear sampling,
 * normalizes brain foreground intensity, extracts 56 radiological/spatial descriptors,
 * and computes a 24x24 bilateral-asymmetry + focal-intensity activation map.
 */
export function extractMriFeatures(buffer: Buffer): ExtractedImageFeatures {
  const decoded = jpeg.decode(buffer, { useTArray: true, formatAsRGBA: true, tolerantDecoding: true });
  const { width, height, data } = decoded;

  // Check whether RGB channels are near-identical (true grayscale MRI stored as JPEG)
  let colorDiffSum = 0;
  const sampleStep = Math.max(1, Math.floor((width * height) / 2000));
  let sampled = 0;
  for (let p = 0; p < width * height; p += sampleStep) {
    const idx = p * 4;
    colorDiffSum += Math.abs(data[idx] - data[idx + 1]) + Math.abs(data[idx + 1] - data[idx + 2]);
    sampled++;
  }
  const isGrayscale = sampled > 0 ? colorDiffSum / (sampled * 2) < 6 : true;

  // Bilinear downsample to 64x64 grayscale [0, 1]
  const N = 64;
  const gray = new Float32Array(N * N);
  for (let y = 0; y < N; y++) {
    const sy = ((y + 0.5) / N) * height - 0.5;
    const y0 = Math.max(0, Math.min(height - 1, Math.floor(sy)));
    const y1 = Math.max(0, Math.min(height - 1, y0 + 1));
    const fy = Math.max(0, sy - y0);
    for (let x = 0; x < N; x++) {
      const sx = ((x + 0.5) / N) * width - 0.5;
      const x0 = Math.max(0, Math.min(width - 1, Math.floor(sx)));
      const x1 = Math.max(0, Math.min(width - 1, x0 + 1));
      const fx = Math.max(0, sx - x0);
      const lum = (px: number, py: number) => {
        const idx = (py * width + px) * 4;
        return (0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2]) / 255;
      };
      const v00 = lum(x0, y0);
      const v10 = lum(x1, y0);
      const v01 = lum(x0, y1);
      const v11 = lum(x1, y1);
      const top = v00 * (1 - fx) + v10 * fx;
      const bot = v01 * (1 - fx) + v11 * fx;
      gray[y * N + x] = top * (1 - fy) + bot * fy;
    }
  }

  // Foreground mask (intensity > 0.08 removes black scanner background)
  const fgPixels: number[] = [];
  const fgMask = new Uint8Array(N * N);
  for (let i = 0; i < N * N; i++) {
    if (gray[i] > 0.08) {
      fgMask[i] = 1;
      fgPixels.push(gray[i]);
    }
  }
  const foregroundRatio = fgPixels.length / (N * N);
  const effectivePixels = fgPixels.length > 20 ? fgPixels : Array.from(gray);

  const meanIntensity = effectivePixels.reduce((s, v) => s + v, 0) / effectivePixels.length;
  const variance = effectivePixels.reduce((s, v) => s + (v - meanIntensity) ** 2, 0) / effectivePixels.length;
  const stdIntensity = Math.sqrt(Math.max(1e-8, variance));
  const skewness =
    effectivePixels.reduce((s, v) => s + ((v - meanIntensity) / stdIntensity) ** 3, 0) / effectivePixels.length;

  const sortedFg = [...effectivePixels].sort((a, b) => a - b);
  const pct = (q: number) => sortedFg[Math.min(sortedFg.length - 1, Math.floor(q * sortedFg.length))];
  const p75 = pct(0.75);
  const p90 = pct(0.9);
  const p95 = pct(0.95);

  const focalThreshold = meanIntensity + 1.8 * stdIntensity;
  const focalHyperintensityRatio =
    effectivePixels.filter((v) => v > focalThreshold).length / Math.max(1, effectivePixels.length);

  // 16-bin histogram for UI + 8-bin for model features
  const hist16 = new Array(16).fill(0);
  for (const v of effectivePixels) {
    const b = Math.min(15, Math.max(0, Math.floor(v * 16)));
    hist16[b]++;
  }
  const histNorm16 = hist16.map((c) => c / Math.max(1, effectivePixels.length));
  const hist8 = new Array(8).fill(0);
  for (let i = 0; i < 8; i++) hist8[i] = histNorm16[2 * i] + histNorm16[2 * i + 1];

  let entropy = 0;
  for (const p of histNorm16) {
    if (p > 1e-9) entropy -= p * Math.log2(p);
  }

  // Sobel-like gradient magnitude across 64x64
  const grad = new Float32Array(N * N);
  let gradSum = 0;
  let gradCount = 0;
  for (let y = 1; y < N - 1; y++) {
    for (let x = 1; x < N - 1; x++) {
      const gx =
        gray[y * N + (x + 1)] - gray[y * N + (x - 1)] +
        0.5 * (gray[(y - 1) * N + (x + 1)] - gray[(y - 1) * N + (x - 1)]) +
        0.5 * (gray[(y + 1) * N + (x + 1)] - gray[(y + 1) * N + (x - 1)]);
      const gy =
        gray[(y + 1) * N + x] - gray[(y - 1) * N + x] +
        0.5 * (gray[(y + 1) * N + (x - 1)] - gray[(y - 1) * N + (x - 1)]) +
        0.5 * (gray[(y + 1) * N + (x + 1)] - gray[(y - 1) * N + (x + 1)]);
      const mag = Math.sqrt(gx * gx + gy * gy);
      grad[y * N + x] = mag;
      if (fgMask[y * N + x]) {
        gradSum += mag;
        gradCount++;
      }
    }
  }
  const edgeEnergyMean = gradSum / Math.max(1, gradCount);

  // 4x4 spatial zone means (16) + 4x4 gradient zone means (16)
  const zoneMeans: number[] = [];
  const zoneGrads: number[] = [];
  for (let zy = 0; zy < 4; zy++) {
    for (let zx = 0; zx < 4; zx++) {
      let s = 0;
      let g = 0;
      for (let y = zy * 16; y < (zy + 1) * 16; y++) {
        for (let x = zx * 16; x < (zx + 1) * 16; x++) {
          s += gray[y * N + x];
          g += grad[y * N + x];
        }
      }
      zoneMeans.push(s / 256);
      zoneGrads.push(g / 256);
    }
  }

  // Bilateral hemisphere asymmetry (4 vertical bands x [meanDiff, maxDiff] = 8 features)
  // Find approximate horizontal center of mass of foreground
  let cxSum = 0;
  let fgTotal = 0;
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      if (fgMask[y * N + x]) {
        cxSum += x;
        fgTotal++;
      }
    }
  }
  const midX = fgTotal > 0 ? Math.round(cxSum / fgTotal) : N / 2;

  const asymFeatures: number[] = [];
  let totalAsym = 0;
  let totalAsymCount = 0;
  for (let band = 0; band < 4; band++) {
    let bSum = 0;
    let bMax = 0;
    let bCount = 0;
    for (let y = band * 16; y < (band + 1) * 16; y++) {
      for (let d = 1; d < 26; d++) {
        const lx = midX - d;
        const rx = midX + d;
        if (lx >= 0 && rx < N) {
          if (fgMask[y * N + lx] || fgMask[y * N + rx]) {
            const diff = Math.abs(gray[y * N + lx] - gray[y * N + rx]);
            bSum += diff;
            if (diff > bMax) bMax = diff;
            bCount++;
            totalAsym += diff;
            totalAsymCount++;
          }
        }
      }
    }
    asymFeatures.push(bSum / Math.max(1, bCount));
    asymFeatures.push(bMax);
  }
  const asymmetryScore = Math.min(1, (totalAsym / Math.max(1, totalAsymCount)) / 0.25);

  // Anatomical zone summary (4 features): inferior midline (pituitary/sellar), superior midline, peripheral, core
  const boxMean = (x0: number, x1: number, y0: number, y1: number) => {
    let s = 0;
    let c = 0;
    for (let y = y0; y < y1; y++) {
      for (let x = x0; x < x1; x++) {
        s += gray[y * N + x];
        c++;
      }
    }
    return s / Math.max(1, c);
  };
  const inferiorMid = boxMean(22, 42, 38, 56);
  const superiorMid = boxMean(22, 42, 10, 26);
  const centralCore = boxMean(20, 44, 22, 42);
  const peripheralRing = Math.max(0, meanIntensity - centralCore);

  // Assemble 56-dim descriptor vector
  const vector: number[] = [
    ...hist8, // 8
    meanIntensity,
    stdIntensity,
    skewness,
    p75,
    p90,
    p95,
    entropy / 4,
    focalHyperintensityRatio, // 8
    ...zoneMeans, // 16
    ...zoneGrads, // 16
    ...asymFeatures, // 8
    inferiorMid,
    superiorMid,
    centralCore,
    peripheralRing, // 4  -> Total = 60 features
  ];

  // Build 24x24 activation / saliency map (intensity z-score + bilateral asymmetry + local edge energy)
  const G = 24;
  const rawMap: number[][] = Array.from({ length: G }, () => new Array(G).fill(0));
  let maxVal = 1e-6;
  for (let gy = 0; gy < G; gy++) {
    for (let gx = 0; gx < G; gx++) {
      const y0 = Math.floor((gy / G) * N);
      const y1 = Math.min(N, Math.max(y0 + 1, Math.floor(((gy + 1) / G) * N)));
      const x0 = Math.floor((gx / G) * N);
      const x1 = Math.min(N, Math.max(x0 + 1, Math.floor(((gx + 1) / G) * N)));
      let sInt = 0;
      let sGrad = 0;
      let sAsym = 0;
      let sFg = 0;
      let count = 0;
      for (let y = y0; y < y1; y++) {
        for (let x = x0; x < x1; x++) {
          const v = gray[y * N + x];
          const mirrorX = Math.max(0, Math.min(N - 1, 2 * midX - x));
          const asym = Math.abs(v - gray[y * N + mirrorX]);
          sInt += v;
          sGrad += grad[y * N + x];
          sAsym += asym;
          sFg += fgMask[y * N + x];
          count++;
        }
      }
      const fgFrac = sFg / Math.max(1, count);
      if (fgFrac < 0.25) {
        rawMap[gy][gx] = 0;
        continue;
      }
      const mInt = sInt / count;
      const mGrad = sGrad / count;
      const mAsym = sAsym / count;
      // Weight bright focal deviations, asymmetric regions, and strong texture edges inside brain mask
      const zInt = Math.max(0, (mInt - meanIntensity) / Math.max(0.08, stdIntensity));
      const score = fgFrac * (0.42 * mAsym * 3.0 + 0.36 * Math.min(2.2, zInt) / 2.2 + 0.22 * mGrad * 2.5);
      // Slight inward taper to avoid bright skull rim dominating the visualization
      const dx = (gx + 0.5) / G - 0.5;
      const dy = (gy + 0.5) / G - 0.5;
      const radial = Math.sqrt(dx * dx + dy * dy);
      const rimAtten = radial > 0.39 ? Math.max(0.15, 1 - (radial - 0.39) * 5.2) : 1.0;
      const val = score * rimAtten;
      rawMap[gy][gx] = val;
      if (val > maxVal) maxVal = val;
    }
  }

  // Smooth once with 3x3 Gaussian-like kernel and normalize to [0, 1]
  const heatmapGrid: number[][] = Array.from({ length: G }, () => new Array(G).fill(0));
  let smoothMax = 1e-6;
  let peakX = 12;
  let peakY = 12;
  for (let y = 0; y < G; y++) {
    for (let x = 0; x < G; x++) {
      let acc = 0;
      let wSum = 0;
      for (let ky = -1; ky <= 1; ky++) {
        for (let kx = -1; kx <= 1; kx++) {
          const ny = y + ky;
          const nx = x + kx;
          if (ny >= 0 && ny < G && nx >= 0 && nx < G) {
            const w = ky === 0 && kx === 0 ? 4 : ky === 0 || kx === 0 ? 2 : 1;
            acc += rawMap[ny][nx] * w;
            wSum += w;
          }
        }
      }
      const v = acc / wSum;
      heatmapGrid[y][x] = v;
      if (v > smoothMax) {
        smoothMax = v;
        peakX = x;
        peakY = y;
      }
    }
  }
  for (let y = 0; y < G; y++) {
    for (let x = 0; x < G; x++) {
      heatmapGrid[y][x] = Number((heatmapGrid[y][x] / smoothMax).toFixed(3));
    }
  }

  const normPeakX = Number(((peakX + 0.5) / G).toFixed(3));
  const normPeakY = Number(((peakY + 0.5) / G).toFixed(3));

  return {
    vector,
    stats: {
      originalWidth: width,
      originalHeight: height,
      aspectRatio: Number((width / Math.max(1, height)).toFixed(2)),
      isGrayscale,
      foregroundRatio: Number(foregroundRatio.toFixed(3)),
      meanIntensity: Number(meanIntensity.toFixed(3)),
      stdIntensity: Number(stdIntensity.toFixed(3)),
      entropy: Number(entropy.toFixed(3)),
      asymmetryScore: Number(asymmetryScore.toFixed(3)),
      focalHyperintensityRatio: Number(focalHyperintensityRatio.toFixed(3)),
      edgeEnergyMean: Number(edgeEnergyMean.toFixed(3)),
      tensorShape: '1 × 64 × 64 (normalized grayscale → 60 descriptors)',
      histogram: histNorm16.map((v) => Number(v.toFixed(4))),
    },
    heatmapGrid,
    peakRegion: {
      x: normPeakX,
      y: normPeakY,
      radius: 0.14,
      intensity: Number(Math.min(1, maxVal * 0.95).toFixed(3)),
      quadrant: describeQuadrant(normPeakX, normPeakY),
    },
    resized64: gray,
  };
}

export function softmax(logits: number[]): number[] {
  const max = Math.max(...logits);
  const exps = logits.map((v) => Math.exp(v - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export function predictWithBaselineModel(
  vector: number[],
  model: BaselineModelWeights
): {
  predictedClass: MriClass;
  probabilities: Record<MriClass, number>;
  confidence: number;
  anomalyScore: number;
  isFlaggedAbnormal: boolean;
} {
  const xNorm = vector.map((v, i) => (v - model.featureMeans[i]) / Math.max(1e-6, model.featureStds[i]));
  const logits = model.classes.map((_, c) => {
    let dot = model.biases[c];
    for (let i = 0; i < xNorm.length; i++) {
      dot += model.weights[c][i] * xNorm[i];
    }
    return dot;
  });
  const probs = softmax(logits);
  let bestIdx = 0;
  for (let c = 1; c < probs.length; c++) {
    if (probs[c] > probs[bestIdx]) bestIdx = c;
  }
  const probMap: Record<MriClass, number> = {
    glioma: Number(probs[0].toFixed(4)),
    meningioma: Number(probs[1].toFixed(4)),
    notumor: Number(probs[2].toFixed(4)),
    pituitary: Number(probs[3].toFixed(4)),
  };
  const anomalyScore = Number((1 - probMap.notumor).toFixed(4));
  return {
    predictedClass: model.classes[bestIdx],
    probabilities: probMap,
    confidence: Number(probs[bestIdx].toFixed(4)),
    anomalyScore,
    isFlaggedAbnormal: anomalyScore >= 0.5,
  };
}
