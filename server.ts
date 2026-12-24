import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import { createServer as createViteServer } from 'vite';
import {
  buildGrayscalePngDataUrl,
  extractMriFeatures,
  predictWithBaselineModel,
  validateMriBuffer,
  type BaselineModelWeights,
  type MriClass,
} from './server/imaging.ts';

const app = express();
const PORT = Number(process.env.PORT || 3000);
const FASTAPI_URL = (process.env.FASTAPI_BACKEND_URL || 'http://127.0.0.1:8000').replace(/\/+$/, '');

// Read server-side API key strictly from environment (NEVER exposed to browser or logged)
function getNeuroscanApiKey(): string {
  return (process.env.NEUROSCAN_API_KEY || '').trim();
}

app.use(express.json({ limit: '25mb' }));

// Load inspected dataset manifest, trained baseline model weights, and real evaluation report from disk
const MANIFEST_PATH = path.resolve('server/data/datasetManifest.json');
const WEIGHTS_PATH = path.resolve('outputs/baseline_model_weights.json');
const EVAL_PATH = path.resolve('outputs/evaluation_report.json');
const REVIEWS_PATH = path.resolve('outputs/radiologist_reviews.json');
const CNN_WEIGHTS_PATH = path.resolve('outputs/cnn_best.pt');
const CNN_EVAL_PATH = path.resolve('outputs/cnn_eval_report.json');

interface ManifestSample {
  id: string;
  split: 'train' | 'val';
  label: MriClass;
  isAbnormal: boolean;
  filename: string;
  repoPath: string;
  localPath: string;
  publicUrl: string | null;
  bytes: number;
  gitSha: string;
  sha256: string;
}

interface ReviewRecord {
  id: string;
  studyId: string;
  studyLabel: string;
  reviewerName: string;
  finalDecision:
    | 'Agree — Abnormal Findings Present'
    | 'Agree — No Abnormalities Detected'
    | 'Disagree — Override AI Assessment'
    | 'Inconclusive — Request Additional Imaging';
  status: 'in_review' | 'completed';
  sliceDecisions: Record<string, { action: 'accepted' | 'rejected' | 'pending'; note?: string }>;
  clinicalNotes: string;
  updatedAt: string;
  completedAt?: string;
}

const manifest = JSON.parse(fs.readFileSync(MANIFEST_PATH, 'utf-8'));
const baselineWeights: BaselineModelWeights = JSON.parse(fs.readFileSync(WEIGHTS_PATH, 'utf-8'));
const evalReport = JSON.parse(fs.readFileSync(EVAL_PATH, 'utf-8'));
const valSamples: ManifestSample[] = manifest.samples.filter((s: ManifestSample) => s.split === 'val');

function readJsonFile<T>(filePath: string, fallback: T): T {
  try {
    if (!fs.existsSync(filePath)) return fallback;
    return JSON.parse(fs.readFileSync(filePath, 'utf-8')) as T;
  } catch {
    return fallback;
  }
}

function writeJsonFile(filePath: string, data: unknown) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, JSON.stringify(data, null, 2));
}

function computeUncertainty(probabilities: Record<MriClass, number>, confidence: number): {
  isUncertain: boolean;
  uncertaintyReason: string | null;
} {
  const sorted = Object.values(probabilities).sort((a, b) => b - a);
  const gap = sorted.length > 1 ? sorted[0] - sorted[1] : 1;
  if (confidence < 0.6) {
    return {
      isUncertain: true,
      uncertaintyReason: `Low top model confidence (${(confidence * 100).toFixed(1)}%). Review carefully.`,
    };
  }
  if (gap < 0.15) {
    return {
      isUncertain: true,
      uncertaintyReason: `Narrow gap between top two categories (${(gap * 100).toFixed(1)}%).`,
    };
  }
  return { isUncertain: false, uncertaintyReason: null };
}

function analyzeBufferWithBaseline(buffer: Buffer) {
  const feat = extractMriFeatures(buffer);
  const pred = predictWithBaselineModel(feat.vector, baselineWeights);
  const preprocessedUrl = buildGrayscalePngDataUrl(feat.resized64, 64);
  const uncertainty = computeUncertainty(pred.probabilities, pred.confidence);
  return {
    preprocessing: feat.stats,
    preprocessedUrl,
    heatmapGrid: feat.heatmapGrid,
    peakRegion: feat.peakRegion,
    baselinePrediction: {
      ...pred,
      ...uncertainty,
    },
  };
}

const catalogAnalysisMap = new Map<string, ReturnType<typeof analyzeBufferWithBaseline>>();
for (const s of valSamples) {
  const resolved = path.resolve(s.localPath);
  catalogAnalysisMap.set(s.id, analyzeBufferWithBaseline(fs.readFileSync(resolved)));
}

async function probeFastApi(): Promise<{
  reachable: boolean;
  apiKeyConfiguredOnFastApi: boolean;
  cnnReady: boolean;
  error: string | null;
}> {
  try {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 1400);
    const resp = await fetch(`${FASTAPI_URL}/health`, { signal: controller.signal });
    clearTimeout(timer);
    if (!resp.ok) {
      return {
        reachable: false,
        apiKeyConfiguredOnFastApi: false,
        cnnReady: false,
        error: `FastAPI backend responded with HTTP ${resp.status}.`,
      };
    }
    const body = (await resp.json()) as Record<string, unknown>;
    if (body.service !== 'neuroscan-ai-fastapi') {
      return {
        reachable: false,
        apiKeyConfiguredOnFastApi: false,
        cnnReady: false,
        error: 'Port responded, but it is not the NeuroScan AI FastAPI backend.',
      };
    }
    return {
      reachable: true,
      apiKeyConfiguredOnFastApi: Boolean(body.apiKeyConfigured),
      cnnReady: Boolean(body.cnnWeightsPresent),
      error: null,
    };
  } catch {
    return {
      reachable: false,
      apiKeyConfiguredOnFastApi: false,
      cnnReady: false,
      error: `FastAPI backend is not reachable at ${FASTAPI_URL}.`,
    };
  }
}

function resolveInputBuffer(body: {
  sampleId?: string;
  fileName?: string;
  imageBase64?: string;
}):
  | {
      ok: true;
      buf: Buffer;
      cleanB64: string;
      resolvedName: string;
      publicUrl: string;
      groundTruthLabel: MriClass | null;
      isGroundTruthAbnormal: boolean | null;
      repoPath: string | null;
      sampleId: string;
      isUserUpload: boolean;
    }
  | { ok: false; status: number; error: string } {
  if (body.sampleId) {
    const sample = valSamples.find((s) => s.id === body.sampleId);
    if (!sample) {
      return { ok: false, status: 404, error: 'Selected dataset sample was not found.' };
    }
    const baseDir = path.resolve('public/dataset');
    const resolvedPath = path.resolve(sample.localPath);
    if (!resolvedPath.startsWith(baseDir + path.sep)) {
      return { ok: false, status: 403, error: 'Invalid sample path.' };
    }
    const buf = fs.readFileSync(resolvedPath);
    return {
      ok: true,
      buf,
      cleanB64: buf.toString('base64'),
      resolvedName: sample.filename,
      publicUrl: sample.publicUrl || '',
      groundTruthLabel: sample.label,
      isGroundTruthAbnormal: sample.isAbnormal,
      repoPath: sample.repoPath,
      sampleId: sample.id,
      isUserUpload: false,
    };
  }

  if (body.imageBase64) {
    const cleanB64 = body.imageBase64.replace(/^data:image\/[a-zA-Z0-9+.-]+;base64,/, '');
    const buf = Buffer.from(cleanB64, 'base64');
    const validation = validateMriBuffer(buf);
    if (!validation.ok) {
      return { ok: false, status: 400, error: validation.error };
    }
    const hash = crypto.createHash('sha256').update(buf).digest('hex');
    return {
      ok: true,
      buf,
      cleanB64,
      resolvedName: body.fileName || 'uploaded_mri.jpg',
      publicUrl: `data:image/jpeg;base64,${cleanB64}`,
      groundTruthLabel: null,
      isGroundTruthAbnormal: null,
      repoPath: null,
      sampleId: `upload-${hash.slice(0, 12)}`,
      isUserUpload: true,
    };
  }

  return {
    ok: false,
    status: 400,
    error: 'Upload a valid grayscale JPEG brain MRI image or choose a sample first.',
  };
}

// --- API ROUTES (CLASSIFICATION ONLY, ZERO EXTERNAL GENERATIVE AI APIS) ---

app.get('/api/health', (_req, res) => {
  res.json({
    ok: true,
    externalAiApisUsed: false,
    datasetImages: manifest.totalRepositoryImages,
    cohortVal: valSamples.length,
  });
});

app.get('/api/backend/status', async (_req, res) => {
  const probe = await probeFastApi();
  const proxyKeyConfigured = Boolean(getNeuroscanApiKey());
  const cnnWeightsPresent = fs.existsSync(CNN_WEIGHTS_PATH);
  const cnnEvalReport = readJsonFile<Record<string, unknown> | null>(CNN_EVAL_PATH, null);

  res.json({
    fastApiReachable: probe.reachable,
    fastApiError: probe.error,
    proxyApiKeyConfigured: proxyKeyConfigured,
    fastApiKeyConfigured: probe.apiKeyConfiguredOnFastApi,
    cnnWeightsPresent,
    cnnReady: probe.reachable && probe.cnnReady && proxyKeyConfigured && probe.apiKeyConfiguredOnFastApi,
    baselineLocalReady: true,
    activeClassificationEngine:
      probe.reachable && probe.cnnReady && proxyKeyConfigured && probe.apiKeyConfiguredOnFastApi
        ? 'PyTorch CNN + Grad-CAM (FastAPI)'
        : 'Local Baseline Classifier (Mars-Shot-X)',
    cnnEvalReport,
  });
});

app.get('/api/dataset', (_req, res) => {
  res.json({
    manifest: {
      repositoryUrl: manifest.repositoryUrl,
      inspectedAt: manifest.inspectedAt,
      totalRepositoryImages: manifest.totalRepositoryImages,
      totalDirectories: manifest.totalDirectories,
      fileFormats: manifest.fileFormats,
      hasOfficialTestSplit: manifest.hasOfficialTestSplit,
      hasPatientIds: manifest.hasPatientIds,
      hasReadme: manifest.hasReadme,
      duplicateGitBlobShasInFullRepo: manifest.duplicateGitBlobShasInFullRepo,
      classDistribution: manifest.classDistribution,
      classes: manifest.classes,
      cohortSummary: manifest.cohortSummary,
      limitations: manifest.limitations,
    },
    validationCatalog: valSamples.map((s) => {
      const analysis = catalogAnalysisMap.get(s.id)!;
      return {
        sampleId: s.id,
        filename: s.filename,
        repoPath: s.repoPath,
        publicUrl: s.publicUrl,
        bytes: s.bytes,
        sha256: s.sha256,
        groundTruthLabel: s.label,
        isGroundTruthAbnormal: s.isAbnormal,
        predictedClass: analysis.baselinePrediction.predictedClass,
        anomalyScore: analysis.baselinePrediction.anomalyScore,
        confidence: analysis.baselinePrediction.confidence,
        isFlaggedAbnormal: analysis.baselinePrediction.isFlaggedAbnormal,
        isCorrect: analysis.baselinePrediction.predictedClass === s.label,
        asymmetryScore: analysis.preprocessing.asymmetryScore,
      };
    }),
  });
});

app.get('/api/evaluation', (_req, res) => {
  const reviews = readJsonFile<ReviewRecord[]>(REVIEWS_PATH, []);
  const cnnEvalReport = readJsonFile<Record<string, unknown> | null>(CNN_EVAL_PATH, null);
  res.json({
    evaluation: evalReport,
    cnnEvalReport,
    modelMeta: {
      modelName: baselineWeights.modelName,
      version: baselineWeights.version,
      trainedAt: baselineWeights.trainedAt,
      featureCount: baselineWeights.featureCount,
      hyperparameters: baselineWeights.hyperparameters,
    },
    reviewsSummary: {
      total: reviews.length,
      completed: reviews.filter((r) => r.status === 'completed').length,
      inReview: reviews.filter((r) => r.status === 'in_review').length,
    },
  });
});

app.post('/api/validate-mri', (req, res) => {
  const resolved = resolveInputBuffer(req.body as { sampleId?: string; fileName?: string; imageBase64?: string });
  if (!resolved.ok) {
    return res.status(resolved.status).json({ valid: false, error: resolved.error });
  }
  const feat = extractMriFeatures(resolved.buf);
  const preprocessedUrl = buildGrayscalePngDataUrl(feat.resized64, 64);
  res.json({
    valid: true,
    fileName: resolved.resolvedName,
    width: feat.stats.originalWidth,
    height: feat.stats.originalHeight,
    preprocessedUrl,
    validationNote:
      'Passed format, integrity, contrast, and grayscale heuristics. No trained binary MRI-vs-photo validator model is currently loaded.',
  });
});

app.post('/api/analyze-single', async (req, res) => {
  try {
    const resolved = resolveInputBuffer(req.body as { sampleId?: string; fileName?: string; imageBase64?: string });
    if (!resolved.ok) {
      return res.status(resolved.status).json({ error: resolved.error });
    }

    const { buf, cleanB64, resolvedName, publicUrl, groundTruthLabel, isGroundTruthAbnormal, repoPath, sampleId, isUserUpload } = resolved;
    const sha256 = crypto.createHash('sha256').update(buf).digest('hex');

    // Secure server-side proxy to Python FastAPI PyTorch CNN + Grad-CAM when configured
    const apiKey = getNeuroscanApiKey();
    if (fs.existsSync(CNN_WEIGHTS_PATH) && apiKey) {
      try {
        const controller = new AbortController();
        const timer = setTimeout(() => controller.abort(), 15000);
        const upstream = await fetch(`${FASTAPI_URL}/api/v1/analyze`, {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-API-Key': apiKey,
          },
          body: JSON.stringify({ fileName: resolvedName, imageBase64: cleanB64 }),
          signal: controller.signal,
        });
        clearTimeout(timer);

        if (upstream.status === 401 || upstream.status === 403) {
          return res.status(401).json({
            code: 'AUTH_ERROR',
            error: 'Authentication failed between server proxy and FastAPI backend. Check NEUROSCAN_API_KEY.',
          });
        }
        if (upstream.ok) {
          const py = (await upstream.json()) as {
            analyzedAt: string;
            modelName: string;
            preprocessedPreview: string;
            classification: {
              predictedClass: MriClass;
              probabilities: Record<MriClass, number>;
              confidence: number;
              anomalyScore: number;
              isFlaggedAbnormal: boolean;
              heatmapGrid: number[][];
              peakRegion: { x: number; y: number; radius: number; intensity: number; quadrant: string };
              explainabilityMethod: string;
            };
          };
          const localStats = extractMriFeatures(buf).stats;
          const uncertainty = computeUncertainty(py.classification.probabilities, py.classification.confidence);

          return res.json({
            analyzedAt: py.analyzedAt,
            engineType: 'cnn-gradcam',
            modelName: py.modelName,
            slice: {
              sliceIndex: 1,
              sampleId,
              filename: resolvedName,
              repoPath,
              publicUrl,
              preprocessedUrl: py.preprocessedPreview,
              bytes: buf.length,
              sha256,
              groundTruthLabel,
              isGroundTruthAbnormal,
              isUserUpload,
              preprocessing: localStats,
              heatmapGrid: py.classification.heatmapGrid,
              peakRegion: py.classification.peakRegion,
              baselinePrediction: {
                predictedClass: py.classification.predictedClass,
                probabilities: py.classification.probabilities,
                confidence: py.classification.confidence,
                anomalyScore: py.classification.anomalyScore,
                isFlaggedAbnormal: py.classification.isFlaggedAbnormal,
                ...uncertainty,
              },
            },
            explainability: {
              method: py.classification.explainabilityMethod,
              isGradCam: true,
              note: 'Grad-CAM heatmap highlights regions influencing the CNN prediction. It is NOT a confirmed tumor boundary.',
            },
            study: {
              id: `analysis-${sampleId}`,
              name: isUserUpload ? `Uploaded MRI — ${resolvedName}` : `Mars-Shot-X Sample — ${resolvedName}`,
              description: 'Processed through local FastAPI PyTorch CNN + Grad-CAM backend.',
              isSyntheticStack: false,
              isUserUpload,
              sliceCount: 1,
              slices: [],
            },
          });
        }
      } catch {
        // Fall through to trained local baseline classifier when FastAPI is offline
      }
    }

    // Real locally trained Mars-Shot-X baseline classifier (honest labeling, no fake Grad-CAM claim)
    const analysis = analyzeBufferWithBaseline(buf);
    res.json({
      analyzedAt: new Date().toISOString(),
      engineType: 'baseline-local',
      modelName: baselineWeights.modelName,
      slice: {
        sliceIndex: 1,
        sampleId,
        filename: resolvedName,
        repoPath,
        publicUrl,
        preprocessedUrl: analysis.preprocessedUrl,
        bytes: buf.length,
        sha256,
        groundTruthLabel,
        isGroundTruthAbnormal,
        isUserUpload,
        preprocessing: analysis.preprocessing,
        heatmapGrid: analysis.heatmapGrid,
        peakRegion: analysis.peakRegion,
        baselinePrediction: analysis.baselinePrediction,
      },
      explainability: {
        method: 'Local Spatial Activation Map (Intensity Asymmetry & Edge Energy)',
        isGradCam: false,
        note: 'This heatmap shows regions influencing the local model prediction and is NOT a confirmed tumor boundary. Load outputs/cnn_best.pt with FastAPI for CNN Grad-CAM.',
      },
      study: {
        id: `analysis-${sampleId}`,
        name: isUserUpload ? `Uploaded MRI — ${resolvedName}` : `Mars-Shot-X Sample — ${resolvedName}`,
        description: isUserUpload
          ? 'External JPEG MRI scan analyzed locally in memory. No patient identifiers are stored.'
          : 'Held-out slice from the Mars-Shot-X-Dataset (dataset label separated from prediction).',
        isSyntheticStack: false,
        isUserUpload,
        sliceCount: 1,
        slices: [],
      },
    });
  } catch (err: unknown) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Unexpected server error while analyzing MRI.' });
  }
});

// Radiologist / Reviewer notes persistence
app.get('/api/reviews', (_req, res) => {
  const reviews = readJsonFile<ReviewRecord[]>(REVIEWS_PATH, []);
  res.json({ reviews });
});

app.post('/api/reviews', (req, res) => {
  try {
    const body = req.body as Partial<ReviewRecord>;
    if (!body.studyId || !body.finalDecision) {
      return res.status(400).json({ error: 'studyId and finalDecision are required.' });
    }
    const reviews = readJsonFile<ReviewRecord[]>(REVIEWS_PATH, []);
    const now = new Date().toISOString();
    const record: ReviewRecord = {
      id: body.id || `rev-${Date.now()}`,
      studyId: body.studyId,
      studyLabel: body.studyLabel || body.studyId,
      reviewerName: (body.reviewerName || 'Reviewer (Educational Demo)').trim(),
      finalDecision: body.finalDecision,
      status: body.status === 'completed' ? 'completed' : 'in_review',
      sliceDecisions: body.sliceDecisions || {},
      clinicalNotes: body.clinicalNotes || '',
      updatedAt: now,
      completedAt: body.status === 'completed' ? now : undefined,
    };
    const existingIdx = reviews.findIndex((r) => r.studyId === record.studyId);
    if (existingIdx >= 0) reviews[existingIdx] = record;
    else reviews.unshift(record);
    writeJsonFile(REVIEWS_PATH, reviews);
    res.json({ review: record, totalReviews: reviews.length });
  } catch (err: unknown) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Failed to save review.' });
  }
});

// Ensure unknown/removed API endpoints return JSON 404 instead of SPA HTML
app.all('/api/*', (_req, res) => {
  res.status(404).json({ error: 'API endpoint not found.' });
});

async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve('dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`NeuroScan AI server listening on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start NeuroScan AI server:', err);
  process.exit(1);
});
