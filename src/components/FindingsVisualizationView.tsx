import { useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  Eye,
  FileDown,
  Loader2,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { MriCanvas } from './MriCanvas';
import { generateAndDownloadPdfReport } from '../utils/pdfReport';
import {
  CLASS_DISPLAY_NAME,
  type MriClass,
  type NavSection,
  type SingleAnalysisResponse,
} from '../types';

interface FindingsVisualizationViewProps {
  analysis: SingleAnalysisResponse | null;
  heatmapOpacity: number;
  onChangeOpacity: (val: number) => void;
  onNavigate: (section: NavSection) => void;
}

type ViewerMode = 'side-by-side' | 'original' | 'preprocessed' | 'heatmap';

export function FindingsVisualizationView({
  analysis,
  heatmapOpacity,
  onChangeOpacity,
  onNavigate,
}: FindingsVisualizationViewProps) {
  const [viewerMode, setViewerMode] = useState<ViewerMode>('side-by-side');
  const [zoom, setZoom] = useState(1);
  const [revealTruth, setRevealTruth] = useState(false);

  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [pdfSuccess, setPdfSuccess] = useState<string | null>(null);
  const [pdfError, setPdfError] = useState<string | null>(null);

  if (!analysis) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-12 text-center">
        <h2 className="text-lg font-semibold text-slate-900">No MRI Analysis Available</h2>
        <p className="mt-1.5 text-sm text-slate-500">
          Upload a validated brain MRI scan or pick a sample from the Sample MRI Gallery to view predictions, model confidence scores, and the heatmap.
        </p>
        <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
          <button
            onClick={() => onNavigate('upload')}
            className="rounded-lg bg-[#0891B2] px-4 py-2 text-sm font-medium text-white hover:bg-[#0E7490]"
          >
            Upload MRI
          </button>
          <button
            onClick={() => onNavigate('gallery')}
            className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 hover:bg-slate-50"
          >
            Sample MRI Gallery
          </button>
        </div>
      </div>
    );
  }

  const { slice, analyzedAt, explainability } = analysis;
  const pred = slice.baselinePrediction;
  const classOrder: MriClass[] = ['glioma', 'meningioma', 'pituitary', 'notumor'];
  const heatmapLabel = explainability.isGradCam ? 'Grad-CAM Heatmap' : 'AI Heatmap';

  async function handleDownloadPdf() {
    setDownloadingPdf(true);
    setPdfError(null);
    setPdfSuccess(null);
    try {
      const filename = await generateAndDownloadPdfReport({
        slice,
        analyzedAt,
        heatmapOpacity,
        explainabilityLabel: explainability.isGradCam
          ? 'Grad-CAM Heatmap (PyTorch CNN)'
          : 'Local Spatial Activation Heatmap (Baseline Model)',
      });
      setPdfSuccess(`Downloaded ${filename}`);
    } catch (err: unknown) {
      setPdfError(err instanceof Error ? err.message : 'Unable to generate PDF report.');
    } finally {
      setDownloadingPdf(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 border-b border-slate-200 pb-4 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="text-xs font-medium text-cyan-700">
            {analysis.modelName || 'Local ML Classifier'} · {explainability.isGradCam ? 'PyTorch Grad-CAM' : 'Local Spatial Activation Map'}
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-slate-900">
            Findings &amp; Heatmap
          </h1>
          <p className="mt-0.5 text-xs text-slate-500">
            {slice.filename} · Analyzed {new Date(analyzedAt).toLocaleString()}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          {slice.groundTruthLabel && (
            <button
              onClick={() => setRevealTruth((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition-colors whitespace-nowrap ${
                revealTruth
                  ? 'border-cyan-600 bg-cyan-50 text-cyan-900'
                  : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
              }`}
            >
              <Eye className="h-3.5 w-3.5" />
              {revealTruth ? `Dataset Label: ${CLASS_DISPLAY_NAME[slice.groundTruthLabel]}` : 'Show Dataset Label'}
            </button>
          )}
          <button
            onClick={() => void handleDownloadPdf()}
            disabled={downloadingPdf}
            className="inline-flex items-center gap-2 rounded-lg bg-[#0B1628] px-4 py-2 text-xs font-semibold text-white transition-colors hover:bg-[#132238] disabled:opacity-60 whitespace-nowrap"
          >
            {downloadingPdf ? <Loader2 className="h-3.5 w-3.5 animate-spin text-cyan-400" /> : <FileDown className="h-3.5 w-3.5 text-cyan-400" />}
            {downloadingPdf ? 'Generating PDF…' : 'Download PDF Report'}
          </button>
        </div>
      </div>

      {pdfSuccess && (
        <div className="flex items-center gap-2 rounded-lg border border-teal-200 bg-teal-50 px-4 py-2.5 text-xs font-medium text-teal-800">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{pdfSuccess}</span>
        </div>
      )}
      {pdfError && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{pdfError}</span>
        </div>
      )}

      {/* Prediction Summary Banner */}
      <div
        className={`rounded-xl border p-5 space-y-3 ${
          pred.isFlaggedAbnormal ? 'border-amber-200 bg-amber-50/70' : 'border-teal-200 bg-teal-50/60'
        }`}
      >
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <div className="text-xs font-medium text-slate-600">
              Model Prediction — Educational Research Output (Not a Medical Diagnosis)
            </div>
            <div className="mt-1 flex flex-wrap items-baseline gap-3">
              <span className="text-2xl font-bold text-slate-900">
                {CLASS_DISPLAY_NAME[pred.predictedClass]}
              </span>
              <span className={`text-sm font-semibold ${pred.isFlaggedAbnormal ? 'text-amber-800' : 'text-teal-800'}`}>
                {pred.isFlaggedAbnormal ? 'Potentially Abnormal' : 'No Abnormality Flagged'}
              </span>
            </div>
          </div>
          <div className="text-left sm:text-right shrink-0">
            <div className="text-[11px] text-slate-500">Top Model Confidence</div>
            <div className="font-mono text-2xl font-bold text-slate-900 tabular-nums">
              {(pred.confidence * 100).toFixed(1)}%
            </div>
          </div>
        </div>

        {pred.isUncertain && (
          <div className="flex items-start gap-2 rounded-lg border border-amber-300 bg-white/80 px-3.5 py-2.5 text-xs text-amber-950">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
            <span>
              <strong className="font-semibold">Uncertain Prediction Warning:</strong>{' '}
              {pred.uncertaintyReason || 'Model confidence is low or split between categories.'}
            </span>
          </div>
        )}
      </div>

      {/* Main Comparison Viewer + Model Confidence Scores */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12 xl:items-start">
        <div className="flex flex-col rounded-xl border border-slate-800 bg-[#0A111D] p-5 text-slate-100 xl:col-span-8">
          <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
            <div className="inline-flex flex-wrap items-center gap-1 rounded-lg bg-slate-900 p-1">
              {(
                [
                  { id: 'side-by-side', label: 'Side by Side' },
                  { id: 'original', label: 'Original MRI' },
                  { id: 'preprocessed', label: 'Preprocessed' },
                  { id: 'heatmap', label: 'Heatmap View' },
                ] as const
              ).map((m) => (
                <button
                  key={m.id}
                  onClick={() => setViewerMode(m.id)}
                  className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                    viewerMode === m.id
                      ? 'bg-cyan-600 text-white'
                      : 'text-slate-300 hover:bg-slate-800 hover:text-white'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs text-slate-300">
              <div className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-slate-900 px-1 py-0.5">
                <button
                  onClick={() => setZoom((z) => Math.max(1, Number((z - 0.25).toFixed(2))))}
                  aria-label="Zoom out"
                  className="rounded p-1 hover:bg-slate-800 disabled:opacity-35"
                  disabled={zoom <= 1}
                >
                  <ZoomOut className="h-3.5 w-3.5" />
                </button>
                <span className="w-10 text-center font-mono text-[11px] tabular-nums">{Math.round(zoom * 100)}%</span>
                <button
                  onClick={() => setZoom((z) => Math.min(2.5, Number((z + 0.25).toFixed(2))))}
                  aria-label="Zoom in"
                  className="rounded p-1 hover:bg-slate-800 disabled:opacity-35"
                  disabled={zoom >= 2.5}
                >
                  <ZoomIn className="h-3.5 w-3.5" />
                </button>
                <button
                  onClick={() => setZoom(1)}
                  aria-label="Reset zoom"
                  className="rounded p-1 hover:bg-slate-800 disabled:opacity-35"
                  disabled={zoom === 1}
                >
                  <RotateCcw className="h-3 w-3" />
                </button>
              </div>

              <label className="flex items-center gap-2">
                <span>Opacity</span>
                <input
                  type="range"
                  min={0.15}
                  max={0.95}
                  step={0.05}
                  value={heatmapOpacity}
                  onChange={(e) => onChangeOpacity(Number(e.target.value))}
                  className="w-24 accent-cyan-400"
                />
                <span className="w-8 text-right font-mono tabular-nums">{Math.round(heatmapOpacity * 100)}%</span>
              </label>
            </div>
          </div>

          {viewerMode === 'side-by-side' ? (
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <div className="mb-1.5 text-xs font-semibold text-slate-200">Original MRI</div>
                <MriCanvas src={slice.publicUrl} alt={`Original MRI ${slice.filename}`} showHeatmap={false} zoom={zoom} />
              </div>
              <div>
                <div className="mb-1.5 text-xs font-semibold text-cyan-300">{heatmapLabel}</div>
                <MriCanvas
                  src={slice.publicUrl}
                  alt={`${heatmapLabel} ${slice.filename}`}
                  heatmapGrid={slice.heatmapGrid}
                  showHeatmap={true}
                  opacity={heatmapOpacity}
                  zoom={zoom}
                  peakRegion={slice.peakRegion}
                  showCrosshair={true}
                />
              </div>
            </div>
          ) : viewerMode === 'preprocessed' ? (
            <div className="mx-auto w-full max-w-md">
              <div className="mb-1.5 text-center text-xs font-semibold text-slate-200">
                Preprocessed MRI (Normalized Grayscale)
              </div>
              <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-slate-800 bg-[#050A14]">
                <img
                  src={slice.preprocessedUrl || slice.publicUrl}
                  alt="Preprocessed normalized MRI"
                  className="h-full w-full object-contain transition-transform duration-150"
                  style={{ transform: `scale(${zoom})` }}
                />
              </div>
            </div>
          ) : (
            <div className="mx-auto w-full max-w-md">
              <div className="mb-1.5 text-center text-xs font-semibold text-slate-200">
                {viewerMode === 'original' ? 'Original MRI' : heatmapLabel}
              </div>
              <MriCanvas
                src={slice.publicUrl}
                alt={slice.filename}
                heatmapGrid={slice.heatmapGrid}
                showHeatmap={viewerMode === 'heatmap'}
                opacity={heatmapOpacity}
                zoom={zoom}
                peakRegion={slice.peakRegion}
                showCrosshair={true}
              />
            </div>
          )}

          <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-800 bg-slate-900/70 px-3.5 py-2.5 text-[11px] text-slate-300">
            <div className="flex items-start gap-2">
              <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
              <span>
                The heatmap shows regions influencing the prediction and is <strong className="font-medium text-white">not a confirmed tumor boundary</strong>.
              </span>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <span className="text-slate-400">Low</span>
              <div className="h-2 w-24 rounded-sm" style={{ background: 'linear-gradient(90deg, #0000ff, #00ffff, #ffff00, #ff0000)' }} />
              <span className="text-slate-400">High</span>
            </div>
          </div>
        </div>

        <div className="space-y-5 xl:col-span-4">
          <div className="rounded-xl border border-slate-200 bg-white p-5">
            <h2 className="text-sm font-semibold text-slate-900">Model Confidence Scores</h2>
            <p className="mt-0.5 text-xs text-slate-500">
              Model confidence only — not the probability of a medical diagnosis
            </p>
            <div className="mt-4 space-y-3.5">
              {classOrder.map((cls) => {
                const prob = pred.probabilities[cls];
                const isTop = cls === pred.predictedClass;
                return (
                  <div key={cls}>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <span className={isTop ? 'font-semibold text-slate-900' : 'text-slate-600'}>
                        {CLASS_DISPLAY_NAME[cls]}
                      </span>
                      <span className="font-mono font-semibold text-slate-900 tabular-nums">
                        {(prob * 100).toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${isTop ? 'bg-[#0891B2]' : 'bg-slate-300'}`}
                        style={{ width: `${Math.max(1.5, prob * 100)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <button
            onClick={() => onNavigate('report')}
            className="w-full rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-xs font-medium text-slate-800 transition-colors hover:bg-slate-50"
          >
            Open PDF Reports &amp; Reviewer Notes
          </button>
        </div>
      </div>
    </div>
  );
}
