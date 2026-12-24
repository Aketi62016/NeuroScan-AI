import { useState } from 'react';
import { RotateCcw, Sparkles, Check, Loader2, ArrowRight, AlertCircle } from 'lucide-react';
import { AnalysisStatusTracker } from './AnalysisStatusTracker';
import {
  CLASS_DISPLAY_NAME,
  type AnalysisTrackerState,
  type MriClass,
  type SingleAnalysisResponse,
  type ValidationCatalogItem,
} from '../types';

interface SampleGalleryViewProps {
  catalog: ValidationCatalogItem[];
  activeAnalysis: SingleAnalysisResponse | null;
  tracker: AnalysisTrackerState;
  onAnalyzeSample: (sampleId: string) => Promise<void>;
  onResetDemo: () => void;
  onOpenFindings: () => void;
}

const CATEGORIES: MriClass[] = ['glioma', 'meningioma', 'pituitary', 'notumor'];

export function SampleGalleryView({
  catalog,
  activeAnalysis,
  tracker,
  onAnalyzeSample,
  onResetDemo,
  onOpenFindings,
}: SampleGalleryViewProps) {
  const [selectedSampleId, setSelectedSampleId] = useState<string | null>(null);
  const [filterCat, setFilterCat] = useState<'all' | MriClass>('all');
  const [analyzingId, setAnalyzingId] = useState<string | null>(null);
  const [sampleError, setSampleError] = useState<string | null>(null);

  const grouped: Record<MriClass, ValidationCatalogItem[]> = {
    glioma: catalog.filter((c) => c.groundTruthLabel === 'glioma').slice(0, 3),
    meningioma: catalog.filter((c) => c.groundTruthLabel === 'meningioma').slice(0, 3),
    pituitary: catalog.filter((c) => c.groundTruthLabel === 'pituitary').slice(0, 3),
    notumor: catalog.filter((c) => c.groundTruthLabel === 'notumor').slice(0, 3),
  };

  const visibleCategories = filterCat === 'all' ? CATEGORIES : [filterCat];

  async function handleRun(sampleId: string) {
    setSelectedSampleId(sampleId);
    setAnalyzingId(sampleId);
    setSampleError(null);
    try {
      await onAnalyzeSample(sampleId);
    } catch (err: unknown) {
      setSampleError(err instanceof Error ? err.message : 'Unable to analyze selected sample.');
    } finally {
      setAnalyzingId(null);
    }
  }

  function handleReset() {
    setSelectedSampleId(null);
    setSampleError(null);
    onResetDemo();
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 border-b border-slate-200 pb-5 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="text-xs font-medium text-cyan-700">Anonymized Mars-Shot-X Held-Out Samples</p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-slate-900">Sample MRI Gallery</h1>
          <p className="mt-1 max-w-2xl text-sm text-slate-600">
            Select and analyze anonymized sample scans across all four categories. Dataset folder labels are kept strictly separate from live model predictions.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-700 hover:bg-slate-50 whitespace-nowrap"
          >
            <RotateCcw className="h-3.5 w-3.5" />
            Reset Demo
          </button>
          <button
            onClick={() => selectedSampleId && void handleRun(selectedSampleId)}
            disabled={!selectedSampleId || analyzingId !== null}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#0891B2] px-4 py-2 text-xs font-semibold text-white hover:bg-[#0E7490] disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-500 whitespace-nowrap"
          >
            {analyzingId ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Sparkles className="h-3.5 w-3.5" />}
            Analyze Sample
          </button>
        </div>
      </div>

      <div className="inline-flex flex-wrap items-center gap-1 rounded-lg bg-slate-100 p-1">
        {(['all', ...CATEGORIES] as const).map((cat) => (
          <button
            key={cat}
            onClick={() => setFilterCat(cat)}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
              filterCat === cat ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            {cat === 'all' ? 'All Categories (12)' : CLASS_DISPLAY_NAME[cat]}
          </button>
        ))}
      </div>

      {sampleError && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{sampleError}</span>
        </div>
      )}

      <AnalysisStatusTracker tracker={tracker} />

      {activeAnalysis && !activeAnalysis.slice.isUserUpload && activeAnalysis.slice.groundTruthLabel && (
        <div className="flex flex-col gap-3 rounded-xl border border-slate-200 bg-white px-5 py-4 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-x-6 gap-y-2 text-xs">
            <div>
              <span className="text-slate-500">Dataset Label (Reference): </span>
              <span className="font-semibold text-slate-900">
                {CLASS_DISPLAY_NAME[activeAnalysis.slice.groundTruthLabel]}
              </span>
            </div>
            <div>
              <span className="text-slate-500">Model Prediction: </span>
              <span className="font-semibold text-cyan-800">
                {CLASS_DISPLAY_NAME[activeAnalysis.slice.baselinePrediction.predictedClass]} (
                {(activeAnalysis.slice.baselinePrediction.confidence * 100).toFixed(1)}%)
              </span>
            </div>
          </div>
          <button
            onClick={onOpenFindings}
            className="inline-flex items-center gap-1.5 rounded-lg bg-[#0B1628] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#132238] whitespace-nowrap shrink-0"
          >
            View Findings &amp; Heatmap
            <ArrowRight className="h-3.5 w-3.5 text-cyan-400" />
          </button>
        </div>
      )}

      <div className="space-y-8">
        {visibleCategories.map((cat) => (
          <section key={cat} className="space-y-3">
            <div className="flex items-baseline justify-between border-b border-slate-200 pb-2">
              <h2 className="text-base font-semibold text-slate-900">{CLASS_DISPLAY_NAME[cat]}</h2>
              <span className="text-xs text-slate-500">Reference folder: Training/{cat}</span>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {grouped[cat].map((item, idx) => {
                const isSelected = selectedSampleId === item.sampleId;
                return (
                  <div
                    key={item.sampleId}
                    className={`flex flex-col overflow-hidden rounded-xl border bg-white transition-colors ${
                      isSelected ? 'border-cyan-600' : 'border-slate-200 hover:border-slate-300'
                    }`}
                  >
                    <div className="flex aspect-[4/3] w-full items-center justify-center bg-[#050A14] p-2">
                      <img
                        src={item.publicUrl}
                        alt={`Anonymized ${CLASS_DISPLAY_NAME[cat]} MRI sample ${idx + 1}`}
                        className="h-full w-full object-contain"
                      />
                    </div>
                    <div className="flex flex-1 flex-col justify-between p-4">
                      <div>
                        <div className="flex items-baseline justify-between gap-2">
                          <span className="text-sm font-semibold text-slate-900">
                            {CLASS_DISPLAY_NAME[cat]} #{idx + 1}
                          </span>
                          <span className="text-[11px] text-slate-500 tabular-nums">
                            {(item.bytes / 1024).toFixed(1)} KB
                          </span>
                        </div>
                        <div className="mt-1 font-mono text-[11px] text-slate-500">
                          {item.filename}
                        </div>
                      </div>

                      <button
                        onClick={() => setSelectedSampleId(item.sampleId)}
                        className={`mt-4 inline-flex w-full items-center justify-center gap-1.5 rounded-lg border px-3 py-2 text-xs font-medium transition-colors ${
                          isSelected
                            ? 'border-cyan-600 bg-cyan-50 text-cyan-900'
                            : 'border-slate-300 bg-white text-slate-700 hover:bg-slate-50'
                        }`}
                      >
                        {isSelected && <Check className="h-3.5 w-3.5" />}
                        {isSelected ? 'Selected' : 'Select Sample'}
                      </button>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
