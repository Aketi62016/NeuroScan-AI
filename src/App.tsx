import { useEffect, useState } from 'react';
import {
  LayoutDashboard,
  Upload,
  Images,
  ScanSearch,
  BarChart3,
  FileDown,
  ShieldAlert,
  Menu,
  X,
} from 'lucide-react';
import { OverviewView } from './components/OverviewView';
import { UploadAnalyzeView } from './components/UploadAnalyzeView';
import { SampleGalleryView } from './components/SampleGalleryView';
import { FindingsVisualizationView } from './components/FindingsVisualizationView';
import { PerformanceDashboardView } from './components/PerformanceDashboardView';
import { ReportGenerationView } from './components/ReportGenerationView';
import { ModelLimitationsView } from './components/ModelLimitationsView';
import type {
  AnalysisStageId,
  AnalysisTrackerState,
  BackendStatus,
  DatasetManifest,
  EvaluationReport,
  ModelMeta,
  NavSection,
  ReviewRecord,
  SingleAnalysisResponse,
  ValidationCatalogItem,
} from './types';

const NAV_ITEMS: Array<{ id: NavSection; label: string; icon: typeof LayoutDashboard }> = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'upload', label: 'MRI Upload & Analysis', icon: Upload },
  { id: 'gallery', label: 'Sample MRI Gallery', icon: Images },
  { id: 'findings', label: 'Findings & Heatmap', icon: ScanSearch },
  { id: 'performance', label: 'Performance Dashboard', icon: BarChart3 },
  { id: 'report', label: 'PDF Reports', icon: FileDown },
  { id: 'limitations', label: 'Model Limitations', icon: ShieldAlert },
];

const SECTION_TITLE: Record<NavSection, string> = {
  overview: 'Overview',
  upload: 'MRI Upload & Analysis',
  gallery: 'Sample MRI Gallery',
  findings: 'Findings & Heatmap',
  performance: 'Performance Dashboard',
  report: 'PDF Reports',
  limitations: 'Model Limitations',
};

const EMPTY_TRACKER: AnalysisTrackerState = {
  activeStage: null,
  completedStages: [],
  errorStage: null,
  errorMessage: null,
};

function delay(ms: number) {
  return new Promise((r) => setTimeout(r, ms));
}

export default function App() {
  const [section, setSection] = useState<NavSection>('overview');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const [manifest, setManifest] = useState<DatasetManifest | null>(null);
  const [catalog, setCatalog] = useState<ValidationCatalogItem[]>([]);
  const [evaluation, setEvaluation] = useState<EvaluationReport | null>(null);
  const [modelMeta, setModelMeta] = useState<ModelMeta | null>(null);
  const [backendStatus, setBackendStatus] = useState<BackendStatus | null>(null);

  const [activeAnalysis, setActiveAnalysis] = useState<SingleAnalysisResponse | null>(null);
  const [heatmapOpacity, setHeatmapOpacity] = useState(0.55);
  const [tracker, setTracker] = useState<AnalysisTrackerState>(EMPTY_TRACKER);

  useEffect(() => {
    async function loadData() {
      setLoading(true);
      setLoadError(null);
      try {
        const [dsRes, evRes, bkRes] = await Promise.all([
          fetch('/api/dataset'),
          fetch('/api/evaluation'),
          fetch('/api/backend/status').catch(() => null),
        ]);
        if (!dsRes.ok || !evRes.ok) {
          throw new Error('Failed to load dataset or evaluation data from server.');
        }
        const dsJson = await dsRes.json();
        const evJson = await evRes.json();
        setManifest(dsJson.manifest);
        setCatalog(dsJson.validationCatalog || []);
        setEvaluation(evJson.evaluation);
        setModelMeta(evJson.modelMeta);
        if (bkRes && bkRes.ok) {
          setBackendStatus((await bkRes.json()) as BackendStatus);
        }
      } catch (err: unknown) {
        setLoadError(err instanceof Error ? err.message : 'Unable to connect to NeuroScan AI backend.');
      } finally {
        setLoading(false);
      }
    }
    void loadData();
  }, []);

  function navigate(target: NavSection) {
    setSection(target);
    setMobileMenuOpen(false);
  }

  function advanceStage(
    completed: AnalysisStageId[],
    active: AnalysisStageId | null
  ) {
    setTracker({
      activeStage: active,
      completedStages: completed,
      errorStage: null,
      errorMessage: null,
    });
  }

  async function runTrackedAnalysis(
    payload: { fileName: string; imageBase64: string } | { sampleId: string },
    autoNavigate = true
  ) {
    let currentStage: AnalysisStageId = 'upload';
    try {
      advanceStage([], 'upload');
      await delay(100);

      currentStage = 'validation';
      advanceStage(['upload'], 'validation');
      await delay(100);

      currentStage = 'preprocessing';
      advanceStage(['upload', 'validation'], 'preprocessing');
      await delay(120);

      currentStage = 'classification';
      advanceStage(['upload', 'validation', 'preprocessing'], 'classification');

      const res = await fetch('/api/analyze-single', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Analysis failed on the server.');
      }

      const result = data as SingleAnalysisResponse;
      currentStage = 'visualization';
      advanceStage(['upload', 'validation', 'preprocessing', 'classification'], 'visualization');
      await delay(140);

      const done: AnalysisStageId[] = [
        'upload',
        'validation',
        'preprocessing',
        'classification',
        'visualization',
        'completed',
      ];

      setActiveAnalysis(result);
      advanceStage(done, null);

      if (autoNavigate) {
        await delay(220);
        setSection('findings');
        setMobileMenuOpen(false);
      }
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Unexpected analysis error.';
      setTracker((prev) => ({
        ...prev,
        activeStage: null,
        errorStage: currentStage,
        errorMessage: msg,
      }));
      throw err;
    }
  }

  function handleResetDemo() {
    setActiveAnalysis(null);
    setTracker(EMPTY_TRACKER);
  }

  function handleReviewSaved(_review: ReviewRecord) {
    // Saved cleanly on server
  }

  return (
    <div className="flex min-h-screen bg-[#F8FAFC] text-slate-900">
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-40 bg-slate-950/60 lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* 7-Item Dark Navy Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 flex w-64 shrink-0 flex-col bg-[#0B1628] text-slate-200 transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-white/10 px-6">
          <button
            onClick={() => navigate('overview')}
            className="text-left text-lg font-bold tracking-tight text-white whitespace-nowrap shrink-0"
          >
            NeuroScan <span className="text-cyan-400">AI</span>
          </button>
          <button
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close navigation menu"
            className="rounded p-1 text-slate-400 hover:text-white lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 px-3 py-5">
          {NAV_ITEMS.map(({ id, label, icon: Icon }) => {
            const active = section === id;
            return (
              <button
                key={id}
                onClick={() => navigate(id)}
                className={`flex w-full items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors whitespace-nowrap shrink-0 ${
                  active
                    ? 'bg-cyan-500/15 text-cyan-300'
                    : 'text-slate-300 hover:bg-white/5 hover:text-white'
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-cyan-400' : 'text-slate-400'}`} />
                <span className="truncate">{label}</span>
              </button>
            );
          })}
        </nav>

        <div className="border-t border-white/10 px-5 py-4 text-[11px] leading-relaxed text-slate-400">
          <div className="font-medium text-slate-200">Local ML Prototype</div>
          <div className="mt-0.5">Educational use only. Qualified medical review mandatory.</div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-30 flex h-16 items-center justify-between gap-4 border-b border-slate-200 bg-white px-4 sm:px-8">
          <div className="flex items-center gap-3 min-w-0">
            <button
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="rounded-md p-1.5 text-slate-600 hover:bg-slate-100 lg:hidden"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="hidden text-slate-400 sm:inline whitespace-nowrap">NeuroScan AI</span>
              <span className="hidden text-slate-300 sm:inline">/</span>
              <span className="truncate font-semibold text-slate-900 whitespace-nowrap">{SECTION_TITLE[section]}</span>
            </div>
          </div>

          <button
            onClick={() => navigate(section === 'upload' && activeAnalysis ? 'findings' : 'upload')}
            className="inline-flex items-center gap-2 rounded-lg bg-[#0891B2] px-4 py-2 text-xs font-medium text-white transition-colors hover:bg-[#0E7490] whitespace-nowrap shrink-0"
          >
            {section === 'upload' && activeAnalysis ? (
              <>
                <ScanSearch className="h-3.5 w-3.5" />
                View Results
              </>
            ) : (
              <>
                <Upload className="h-3.5 w-3.5" />
                Upload MRI
              </>
            )}
          </button>
        </header>

        <main className="mx-auto w-full max-w-[1320px] flex-1 px-4 py-8 sm:px-8">
          {loading ? (
            <div className="space-y-6">
              <div className="h-20 animate-pulse rounded-xl bg-slate-200/70" />
              <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
                {[1, 2, 3, 4].map((i) => (
                  <div key={i} className="h-28 animate-pulse rounded-xl bg-slate-200/70" />
                ))}
              </div>
              <div className="h-64 animate-pulse rounded-xl bg-slate-200/70" />
            </div>
          ) : loadError || !manifest || !evaluation || !modelMeta ? (
            <div className="rounded-xl border border-rose-200 bg-rose-50 p-8 text-center">
              <h2 className="text-base font-semibold text-rose-900">Unable to load NeuroScan AI</h2>
              <p className="mt-1 text-sm text-rose-700">{loadError || 'Server data was incomplete.'}</p>
            </div>
          ) : (
            <>
              {section === 'overview' && (
                <OverviewView
                  manifest={manifest}
                  evaluation={evaluation}
                  activeAnalysis={activeAnalysis}
                  onNavigate={navigate}
                />
              )}
              {section === 'upload' && (
                <UploadAnalyzeView
                  tracker={tracker}
                  backendStatus={backendStatus}
                  onAnalyzeUpload={(fileName, imageBase64) =>
                    runTrackedAnalysis({ fileName, imageBase64 }, true)
                  }
                  onNavigate={navigate}
                />
              )}
              {section === 'gallery' && (
                <SampleGalleryView
                  catalog={catalog}
                  activeAnalysis={activeAnalysis}
                  tracker={tracker}
                  onAnalyzeSample={(sampleId) => runTrackedAnalysis({ sampleId }, false)}
                  onResetDemo={handleResetDemo}
                  onOpenFindings={() => navigate('findings')}
                />
              )}
              {section === 'findings' && (
                <FindingsVisualizationView
                  analysis={activeAnalysis}
                  heatmapOpacity={heatmapOpacity}
                  onChangeOpacity={setHeatmapOpacity}
                  onNavigate={navigate}
                />
              )}
              {section === 'performance' && (
                <PerformanceDashboardView
                  manifest={manifest}
                  evaluation={evaluation}
                  modelMeta={modelMeta}
                />
              )}
              {section === 'report' && (
                <ReportGenerationView
                  analysis={activeAnalysis}
                  heatmapOpacity={heatmapOpacity}
                  onReviewSaved={handleReviewSaved}
                  onNavigate={navigate}
                />
              )}
              {section === 'limitations' && (
                <ModelLimitationsView
                  manifest={manifest}
                  evaluation={evaluation}
                />
              )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
