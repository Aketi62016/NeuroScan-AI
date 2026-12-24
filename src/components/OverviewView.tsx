import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { ArrowRight, Upload, Images, ShieldCheck } from 'lucide-react';
import {
  CLASS_DISPLAY_NAME,
  type DatasetManifest,
  type EvaluationReport,
  type NavSection,
  type SingleAnalysisResponse,
} from '../types';

interface OverviewViewProps {
  manifest: DatasetManifest;
  evaluation: EvaluationReport;
  activeAnalysis: SingleAnalysisResponse | null;
  onNavigate: (section: NavSection) => void;
}

const WORKFLOW_STEPS = [
  { num: '01', title: 'Upload MRI', detail: 'JPEG scan or sample' },
  { num: '02', title: 'Analyze MRI', detail: 'Live model processing' },
  { num: '03', title: 'View Prediction', detail: 'Preliminary category' },
  { num: '04', title: 'View AI Heatmap', detail: 'Original / Heatmap toggle' },
  { num: '05', title: 'Confidence Scores', detail: 'All 4 class scores' },
  { num: '06', title: 'Download PDF', detail: 'Complete analysis report' },
];

export function OverviewView({
  manifest,
  evaluation,
  activeAnalysis,
  onNavigate,
}: OverviewViewProps) {
  const classChartData = manifest.classes.map((cls) => ({
    name: CLASS_DISPLAY_NAME[cls],
    images: manifest.classDistribution[cls].count,
  }));

  return (
    <div className="space-y-8">
      <div className="flex flex-col gap-5 border-b border-slate-200 pb-6 lg:flex-row lg:items-end lg:justify-between">
        <div className="max-w-2xl">
          <p className="text-xs font-medium text-cyan-700">Educational &amp; Research Decision-Support Prototype</p>
          <h1 className="mt-1.5 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
            NeuroScan AI — Brain MRI Analysis
          </h1>
          <p className="mt-2 text-sm leading-relaxed text-slate-600">
            Analyze 2D brain MRI scans using a reproducible model trained strictly on the official Mars-Shot-X-Dataset ({manifest.totalRepositoryImages.toLocaleString()} images). No external API key is required for the core analysis or PDF workflow.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-3 shrink-0">
          <button
            onClick={() => onNavigate('gallery')}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-800 transition-colors hover:bg-slate-50 whitespace-nowrap"
          >
            <Images className="h-4 w-4 text-slate-500" />
            Sample Gallery
          </button>
          <button
            onClick={() => onNavigate('upload')}
            className="inline-flex items-center gap-2 rounded-lg bg-[#0B1628] px-4 py-2.5 text-sm font-medium text-white transition-colors hover:bg-[#132238] whitespace-nowrap"
          >
            <Upload className="h-4 w-4 text-cyan-400" />
            Upload MRI
          </button>
        </div>
      </div>

      {/* Key Metrics */}
      <div className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-slate-200 bg-slate-200 lg:grid-cols-4">
        <div className="bg-white p-5">
          <div className="text-xs font-medium text-slate-500">Dataset Images</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {manifest.totalRepositoryImages.toLocaleString()}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            {manifest.cohortSummary.trainCount} train · {manifest.cohortSummary.valCount} held-out val
          </div>
        </div>
        <div className="bg-white p-5">
          <div className="text-xs font-medium text-slate-500">Binary Triage Accuracy</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {(evaluation.binaryAbnormalMetrics.accuracy * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            ROC-AUC {evaluation.binaryAbnormalMetrics.rocAuc.toFixed(3)}
          </div>
        </div>
        <div className="bg-white p-5">
          <div className="text-xs font-medium text-slate-500">Recall (Sensitivity)</div>
          <div className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">
            {(evaluation.binaryAbnormalMetrics.recallSensitivity * 100).toFixed(1)}%
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            Specificity {(evaluation.binaryAbnormalMetrics.specificity * 100).toFixed(1)}%
          </div>
        </div>
        <div className="bg-white p-5">
          <div className="text-xs font-medium text-slate-500">Latest Analysis</div>
          <div className="mt-2 text-lg font-semibold text-slate-900">
            {activeAnalysis ? CLASS_DISPLAY_NAME[activeAnalysis.slice.baselinePrediction.predictedClass] : 'Ready'}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            {activeAnalysis
              ? `Conf ${(activeAnalysis.slice.baselinePrediction.confidence * 100).toFixed(1)}% · PDF Ready`
              : 'Upload or pick a sample'}
          </div>
        </div>
      </div>

      {/* Streamlined Workflow */}
      <div className="rounded-xl border border-slate-200 bg-white p-6">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Guided Workflow</h2>
            <p className="mt-0.5 text-xs text-slate-500">From MRI selection to explainable heatmap and downloadable PDF report</p>
          </div>
          <button
            onClick={() => onNavigate('upload')}
            className="inline-flex items-center gap-1 text-xs font-medium text-cyan-700 hover:text-cyan-800 whitespace-nowrap"
          >
            Start analysis
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
        <div className="mt-5 grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
          {WORKFLOW_STEPS.map((st) => (
            <div key={st.num} className="border-t-2 border-slate-200 pt-3">
              <div className="font-mono text-xs font-semibold text-cyan-700 tabular-nums">{st.num}</div>
              <div className="mt-1 text-sm font-semibold text-slate-900">{st.title}</div>
              <div className="mt-0.5 text-xs text-slate-500">{st.detail}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Dataset Chart + Integrity Summary */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-3 lg:items-stretch">
        <div className="rounded-xl border border-slate-200 bg-white p-6 lg:col-span-2">
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Dataset Distribution</h2>
              <p className="mt-0.5 text-xs text-slate-500">Official Mars-Shot-X-Dataset class counts</p>
            </div>
            <button
              onClick={() => onNavigate('performance')}
              className="text-xs font-medium text-cyan-700 hover:text-cyan-800 whitespace-nowrap"
            >
              Performance Dashboard
            </button>
          </div>
          <div className="mt-5 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classChartData} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: '#334155', fontSize: 12 }} axisLine={{ stroke: '#CBD5E1' }} tickLine={false} />
                <YAxis tick={{ fill: '#64748B', fontSize: 12 }} axisLine={false} tickLine={false} />
                <Tooltip
                  cursor={{ fill: '#F1F5F9' }}
                  contentStyle={{ backgroundColor: '#0B1628', border: 'none', borderRadius: '8px', color: '#F8FAFC', fontSize: '12px' }}
                />
                <Bar dataKey="images" name="Images" fill="#0B1628" radius={[4, 4, 0, 0]} maxBarSize={56} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="flex flex-col justify-between rounded-xl border border-slate-200 bg-white p-6">
          <div>
            <div className="flex items-center gap-2 text-slate-900">
              <ShieldCheck className="h-5 w-5 text-cyan-700" />
              <h2 className="text-base font-semibold">Clinical Safety &amp; Privacy</h2>
            </div>
            <ul className="mt-4 space-y-2.5 text-xs leading-relaxed text-slate-600">
              <li><strong className="text-slate-900">Zero API key required</strong> for core MRI analysis, heatmap visualization, or PDF export.</li>
              <li><strong className="text-slate-900">Genuine outputs only:</strong> predictions and heatmaps come directly from real pixels and trained weights.</li>
              <li><strong className="text-slate-900">Privacy first:</strong> uploaded scans are processed in memory with no patient identifiers saved.</li>
              <li><strong className="text-slate-900">Educational scope:</strong> preliminary results always require qualified medical review.</li>
            </ul>
          </div>
          <button
            onClick={() => onNavigate('limitations')}
            className="mt-4 inline-flex items-center gap-1 border-t border-slate-100 pt-3 text-xs font-medium text-cyan-700 hover:text-cyan-800"
          >
            Read Model Limitations
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
