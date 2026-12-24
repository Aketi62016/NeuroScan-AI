import { useState } from 'react';
import { ShieldAlert, ChevronDown, ChevronUp, ExternalLink } from 'lucide-react';
import { CLASS_DISPLAY_NAME, type DatasetManifest, type EvaluationReport } from '../types';

interface ModelLimitationsViewProps {
  manifest: DatasetManifest;
  evaluation: EvaluationReport;
}

const CORE_LIMITATIONS = [
  {
    title: 'Preliminary Predictions Only',
    body: 'All AI classifications and confidence scores are preliminary statistical outputs derived from extracted 2D image features. Confidence does not represent diagnostic certainty.',
  },
  {
    title: 'Dataset Scope & Missing Metadata',
    body: 'Trained exclusively on the official Mars-Shot-X-Dataset (5,712 2D JPEG images across Glioma, Meningioma, Pituitary Tumor, and No Tumor). The repository has 148 duplicate git-blob SHAs and omits patient IDs, scanner field strength, MRI sequence type (T1/T2/FLAIR), and an official Testing/ directory.',
  },
  {
    title: 'Prediction Errors Can Occur',
    body: 'On held-out validation slices, the baseline model produced real false positives and false negatives. Subtle lesions, low-contrast scans, or atypical presentations may be missed or misclassified.',
  },
  {
    title: 'Single 2D Slice Limitation',
    body: 'A single 2D MRI slice cannot replace a complete clinical assessment. Radiologists evaluate full 3D multi-sequence volumes alongside patient history, lab findings, and prior imaging.',
  },
  {
    title: 'Heatmap Is Not a Confirmed Boundary',
    body: 'The AI Heatmap reflects spatial model attention from intensity asymmetry, hyperintensity, and edge energy (or Grad-CAM once trained CNN weights are loaded). It is NOT a confirmed tumor boundary.',
  },
  {
    title: 'Heuristic MRI Input Validation Limitation',
    body: 'Upload validation currently checks JPEG decoding, resolution, grayscale saturation, brightness distribution, and contrast heuristics to reject obvious color photos, selfies, or corrupted files. It is not a trained medical-modality classifier and may occasionally reject unusual valid scans or admit grayscale non-MRI images until an optional trained validator model (outputs/mri_validator.pt) is added.',
  },
  {
    title: 'Educational & Research Purpose',
    body: 'NeuroScan AI is built strictly for educational demonstration and research prototyping. It is not cleared by any medical regulator and must never be used for independent medical diagnosis or treatment decisions.',
  },
];

export function ModelLimitationsView({ manifest, evaluation }: ModelLimitationsViewProps) {
  const [showAudit, setShowAudit] = useState(false);
  const { binaryAbnormalMetrics: bin } = evaluation;

  return (
    <div className="space-y-8">
      <div className="border-b border-slate-200 pb-5">
        <p className="text-xs font-medium text-cyan-700">Responsible AI &amp; Clinical Safety</p>
        <h1 className="mt-1 text-2xl font-bold tracking-tight text-slate-900">Model Limitations</h1>
        <p className="mt-1.5 max-w-2xl text-sm text-slate-600">
          Understanding what NeuroScan AI can and cannot conclude is essential for safe educational demonstration and research evaluation.
        </p>
      </div>

      {/* Prominent Educational Disclaimer */}
      <div className="flex items-start gap-3 rounded-xl border border-amber-200 bg-amber-50/70 p-5 text-sm text-amber-950">
        <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0 text-amber-700" />
        <div>
          <div className="font-semibold">Not for Independent Medical Diagnosis</div>
          <p className="mt-1 text-xs leading-relaxed text-amber-900">
            NeuroScan AI is an educational and research decision-support prototype. Every output must be verified by a qualified radiologist alongside complete clinical context and full volumetric imaging.
          </p>
        </div>
      </div>

      {/* Compact 6-Card Limitation Grid */}
      <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
        {CORE_LIMITATIONS.map((item, idx) => (
          <div key={item.title} className="rounded-xl border border-slate-200 bg-white p-5">
            <h2 className="text-sm font-semibold text-slate-900">
              <span className="mr-2 font-mono text-xs text-cyan-700 tabular-nums">0{idx + 1}.</span>
              {item.title}
            </h2>
            <p className="mt-2 text-xs leading-relaxed text-slate-600">{item.body}</p>
          </div>
        ))}
      </div>

      {/* Observed Validation Errors Summary */}
      <div className="grid grid-cols-1 gap-px overflow-hidden rounded-xl border border-slate-200 bg-slate-200 sm:grid-cols-3">
        <div className="bg-white p-5">
          <div className="text-xs text-slate-500">Held-Out False Positives</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-amber-700 tabular-nums">
            {bin.confusion.fp}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">Normal slices flagged suspicious</div>
        </div>
        <div className="bg-white p-5">
          <div className="text-xs text-slate-500">Held-Out False Negatives</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-rose-700 tabular-nums">
            {bin.confusion.fn}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">Abnormal slices missed at 0.50</div>
        </div>
        <div className="bg-white p-5">
          <div className="text-xs text-slate-500">Cross-Split SHA-256 Overlap</div>
          <div className="mt-1 font-mono text-2xl font-semibold text-teal-700 tabular-nums">
            {manifest.cohortSummary.crossSplitSha256Overlap}
          </div>
          <div className="mt-0.5 text-[11px] text-slate-500">Exact duplicate leakage prevented</div>
        </div>
      </div>

      {/* Local ML Backend, API Key & Weights Status */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 space-y-4">
        <div className="border-b border-slate-100 pb-3">
          <h2 className="text-sm font-semibold text-slate-900">Local ML Architecture, Dataset &amp; Setup Checklist</h2>
          <p className="mt-0.5 text-xs text-slate-500">
            Classification-only system with zero external generative AI APIs — secure Python FastAPI backend + server-side proxy
          </p>
        </div>
        <div className="grid grid-cols-1 gap-4 text-xs leading-relaxed text-slate-600 md:grid-cols-2">
          <div className="space-y-1.5">
            <div className="font-semibold text-slate-900">Dataset Source</div>
            <p>
              <strong>Mars-Shot-X-Dataset</strong> (5,712 JPEG brain MRI slices across 4 class folders: Glioma, Meningioma, Pituitary Tumor, and No Tumor).
            </p>
            <p>
              <strong>Split Integrity:</strong> Local stratified cohort (180 train / 60 held-out val, 0 SHA-256 overlap). Because patient IDs and an official test split are absent in the repository, full-cohort patient-level splitting is not possible.
            </p>
          </div>
          <div className="space-y-1.5">
            <div className="font-semibold text-slate-900">Pending Training &amp; Backend Setup</div>
            <ol className="list-decimal space-y-1 pl-4">
              <li>
                Train the PyTorch CNN in Colab (<code className="font-mono text-[11px] text-slate-800">notebooks/NeuroScan_CNN_Training.ipynb</code>) and save weights to <code className="font-mono text-[11px] text-slate-800">outputs/cnn_best.pt</code>.
              </li>
              <li>
                Optionally train a binary MRI-vs-non-MRI validator model and save it to <code className="font-mono text-[11px] text-slate-800">outputs/mri_validator.pt</code> to supplement heuristic upload checks.
              </li>
              <li>
                Configure <code className="font-mono text-[11px] text-slate-800">NEUROSCAN_API_KEY</code> in <code className="font-mono text-[11px] text-slate-800">.env</code> (see <code className="font-mono text-[11px] text-slate-800">SETUP.md</code>) and run <code className="font-mono text-[11px] text-slate-800">uvicorn backend.main:app --port 8000</code>.
              </li>
            </ol>
          </div>
        </div>
      </div>

      {/* Collapsible Optional Technical Dataset Audit */}
      <div className="overflow-hidden rounded-xl border border-slate-200 bg-white">
        <button
          onClick={() => setShowAudit((v) => !v)}
          className="flex w-full items-center justify-between px-6 py-4 text-left hover:bg-slate-50"
        >
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Technical Dataset Audit Details (Optional)</h2>
            <p className="text-xs text-slate-500">Repository metadata, duplicate blob count, and folder breakdown</p>
          </div>
          {showAudit ? <ChevronUp className="h-4 w-4 text-slate-500" /> : <ChevronDown className="h-4 w-4 text-slate-500" />}
        </button>

        {showAudit && (
          <div className="border-t border-slate-200 px-6 py-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
              <span>
                Total repository images: <strong className="font-mono text-slate-900 tabular-nums">{manifest.totalRepositoryImages.toLocaleString()}</strong> · Duplicate git-blob SHAs:{' '}
                <strong className="font-mono text-slate-900 tabular-nums">{manifest.duplicateGitBlobShasInFullRepo}</strong> · Patient IDs:{' '}
                <strong className="text-slate-900">Absent</strong> · Official test split:{' '}
                <strong className="text-slate-900">Absent</strong>
              </span>
              <a
                href={manifest.repositoryUrl}
                target="_blank"
                rel="noopener noreferrer"
                className="inline-flex items-center gap-1 font-medium text-cyan-700 hover:text-cyan-800"
              >
                Official GitHub Repo
                <ExternalLink className="h-3.5 w-3.5" />
              </a>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 bg-slate-50 text-slate-500">
                    <th className="px-4 py-2.5">Category</th>
                    <th className="px-3 py-2.5 text-right">Repo Count</th>
                    <th className="px-3 py-2.5 text-right">Avg KB</th>
                    <th className="px-4 py-2.5">Filename Prefixes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 tabular-nums">
                  {manifest.classes.map((cls) => {
                    const st = manifest.classDistribution[cls];
                    return (
                      <tr key={cls}>
                        <td className="px-4 py-2.5 font-medium text-slate-900">{CLASS_DISPLAY_NAME[cls]}</td>
                        <td className="px-3 py-2.5 text-right font-mono">{st.count.toLocaleString()}</td>
                        <td className="px-3 py-2.5 text-right font-mono text-slate-600">{(st.avgBytes / 1024).toFixed(1)}</td>
                        <td className="px-4 py-2.5 font-mono text-[11px] text-slate-600">
                          {Object.entries(st.prefixes).map(([p, n]) => `${p}* (${n})`).join(', ')}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
