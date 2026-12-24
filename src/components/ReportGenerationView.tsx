import { useState } from 'react';
import {
  Download,
  Loader2,
  CheckCircle2,
  AlertCircle,
  Save,
} from 'lucide-react';
import { MriCanvas } from './MriCanvas';
import { generateAndDownloadPdfReport } from '../utils/pdfReport';
import {
  CLASS_DISPLAY_NAME,
  type GeneratedSummary,
  type MriClass,
  type NavSection,
  type ReviewRecord,
  type SingleAnalysisResponse,
} from '../types';

interface ReportGenerationViewProps {
  analysis: SingleAnalysisResponse | null;
  heatmapOpacity: number;
  onReviewSaved: (review: ReviewRecord) => void;
  onNavigate: (section: NavSection) => void;
}

/** Deterministic structured findings narrative derived strictly from verified model outputs (zero external API required). */
function buildDeterministicSummary(analysis: SingleAnalysisResponse): GeneratedSummary {
  const { slice } = analysis;
  const pred = slice.baselinePrediction;
  const clsName = CLASS_DISPLAY_NAME[pred.predictedClass];
  const flagText = pred.isFlaggedAbnormal
    ? 'flagged as potentially suspicious for human radiologist review'
    : 'not flagged as abnormal at the 0.50 screening threshold';

  const narrative =
    `Preliminary analysis of 2D brain MRI slice "${slice.filename}" (${slice.preprocessing.originalWidth}×${slice.preprocessing.originalHeight} px) ` +
    `classified the image as "${clsName}" with a model confidence score of ${(pred.confidence * 100).toFixed(1)}% and an abnormality score of ` +
    `${(pred.anomalyScore * 100).toFixed(1)}% (${flagText}). ` +
    `The explainable AI heatmap indicates peak feature attention in the ${slice.peakRegion.quadrant} region ` +
    `(bilateral asymmetry index: ${slice.preprocessing.asymmetryScore.toFixed(3)}, entropy: ${slice.preprocessing.entropy.toFixed(2)}). ` +
    `This attention map is not a confirmed tumor boundary. ` +
    `Because single 2D slices cannot replace complete volumetric clinical assessment, review by a qualified radiologist is mandatory.`;

  return {
    modelUsed: 'Verified Local Report Builder',
    generatedAt: new Date().toISOString(),
    summary: {
      overallAssessment: `Preliminary AI classification: ${clsName} (${(pred.confidence * 100).toFixed(1)}% model confidence). Human radiologist verification required.`,
      slicesAnalysed: 1,
      suspiciousCount: pred.isFlaggedAbnormal ? 1 : 0,
      topSuspiciousSliceNumbers: pred.isFlaggedAbnormal ? [1] : [],
      keyFindings: [
        `Predicted category: ${clsName} (${(pred.confidence * 100).toFixed(1)}% model confidence — not a medical diagnosis probability)`,
        `Abnormality score: ${(pred.anomalyScore * 100).toFixed(1)}% (threshold 50.0%)`,
        `Peak attention region: ${slice.peakRegion.quadrant}`,
      ],
      highlightedRegionsNote: 'AI Heatmap highlights model attention from asymmetry, hyperintensity, and edge energy — not a confirmed tumor boundary.',
      uncertaintyAndLimitations: 'Educational/research prototype trained on Mars-Shot-X-Dataset. False positives and false negatives can occur.',
      narrativeSummary: narrative,
    },
  };
}

export function ReportGenerationView({
  analysis,
  heatmapOpacity,
  onReviewSaved,
  onNavigate,
}: ReportGenerationViewProps) {
  const [reviewerName, setReviewerName] = useState('Attending Radiologist (Research Demo)');
  const [finalDecision, setFinalDecision] = useState<ReviewRecord['finalDecision']>(
    'Inconclusive — Request Additional Imaging'
  );
  const [clinicalNotes, setClinicalNotes] = useState('');

  const [savingReview, setSavingReview] = useState(false);
  const [reviewFeedback, setReviewFeedback] = useState<string | null>(null);
  const [downloading, setDownloading] = useState(false);
  const [downloadSuccess, setDownloadSuccess] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  if (!analysis) {
    return (
      <div className="rounded-xl border border-slate-200 bg-white p-12 text-center space-y-3">
        <h2 className="text-lg font-semibold text-slate-900">Report Generation Ready After Analysis</h2>
        <p className="mx-auto max-w-md text-sm text-slate-500">
          Upload a valid JPEG MRI scan or analyze a sample from the Sample MRI Gallery to unlock the downloadable PDF report.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-3 pt-2">
          <button
            disabled
            className="inline-flex cursor-not-allowed items-center gap-2 rounded-lg bg-slate-200 px-4 py-2.5 text-sm font-medium text-slate-500"
          >
            <Download className="h-4 w-4" />
            Download PDF Report
          </button>
          <button
            onClick={() => onNavigate('upload')}
            className="rounded-lg bg-[#0891B2] px-4 py-2.5 text-sm font-medium text-white hover:bg-[#0E7490]"
          >
            Upload MRI
          </button>
          <button
            onClick={() => onNavigate('gallery')}
            className="rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-sm font-medium text-slate-800 hover:bg-slate-50"
          >
            Sample Gallery
          </button>
        </div>
      </div>
    );
  }

  const { slice, analyzedAt } = analysis;
  const pred = slice.baselinePrediction;
  const classOrder: MriClass[] = ['glioma', 'meningioma', 'pituitary', 'notumor'];
  const reportSummary = buildDeterministicSummary(analysis);
  const explainabilityLabel = analysis.explainability.isGradCam
    ? 'Grad-CAM Heatmap (PyTorch CNN)'
    : 'Local Spatial Activation Heatmap (Baseline Model)';

  async function handleSaveReview() {
    setSavingReview(true);
    setReviewFeedback(null);
    try {
      const res = await fetch('/api/reviews', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          studyId: analysis!.study.id,
          studyLabel: analysis!.study.name,
          reviewerName,
          finalDecision,
          status: 'completed',
          sliceDecisions: { [slice.sampleId]: { action: finalDecision.startsWith('Disagree') ? 'rejected' : 'accepted' } },
          clinicalNotes,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Unable to save review.');
      onReviewSaved(data.review as ReviewRecord);
      setReviewFeedback('Reviewer sign-off saved and included in the PDF report.');
    } catch (err: unknown) {
      setReviewFeedback(err instanceof Error ? err.message : 'Failed to save sign-off.');
    } finally {
      setSavingReview(false);
    }
  }

  async function handleDownloadPdf() {
    setDownloading(true);
    setDownloadError(null);
    setDownloadSuccess(null);
    try {
      const filename = await generateAndDownloadPdfReport({
        slice,
        analyzedAt,
        heatmapOpacity,
        explainabilityLabel,
        summary: reportSummary,
        reviewerName: reviewerName.trim(),
        reviewerDecision: finalDecision,
        clinicalNotes: clinicalNotes.trim(),
      });
      setDownloadSuccess(`Downloaded ${filename}`);
    } catch (err: unknown) {
      setDownloadError(err instanceof Error ? err.message : 'PDF generation failed.');
    } finally {
      setDownloading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 border-b border-slate-200 pb-5 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="text-xs font-medium text-cyan-700">Exportable Medical Research Summary · Works Offline</p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-slate-900">PDF Reports</h1>
          <p className="mt-1 text-sm text-slate-600">
            Preview the complete analysis report and click <strong className="font-semibold text-slate-900">Download PDF Report</strong> to export it with embedded MRI images, heatmap, confidence scores, and disclaimer.
          </p>
        </div>

        <button
          onClick={() => void handleDownloadPdf()}
          disabled={downloading}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-[#0B1628] px-5 py-3 text-sm font-semibold text-white transition-colors hover:bg-[#132238] disabled:opacity-60 whitespace-nowrap shrink-0"
        >
          {downloading ? <Loader2 className="h-4 w-4 animate-spin text-cyan-400" /> : <Download className="h-4 w-4 text-cyan-400" />}
          {downloading ? 'Generating PDF…' : 'Download PDF Report'}
        </button>
      </div>

      {downloadSuccess && (
        <div className="flex items-center gap-2 rounded-lg border border-teal-200 bg-teal-50 px-4 py-2.5 text-xs font-medium text-teal-800">
          <CheckCircle2 className="h-4 w-4 shrink-0" />
          <span>{downloadSuccess}</span>
        </div>
      )}
      {downloadError && (
        <div className="flex items-center gap-2 rounded-lg border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-800">
          <AlertCircle className="h-4 w-4 shrink-0" />
          <span>{downloadError}</span>
        </div>
      )}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12 xl:items-start">
        {/* Live Report Preview */}
        <div className="overflow-hidden rounded-xl border border-slate-300 bg-white xl:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2 bg-[#0B1628] px-6 py-4 text-white">
            <div>
              <div className="text-lg font-bold tracking-tight">NeuroScan <span className="text-cyan-400">AI</span></div>
              <div className="text-xs text-slate-300">Preliminary Brain MRI Analysis Report</div>
            </div>
            <div className="text-right font-mono text-[11px] text-slate-300 tabular-nums">
              {new Date(analyzedAt).toLocaleString()}
            </div>
          </div>

          <div className="space-y-5 p-6">
            <div className="grid grid-cols-2 gap-4 border-b border-slate-100 pb-4 text-xs sm:grid-cols-4">
              <div>
                <div className="text-slate-400">File</div>
                <div className="mt-0.5 truncate font-mono font-medium text-slate-900">{slice.filename}</div>
              </div>
              <div>
                <div className="text-slate-400">Predicted Category</div>
                <div className="mt-0.5 font-semibold text-slate-900">{CLASS_DISPLAY_NAME[pred.predictedClass]}</div>
              </div>
              <div>
                <div className="text-slate-400">Top Confidence</div>
                <div className="mt-0.5 font-mono font-semibold text-slate-900 tabular-nums">{(pred.confidence * 100).toFixed(1)}%</div>
              </div>
              <div>
                <div className="text-slate-400">Privacy</div>
                <div className="mt-0.5 font-medium text-teal-700">No PII Stored</div>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <div className="mb-1 text-xs font-semibold text-slate-700">Original MRI</div>
                <MriCanvas src={slice.publicUrl} alt={slice.filename} showHeatmap={false} />
              </div>
              <div>
                <div className="mb-1 text-xs font-semibold text-slate-700">
                  AI Heatmap ({Math.round(heatmapOpacity * 100)}%)
                </div>
                <MriCanvas
                  src={slice.publicUrl}
                  alt={`${slice.filename} AI heatmap`}
                  heatmapGrid={slice.heatmapGrid}
                  showHeatmap={true}
                  opacity={heatmapOpacity}
                  peakRegion={slice.peakRegion}
                />
              </div>
            </div>

            <div className="space-y-2 border-t border-slate-100 pt-4">
              <div className="text-xs font-semibold text-slate-800">
                Model Confidence Scores (Preliminary — not probability of a medical diagnosis)
              </div>
              {classOrder.map((cls) => {
                const prob = pred.probabilities[cls];
                return (
                  <div key={cls} className="flex items-center gap-3 text-xs">
                    <span className="w-24 text-slate-600">{CLASS_DISPLAY_NAME[cls]}</span>
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-100">
                      <div
                        className={`h-full rounded-full ${cls === pred.predictedClass ? 'bg-[#0891B2]' : 'bg-slate-300'}`}
                        style={{ width: `${Math.max(1.5, prob * 100)}%` }}
                      />
                    </div>
                    <span className="w-12 text-right font-mono text-slate-800 tabular-nums">{(prob * 100).toFixed(1)}%</span>
                  </div>
                );
              })}
            </div>

            <div className="space-y-1.5 border-t border-slate-100 pt-4 text-xs">
              <div className="font-semibold text-slate-900">Structured Findings Summary</div>
              <p className="leading-relaxed text-slate-700">{reportSummary.summary.narrativeSummary}</p>
            </div>

            <div className="rounded-lg bg-slate-50 px-4 py-3 text-xs text-slate-600">
              <span className="font-semibold text-slate-900">Explainability Source: </span>
              {explainabilityLabel}. Heatmaps indicate relative model attention and are not confirmed tumor boundaries.
            </div>

            <div className="rounded-lg border border-rose-200 bg-rose-50/70 px-4 py-3 text-[11px] leading-relaxed text-rose-900">
              <strong>Medical Disclaimer:</strong> Educational and research decision-support prototype trained only on Mars-Shot-X-Dataset. Not intended for independent medical diagnosis. Qualified radiologist review is mandatory.
            </div>
          </div>
        </div>

        {/* Right: Optional Radiologist Sign-off Notes */}
        <div className="rounded-xl border border-slate-200 bg-white p-5 space-y-4 xl:col-span-4">
          <div>
            <h2 className="text-sm font-semibold text-slate-900">Optional Reviewer Notes</h2>
            <p className="text-[11px] text-slate-500">Included in the exported PDF report</p>
          </div>
          <label className="block text-xs">
            <span className="font-medium text-slate-700">Reviewer Name</span>
            <input
              type="text"
              value={reviewerName}
              onChange={(e) => setReviewerName(e.target.value)}
              className="mt-1 w-full rounded-lg border border-slate-300 px-3 py-2 text-xs focus:border-cyan-600 focus:outline-none"
            />
          </label>
          <label className="block text-xs">
            <span className="font-medium text-slate-700">Human Review Decision</span>
            <select
              value={finalDecision}
              onChange={(e) => setFinalDecision(e.target.value as ReviewRecord['finalDecision'])}
              className="mt-1 w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs focus:border-cyan-600 focus:outline-none"
            >
              <option value="Agree — Abnormal Findings Present">Agree — Abnormal Findings Present</option>
              <option value="Agree — No Abnormalities Detected">Agree — No Abnormalities Detected</option>
              <option value="Disagree — Override AI Assessment">Disagree — Override AI Assessment</option>
              <option value="Inconclusive — Request Additional Imaging">Inconclusive — Request Additional Imaging</option>
            </select>
          </label>
          <label className="block text-xs">
            <span className="font-medium text-slate-700">Clinical Notes</span>
            <textarea
              rows={4}
              value={clinicalNotes}
              onChange={(e) => setClinicalNotes(e.target.value)}
              placeholder="Document review notes or follow-up imaging recommendations…"
              className="mt-1 w-full rounded-lg border border-slate-300 p-2.5 text-xs focus:border-cyan-600 focus:outline-none"
            />
          </label>
          <button
            onClick={() => void handleSaveReview()}
            disabled={savingReview}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 disabled:opacity-50"
          >
            <Save className="h-3.5 w-3.5" />
            {savingReview ? 'Saving…' : 'Save Reviewer Sign-Off'}
          </button>
          {reviewFeedback && <p className="text-xs text-teal-700">{reviewFeedback}</p>}
        </div>
      </div>
    </div>
  );
}
