import { useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  BarChart,
  Bar,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ReferenceLine,
} from 'recharts';
import { ExternalLink, ShieldAlert } from 'lucide-react';
import {
  CLASS_DISPLAY_NAME,
  type DatasetManifest,
  type EvaluationReport,
  type ModelMeta,
} from '../types';

interface PerformanceDashboardViewProps {
  manifest: DatasetManifest;
  evaluation: EvaluationReport;
  modelMeta: ModelMeta;
}

export function PerformanceDashboardView({
  manifest,
  evaluation,
  modelMeta,
}: PerformanceDashboardViewProps) {
  const [metricScope, setMetricScope] = useState<'binary' | 'multiclass'>('binary');
  const { multiclassMetrics: mc, binaryAbnormalMetrics: bin, confusionMatrix: cm } = evaluation;
  const maxCell = Math.max(1, ...cm.matrix.flat());

  const kpis =
    metricScope === 'binary'
      ? [
          { label: 'Accuracy', value: `${(bin.accuracy * 100).toFixed(1)}%`, sub: `${bin.confusion.tp + bin.confusion.tn}/${evaluation.splitIntegrity.valSamples} correct` },
          { label: 'Precision', value: `${(bin.precision * 100).toFixed(1)}%`, sub: `TP ${bin.confusion.tp} / ${bin.confusion.tp + bin.confusion.fp}` },
          { label: 'Recall (Sensitivity)', value: `${(bin.recallSensitivity * 100).toFixed(1)}%`, sub: `TP ${bin.confusion.tp} / ${bin.confusion.tp + bin.confusion.fn}` },
          { label: 'F1 Score', value: `${(bin.f1Score * 100).toFixed(1)}%`, sub: `ROC-AUC ${bin.rocAuc.toFixed(3)}` },
          { label: 'Specificity', value: `${(bin.specificity * 100).toFixed(1)}%`, sub: `TN ${bin.confusion.tn} / ${bin.confusion.tn + bin.confusion.fp}` },
        ]
      : [
          { label: 'Accuracy (4-Class)', value: `${(mc.accuracy * 100).toFixed(1)}%`, sub: `n = ${evaluation.splitIntegrity.valSamples} held-out` },
          { label: 'Macro Precision', value: `${(mc.macroPrecision * 100).toFixed(1)}%`, sub: 'Unweighted class avg' },
          { label: 'Macro Recall', value: `${(mc.macroRecall * 100).toFixed(1)}%`, sub: 'Unweighted class avg' },
          { label: 'Macro F1 Score', value: `${(mc.macroF1 * 100).toFixed(1)}%`, sub: `Macro AUC ${mc.macroRocAuc.toFixed(3)}` },
          { label: 'Macro Specificity', value: `${(mc.macroSpecificity * 100).toFixed(1)}%`, sub: 'One-vs-Rest avg' },
        ];

  const distData = manifest.classes.map((cls) => ({
    name: CLASS_DISPLAY_NAME[cls],
    repo: manifest.classDistribution[cls].count,
    train: manifest.cohortSummary.perClassTrain[cls],
    val: manifest.cohortSummary.perClassVal[cls],
  }));

  return (
    <div className="space-y-8">
      <div className="flex flex-col gap-4 border-b border-slate-200 pb-5 lg:flex-row lg:items-end lg:justify-between">
        <div>
          <p className="text-xs font-medium text-cyan-700">Actual Labeled Held-Out Evaluation (n = {evaluation.splitIntegrity.valSamples})</p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-slate-900">Performance Dashboard</h1>
          <p className="mt-1 max-w-2xl text-sm text-slate-600">
            Metrics computed directly from <code className="font-mono text-xs text-slate-800">{modelMeta.modelName}</code> on held-out Mars-Shot-X-Dataset images with {evaluation.splitIntegrity.crossSplitSha256Overlap} SHA-256 overlap.
          </p>
        </div>

        {/* Scope Toggle */}
        <div className="inline-flex items-center gap-1 rounded-lg bg-slate-100 p-1 shrink-0">
          <button
            onClick={() => setMetricScope('binary')}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
              metricScope === 'binary' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            Binary Abnormal Triage
          </button>
          <button
            onClick={() => setMetricScope('multiclass')}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
              metricScope === 'multiclass' ? 'bg-white text-slate-900 shadow-sm' : 'text-slate-600 hover:text-slate-900'
            }`}
          >
            4-Class Metrics
          </button>
        </div>
      </div>

      {/* Accuracy / Precision / Recall / F1 / Specificity */}
      <div className="space-y-2.5">
        <div className="grid grid-cols-2 gap-px overflow-hidden rounded-xl border border-slate-200 bg-slate-200 lg:grid-cols-5">
          {kpis.map((k) => (
            <div key={k.label} className="bg-white p-5">
              <div className="text-xs font-medium text-slate-500">{k.label}</div>
              <div className="mt-2 font-mono text-2xl font-semibold text-slate-900 tabular-nums">{k.value}</div>
              <div className="mt-1 text-[11px] text-slate-500 tabular-nums">{k.sub}</div>
            </div>
          ))}
        </div>
        <p className="text-xs text-slate-500">
          {metricScope === 'multiclass'
            ? 'Multiclass Precision, Recall, Specificity, and F1 use macro-averaging (unweighted mean across all 4 classes: Glioma, Meningioma, Pituitary Tumor, and No Tumor).'
            : 'Binary triage treats Glioma, Meningioma, and Pituitary Tumor as abnormal vs. No Tumor at a 0.50 decision threshold.'}
        </p>
      </div>

      {/* Confusion Matrix + ROC Curve */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-6">
          <h2 className="text-base font-semibold text-slate-900">Confusion Matrix (4×4 Held-Out Val)</h2>
          <p className="mt-0.5 text-xs text-slate-500">Rows = Ground-truth folder label · Columns = Model prediction</p>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full border-collapse text-center text-xs">
              <thead>
                <tr>
                  <th className="p-2 text-left text-[11px] font-medium text-slate-400">True \ Pred</th>
                  {cm.labels.map((lbl) => (
                    <th key={lbl} className="p-2 font-medium text-slate-700">{CLASS_DISPLAY_NAME[lbl]}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {cm.matrix.map((row, rIdx) => (
                  <tr key={cm.labels[rIdx]}>
                    <td className="p-2 text-left font-medium text-slate-700 whitespace-nowrap">
                      {CLASS_DISPLAY_NAME[cm.labels[rIdx]]}
                    </td>
                    {row.map((count, cIdx) => {
                      const intensity = count / maxCell;
                      const isDiag = rIdx === cIdx;
                      const bg =
                        count === 0
                          ? '#F8FAFC'
                          : isDiag
                          ? `rgba(8, 145, 178, ${0.18 + intensity * 0.72})`
                          : `rgba(225, 29, 72, ${0.12 + intensity * 0.45})`;
                      const textColor = isDiag && intensity > 0.55 ? '#FFFFFF' : '#0F172A';
                      return (
                        <td
                          key={cIdx}
                          className="border border-white p-3.5 font-mono text-sm font-semibold tabular-nums"
                          style={{ backgroundColor: bg, color: textColor }}
                        >
                          {count}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-6">
          <div className="flex items-baseline justify-between">
            <div>
              <h2 className="text-base font-semibold text-slate-900">Binary ROC Curve</h2>
              <p className="mt-0.5 text-xs text-slate-500">Abnormal vs No Tumor across 41 thresholds</p>
            </div>
            <span className="font-mono text-sm font-semibold text-cyan-700 tabular-nums">AUC {bin.rocAuc.toFixed(3)}</span>
          </div>
          <div className="mt-4 h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={bin.rocCurve} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748B' }} />
                <YAxis dataKey="tpr" type="number" domain={[0, 1]} tick={{ fontSize: 11, fill: '#64748B' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0B1628', border: 'none', borderRadius: 6, color: '#fff', fontSize: 11 }}
                  formatter={(v, name) => [Number(v).toFixed(3), name === 'tpr' ? 'Sensitivity' : name]}
                />
                <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke="#94A3B8" strokeDasharray="4 4" />
                <Area type="monotone" dataKey="tpr" stroke="#0891B2" fill="#CFFAFE" fillOpacity={0.65} strokeWidth={2} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Dataset Distribution */}
      <div className="rounded-xl border border-slate-200 bg-white p-6">
        <h2 className="text-base font-semibold text-slate-900">Dataset Distribution (Official Mars-Shot-X Repository)</h2>
        <p className="mt-0.5 text-xs text-slate-500">
          5,712 images across 4 folder labels · {manifest.duplicateGitBlobShasInFullRepo} duplicate git-blob SHAs identified · {evaluation.splitIntegrity.crossSplitSha256Overlap} cross-split leakage
        </p>
        <div className="mt-4 h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={distData} margin={{ top: 8, right: 12, left: -8, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
              <XAxis dataKey="name" tick={{ fontSize: 12, fill: '#334155' }} />
              <YAxis tick={{ fontSize: 11, fill: '#64748B' }} />
              <Tooltip contentStyle={{ backgroundColor: '#0B1628', border: 'none', borderRadius: 6, color: '#fff', fontSize: 11 }} />
              <Bar dataKey="repo" name="Repository Count" fill="#0B1628" radius={[4, 4, 0, 0]} maxBarSize={56} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Training & Validation Accuracy + Loss Graphs */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-6">
          <h2 className="text-base font-semibold text-slate-900">Training &amp; Validation Accuracy</h2>
          <p className="mt-0.5 text-xs text-slate-500">Actual 4-class accuracy log across {modelMeta.hyperparameters.epochs} epochs</p>
          <div className="mt-4 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={evaluation.trainingHistory.map((h) => ({
                  epoch: h.epoch,
                  trainPct: Number((h.trainAcc * 100).toFixed(1)),
                  valPct: Number((h.valAcc * 100).toFixed(1)),
                }))}
                margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: '#64748B' }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#64748B' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0B1628', border: 'none', borderRadius: 6, color: '#fff', fontSize: 11 }}
                  formatter={(v) => [`${v}%`]}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="trainPct" name="Train Acc (%)" stroke="#0B1628" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="valPct" name="Val Acc (%)" stroke="#0891B2" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-6">
          <h2 className="text-base font-semibold text-slate-900">Training &amp; Validation Loss</h2>
          <p className="mt-0.5 text-xs text-slate-500">Cross-entropy loss curve from actual training logs</p>
          <div className="mt-4 h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={evaluation.trainingHistory.map((h) => ({
                  epoch: h.epoch,
                  trainLoss: Number(h.trainLoss.toFixed(3)),
                  valLoss: Number(h.valLoss.toFixed(3)),
                }))}
                margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
                <XAxis dataKey="epoch" tick={{ fontSize: 11, fill: '#64748B' }} />
                <YAxis tick={{ fontSize: 11, fill: '#64748B' }} />
                <Tooltip
                  contentStyle={{ backgroundColor: '#0B1628', border: 'none', borderRadius: 6, color: '#fff', fontSize: 11 }}
                  formatter={(v) => [Number(v).toFixed(3)]}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="trainLoss" name="Train Loss" stroke="#0B1628" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="valLoss" name="Val Loss" stroke="#E11D48" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Real False Positives & False Negatives */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-200 bg-white p-6">
          <h2 className="text-base font-semibold text-slate-900">False Positives ({evaluation.falsePositives.length})</h2>
          <p className="mt-0.5 text-xs text-slate-500">Ground-truth &ldquo;No Tumor&rdquo; slices flagged suspicious by baseline model</p>
          <div className="mt-4 space-y-3">
            {evaluation.falsePositives.map((fp) => (
              <div key={fp.id} className="flex items-center gap-3.5 border-b border-slate-100 pb-3 last:border-0 last:pb-0">
                <img src={fp.publicUrl} alt={fp.filename} className="h-14 w-14 shrink-0 rounded bg-black object-cover" />
                <div className="min-w-0 text-xs">
                  <div className="font-mono font-medium text-slate-900">{fp.filename}</div>
                  <div className="mt-0.5 text-slate-600 tabular-nums">
                    Predicted <span className="font-medium text-amber-700">{CLASS_DISPLAY_NAME[fp.predictedClass]}</span> · Anomaly {(fp.anomalyScore * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>

        <div className="rounded-xl border border-slate-200 bg-white p-6">
          <h2 className="text-base font-semibold text-slate-900">False Negatives ({evaluation.falseNegatives.length})</h2>
          <p className="mt-0.5 text-xs text-slate-500">Abnormal slices missed at threshold 0.50 — illustrates why human review is mandatory</p>
          <div className="mt-4 space-y-3">
            {evaluation.falseNegatives.map((fn) => (
              <div key={fn.id} className="flex items-center gap-3.5 border-b border-slate-100 pb-3 last:border-0 last:pb-0">
                <img src={fn.publicUrl} alt={fn.filename} className="h-14 w-14 shrink-0 rounded bg-black object-cover" />
                <div className="min-w-0 text-xs">
                  <div className="font-mono font-medium text-slate-900">{fn.filename}</div>
                  <div className="mt-0.5 text-slate-600 tabular-nums">
                    True <span className="font-medium text-rose-700">{CLASS_DISPLAY_NAME[fn.groundTruth]}</span> · Anomaly {(fn.anomalyScore * 100).toFixed(1)}%
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Dataset Limitations & Responsible AI */}
      <div className="rounded-xl border border-slate-200 bg-white p-6">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-100 pb-3">
          <div className="flex items-center gap-2">
            <ShieldAlert className="h-5 w-5 text-amber-700" />
            <h2 className="text-base font-semibold text-slate-900">Key Model Limitations &amp; Dataset Scope</h2>
          </div>
          <a
            href={manifest.repositoryUrl}
            target="_blank"
            rel="noopener noreferrer"
            className="inline-flex items-center gap-1 text-xs font-medium text-cyan-700 hover:text-cyan-800"
          >
            Official GitHub Dataset
            <ExternalLink className="h-3.5 w-3.5" />
          </a>
        </div>
        <ul className="mt-4 grid grid-cols-1 gap-x-8 gap-y-2.5 text-xs leading-relaxed text-slate-600 md:grid-cols-2 list-disc pl-4">
          {manifest.limitations.map((lim, i) => (
            <li key={i}>{lim}</li>
          ))}
        </ul>
      </div>
    </div>
  );
}
