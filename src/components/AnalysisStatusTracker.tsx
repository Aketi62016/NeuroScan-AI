import { CheckCircle2, Circle, Loader2, XCircle } from 'lucide-react';
import type { AnalysisStageId, AnalysisTrackerState } from '../types';

export const ANALYSIS_STAGES: Array<{ id: AnalysisStageId; label: string }> = [
  { id: 'upload', label: 'Upload' },
  { id: 'validation', label: 'Validation' },
  { id: 'preprocessing', label: 'Preprocessing' },
  { id: 'classification', label: 'Classification' },
  { id: 'visualization', label: 'Visualization' },
  { id: 'completed', label: 'Completed' },
];

interface AnalysisStatusTrackerProps {
  tracker: AnalysisTrackerState;
}

export function AnalysisStatusTracker({ tracker }: AnalysisStatusTrackerProps) {
  if (!tracker.activeStage && tracker.completedStages.length === 0 && !tracker.errorStage) {
    return null;
  }

  const completedCount = tracker.completedStages.length;
  const pct = Math.min(100, Math.round((completedCount / ANALYSIS_STAGES.length) * 100));

  return (
    <div className="rounded-xl border border-slate-200 bg-white p-5">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-slate-900">Analysis Status</h3>
        <span
          className={`font-mono text-xs font-medium tabular-nums ${
            tracker.errorStage
              ? 'text-rose-700'
              : completedCount === ANALYSIS_STAGES.length
              ? 'text-teal-700'
              : 'text-cyan-700'
          }`}
        >
          {tracker.errorStage ? 'Failed' : `${pct}%`}
        </span>
      </div>

      <div className="mt-3 h-1.5 w-full overflow-hidden rounded-full bg-slate-100">
        <div
          className={`h-full rounded-full transition-all duration-300 ${
            tracker.errorStage ? 'bg-rose-600' : completedCount === ANALYSIS_STAGES.length ? 'bg-teal-600' : 'bg-[#0891B2]'
          }`}
          style={{ width: `${Math.max(4, pct)}%` }}
        />
      </div>

      <ol className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        {ANALYSIS_STAGES.map((stage) => {
          const isError = tracker.errorStage === stage.id;
          const isDone = tracker.completedStages.includes(stage.id);
          const isActive = tracker.activeStage === stage.id && !isDone && !isError;

          return (
            <li key={stage.id} className="flex items-center gap-2 text-xs">
              {isError ? (
                <XCircle className="h-4 w-4 shrink-0 text-rose-600" />
              ) : isDone ? (
                <CheckCircle2 className="h-4 w-4 shrink-0 text-teal-600" />
              ) : isActive ? (
                <Loader2 className="h-4 w-4 shrink-0 animate-spin text-[#0891B2]" />
              ) : (
                <Circle className="h-4 w-4 shrink-0 text-slate-300" />
              )}
              <span
                className={
                  isError
                    ? 'font-semibold text-rose-700'
                    : isDone
                    ? 'font-medium text-slate-900'
                    : isActive
                    ? 'font-semibold text-cyan-800'
                    : 'text-slate-400'
                }
              >
                {stage.label}
              </span>
            </li>
          );
        })}
      </ol>

      {tracker.errorMessage && (
        <p className="mt-3 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-800">
          {tracker.errorMessage}
        </p>
      )}
    </div>
  );
}
