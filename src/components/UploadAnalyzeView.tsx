import { useRef, useState } from 'react';
import { Upload, Loader2, AlertCircle, CheckCircle2, Lock, Sparkles, ArrowRight } from 'lucide-react';
import { AnalysisStatusTracker } from './AnalysisStatusTracker';
import type { AnalysisTrackerState, BackendStatus, NavSection } from '../types';

interface UploadAnalyzeViewProps {
  tracker: AnalysisTrackerState;
  backendStatus: BackendStatus | null;
  onAnalyzeUpload: (fileName: string, dataUrl: string) => Promise<void>;
  onNavigate: (section: NavSection) => void;
}

export function UploadAnalyzeView({
  tracker,
  backendStatus,
  onAnalyzeUpload,
  onNavigate,
}: UploadAnalyzeViewProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [pending, setPending] = useState<{
    fileName: string;
    size: number;
    dataUrl: string;
    preprocessedUrl: string;
    width: number;
    height: number;
    validationNote?: string;
  } | null>(null);
  const [validating, setValidating] = useState(false);
  const [isDragging, setIsDragging] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleFileSelect(file: File | null | undefined) {
    if (!file) return;
    setError(null);
    setPending(null);

    const lower = file.name.toLowerCase();
    const isJpeg = lower.endsWith('.jpg') || lower.endsWith('.jpeg') || file.type === 'image/jpeg';
    if (!isJpeg) {
      setError('Unsupported format. Please upload a valid grayscale JPEG (.jpg/.jpeg) brain MRI scan.');
      return;
    }
    if (file.size > 8 * 1024 * 1024) {
      setError('File exceeds the 8 MB upload limit.');
      return;
    }

    setValidating(true);
    try {
      const dataUrl = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(String(reader.result));
        reader.onerror = () => reject(new Error('Failed to read selected file.'));
        reader.readAsDataURL(file);
      });

      // Server-side MRI validation rejects unrelated photos, selfies, documents, and corrupted files
      const res = await fetch('/api/validate-mri', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ fileName: file.name, imageBase64: dataUrl }),
      });
      const json = await res.json();
      if (!res.ok || !json.valid) {
        throw new Error(json.error || 'Image failed brain MRI validation.');
      }

      setPending({
        fileName: file.name,
        size: file.size,
        dataUrl,
        preprocessedUrl: json.preprocessedUrl,
        width: json.width,
        height: json.height,
        validationNote: typeof json.validationNote === 'string' ? json.validationNote : undefined,
      });
    } catch (err: unknown) {
      setPending(null);
      setError(err instanceof Error ? err.message : 'Unable to validate uploaded image.');
    } finally {
      setValidating(false);
    }
  }

  async function handleAnalyzeClick() {
    if (!pending) return;
    setIsAnalyzing(true);
    setError(null);
    try {
      await onAnalyzeUpload(pending.fileName, pending.dataUrl);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : 'Analysis failed. Please verify the file and try again.');
    } finally {
      setIsAnalyzing(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 border-b border-slate-200 pb-5 sm:flex-row sm:items-end sm:justify-between">
        <div>
          <p className="text-xs font-medium text-cyan-700">
            Active Engine: {backendStatus?.activeClassificationEngine || 'Local ML Model'} · Zero External Generative AI
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-slate-900">MRI Upload &amp; Analysis</h1>
          <p className="mt-1 max-w-2xl text-sm text-slate-600">
            Upload a grayscale brain MRI JPEG. Images are automatically validated to reject unrelated photos, selfies, and corrupted files before enabling <strong className="font-semibold text-slate-900">Analyze MRI</strong>.
          </p>
        </div>
        <button
          onClick={() => onNavigate('gallery')}
          className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-xs font-medium text-slate-800 hover:bg-slate-50 whitespace-nowrap shrink-0"
        >
          Sample MRI Gallery
          <ArrowRight className="h-3.5 w-3.5" />
        </button>
      </div>

      {/* Live 6-Stage Analysis Status Tracker */}
      <AnalysisStatusTracker tracker={tracker} />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 lg:items-start">
        {/* Drop Zone */}
        <div className="space-y-4 lg:col-span-6">
          <div
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(e) => {
              e.preventDefault();
              setIsDragging(false);
              void handleFileSelect(e.dataTransfer.files?.[0]);
            }}
            className={`flex min-h-[300px] flex-col items-center justify-center rounded-xl border border-dashed p-10 text-center transition-colors ${
              isDragging ? 'border-cyan-600 bg-cyan-50/50' : 'border-slate-300 bg-white'
            }`}
          >
            {validating ? (
              <Loader2 className="h-10 w-10 animate-spin text-[#0891B2]" />
            ) : (
              <Upload className="h-10 w-10 text-slate-400" />
            )}
            <p className="mt-4 text-sm font-semibold text-slate-900">
              {validating ? 'Validating brain MRI image…' : 'Drop a brain MRI JPEG image here'}
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Grayscale <span className="font-mono">.jpg / .jpeg</span> (max 8 MB) · Rejects color photos, selfies &amp; corrupted files
            </p>
            <input
              ref={inputRef}
              type="file"
              accept=".jpg,.jpeg,image/jpeg"
              className="hidden"
              onChange={(e) => void handleFileSelect(e.target.files?.[0])}
            />
            <button
              onClick={() => inputRef.current?.click()}
              disabled={validating}
              className="mt-5 rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-medium text-slate-800 transition-colors hover:bg-slate-50 disabled:opacity-50"
            >
              Upload MRI
            </button>
          </div>

          {error && (
            <div className="flex items-start gap-2.5 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-800">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
              <span>{error}</span>
            </div>
          )}

          <div className="flex items-start gap-2.5 rounded-xl border border-slate-200 bg-white p-4 text-xs text-slate-600">
            <Lock className="mt-0.5 h-4 w-4 shrink-0 text-slate-400" />
            <div>
              <span className="font-semibold text-slate-900">Private Server-Side Processing:</span> Uploaded scans are processed in memory with no patient identifiers stored, and any backend API key remains strictly server-side.
            </div>
          </div>
        </div>

        {/* Original vs Preprocessed Preview + Analyze MRI Button */}
        <div className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 lg:col-span-6">
          <div>
            <h2 className="text-base font-semibold text-slate-900">Original &amp; Preprocessed MRI</h2>
            <p className="mt-0.5 text-xs text-slate-500">
              {pending
                ? `${pending.fileName} · ${pending.width}×${pending.height} px · ${(pending.size / 1024).toFixed(1)} KB`
                : 'Analyze MRI enables after a valid brain MRI passes validation'}
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <div>
              <div className="mb-1 text-xs font-medium text-slate-600">Original MRI</div>
              <div className="flex aspect-square w-full items-center justify-center overflow-hidden rounded-lg border border-slate-200 bg-[#050A14]">
                {pending ? (
                  <img src={pending.dataUrl} alt={pending.fileName} className="h-full w-full object-contain" />
                ) : (
                  <span className="px-4 text-center text-[11px] text-slate-400">Original upload preview</span>
                )}
              </div>
            </div>
            <div>
              <div className="mb-1 text-xs font-medium text-slate-600">Preprocessed MRI</div>
              <div className="flex aspect-square w-full items-center justify-center overflow-hidden rounded-lg border border-slate-200 bg-[#050A14]">
                {pending ? (
                  <img
                    src={pending.preprocessedUrl}
                    alt="Normalized grayscale preprocessed MRI"
                    className="h-full w-full object-contain"
                    style={{ imageRendering: 'auto' }}
                  />
                ) : (
                  <span className="px-4 text-center text-[11px] text-slate-400">Normalized grayscale preview</span>
                )}
              </div>
            </div>
          </div>

          {pending && !error && (
            <div className="space-y-1.5">
              <div className="flex items-center gap-2 text-xs text-teal-700">
                <CheckCircle2 className="h-4 w-4 shrink-0" />
                <span>MRI validation passed. Ready for analysis.</span>
              </div>
              {pending.validationNote && (
                <p className="text-[11px] leading-relaxed text-slate-500">
                  {pending.validationNote}
                </p>
              )}
            </div>
          )}

          <button
            onClick={() => void handleAnalyzeClick()}
            disabled={!pending || isAnalyzing || validating}
            className="flex w-full items-center justify-center gap-2 rounded-lg bg-[#0891B2] px-5 py-3 text-sm font-semibold text-white transition-colors hover:bg-[#0E7490] disabled:cursor-not-allowed disabled:bg-slate-200 disabled:text-slate-500"
          >
            {isAnalyzing ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Analyzing MRI…
              </>
            ) : (
              <>
                <Sparkles className="h-4 w-4" />
                Analyze MRI
              </>
            )}
          </button>
        </div>
      </div>
    </div>
  );
}
