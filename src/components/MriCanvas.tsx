import { useEffect, useRef, useState } from 'react';
import type { ActivationRegion } from '../types';

interface MriCanvasProps {
  src: string;
  alt: string;
  heatmapGrid?: number[][];
  showHeatmap: boolean;
  opacity?: number;
  zoom?: number;
  peakRegion?: ActivationRegion;
  visionHint?: { x: number; y: number; label: string } | null;
  showCrosshair?: boolean;
  sizeClass?: string;
}

/** Smooth scientific thermal colormap (deep blue -> cyan -> yellow -> crimson) */
function jetColor(v: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, v));
  const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 3)));
  const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 2)));
  const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 1)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

export function MriCanvas({
  src,
  alt,
  heatmapGrid,
  showHeatmap,
  opacity = 0.52,
  zoom = 1,
  peakRegion,
  visionHint,
  showCrosshair = true,
  sizeClass = 'aspect-square w-full',
}: MriCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [imgError, setImgError] = useState(false);

  useEffect(() => {
    setImgError(false);
    const canvas = canvasRef.current;
    if (!canvas || !showHeatmap || !heatmapGrid || heatmapGrid.length === 0) return;

    const rows = heatmapGrid.length;
    const cols = heatmapGrid[0].length;
    const outW = 192;
    const outH = 192;
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const imgData = ctx.createImageData(outW, outH);
    const d = imgData.data;

    for (let y = 0; y < outH; y++) {
      const gy = ((y + 0.5) / outH) * rows - 0.5;
      const y0 = Math.max(0, Math.min(rows - 1, Math.floor(gy)));
      const y1 = Math.max(0, Math.min(rows - 1, y0 + 1));
      const fy = Math.max(0, gy - y0);
      for (let x = 0; x < outW; x++) {
        const gx = ((x + 0.5) / outW) * cols - 0.5;
        const x0 = Math.max(0, Math.min(cols - 1, Math.floor(gx)));
        const x1 = Math.max(0, Math.min(cols - 1, x0 + 1));
        const fx = Math.max(0, gx - x0);

        const v00 = heatmapGrid[y0][x0];
        const v10 = heatmapGrid[y0][x1];
        const v01 = heatmapGrid[y1][x0];
        const v11 = heatmapGrid[y1][x1];
        const val = (v00 * (1 - fx) + v10 * fx) * (1 - fy) + (v01 * (1 - fx) + v11 * fx) * fy;

        const idx = (y * outW + x) * 4;
        if (val < 0.22) {
          d[idx + 3] = 0;
        } else {
          const [r, g, b] = jetColor((val - 0.15) / 0.85);
          d[idx] = r;
          d[idx + 1] = g;
          d[idx + 2] = b;
          const alphaScale = Math.min(1, (val - 0.22) / 0.55);
          d[idx + 3] = Math.round(alphaScale * opacity * 255);
        }
      }
    }
    ctx.putImageData(imgData, 0, 0);
  }, [heatmapGrid, showHeatmap, opacity]);

  return (
    <div className={`relative overflow-hidden rounded-lg bg-[#050A14] border border-slate-800 ${sizeClass}`}>
      <div
        className="relative h-full w-full transition-transform duration-150 ease-out"
        style={{ transform: `scale(${zoom})`, transformOrigin: 'center center' }}
      >
        {!imgError ? (
          <img
            src={src}
            alt={alt}
            referrerPolicy="no-referrer"
            onError={() => setImgError(true)}
            className="h-full w-full object-contain select-none"
          />
        ) : (
          <div className="flex h-full w-full flex-col items-center justify-center bg-slate-900 p-4 text-center text-xs text-slate-400">
            <span>MRI preview unavailable</span>
            <span className="mt-1 font-mono text-[11px] text-slate-500">{alt}</span>
          </div>
        )}

        {showHeatmap && heatmapGrid && (
          <canvas
            ref={canvasRef}
            className="pointer-events-none absolute inset-0 h-full w-full object-contain"
            style={{ mixBlendMode: 'screen' }}
          />
        )}

        {showHeatmap && showCrosshair && peakRegion && (
          <div
            className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
            style={{ left: `${peakRegion.x * 100}%`, top: `${peakRegion.y * 100}%` }}
          >
            <div className="h-9 w-9 rounded-full border border-cyan-300/90" />
            <div className="absolute left-1/2 top-1/2 h-1.5 w-1.5 -translate-x-1/2 -translate-y-1/2 rounded-full bg-cyan-300" />
          </div>
        )}

        {visionHint && (
          <div
            className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2"
            style={{ left: `${visionHint.x * 100}%`, top: `${visionHint.y * 100}%` }}
          >
            <div className="h-11 w-11 rounded border border-dashed border-amber-300/90" />
          </div>
        )}
      </div>

      {/* Subtle radiological L/R orientation note */}
      <div className="pointer-events-none absolute bottom-2 left-2.5 right-2.5 flex items-center justify-between font-mono text-[10px] tracking-wider text-slate-400/80">
        <span>R</span>
        <span>2D Slice</span>
        <span>L</span>
      </div>
    </div>
  );
}
