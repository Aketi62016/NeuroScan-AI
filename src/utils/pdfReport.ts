import { jsPDF } from 'jspdf';
import {
  CLASS_DISPLAY_NAME,
  type GeneratedSummary,
  type MriClass,
  type StudySlice,
} from '../types';

function jetColor(v: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, v));
  const r = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 3)));
  const g = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 2)));
  const b = Math.max(0, Math.min(1, 1.5 - Math.abs(4 * t - 1)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

async function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = () => reject(new Error('Could not load MRI image for PDF export.'));
    img.src = src;
  });
}

export async function renderMriSnapshotPng(
  src: string,
  heatmapGrid?: number[][],
  withHeatmap = false,
  opacity = 0.55
): Promise<string> {
  const size = 320;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('Canvas unavailable for PDF rendering.');

  ctx.fillStyle = '#050A14';
  ctx.fillRect(0, 0, size, size);

  const img = await loadImage(src);
  const scale = Math.min(size / img.width, size / img.height);
  const dw = img.width * scale;
  const dh = img.height * scale;
  const dx = (size - dw) / 2;
  const dy = (size - dh) / 2;
  ctx.drawImage(img, dx, dy, dw, dh);

  if (withHeatmap && heatmapGrid && heatmapGrid.length > 0) {
    const hCanvas = document.createElement('canvas');
    hCanvas.width = size;
    hCanvas.height = size;
    const hCtx = hCanvas.getContext('2d');
    if (hCtx) {
      const rows = heatmapGrid.length;
      const cols = heatmapGrid[0].length;
      const imgData = hCtx.createImageData(size, size);
      const d = imgData.data;
      for (let y = 0; y < size; y++) {
        const gy = ((y + 0.5) / size) * rows - 0.5;
        const y0 = Math.max(0, Math.min(rows - 1, Math.floor(gy)));
        const y1 = Math.max(0, Math.min(rows - 1, y0 + 1));
        const fy = Math.max(0, gy - y0);
        for (let x = 0; x < size; x++) {
          const gx = ((x + 0.5) / size) * cols - 0.5;
          const x0 = Math.max(0, Math.min(cols - 1, Math.floor(gx)));
          const x1 = Math.max(0, Math.min(cols - 1, x0 + 1));
          const fx = Math.max(0, gx - x0);
          const v =
            (heatmapGrid[y0][x0] * (1 - fx) + heatmapGrid[y0][x1] * fx) * (1 - fy) +
            (heatmapGrid[y1][x0] * (1 - fx) + heatmapGrid[y1][x1] * fx) * fy;
          const idx = (y * size + x) * 4;
          if (v >= 0.22) {
            const [r, g, b] = jetColor((v - 0.15) / 0.85);
            d[idx] = r;
            d[idx + 1] = g;
            d[idx + 2] = b;
            d[idx + 3] = Math.round(Math.min(1, (v - 0.22) / 0.55) * opacity * 255);
          }
        }
      }
      hCtx.putImageData(imgData, 0, 0);
      ctx.save();
      ctx.globalCompositeOperation = 'screen';
      ctx.drawImage(hCanvas, dx, dy, dw, dh);
      ctx.restore();
    }
  }

  return canvas.toDataURL('image/png');
}

export interface PdfReportParams {
  slice: StudySlice;
  analyzedAt: string;
  heatmapOpacity: number;
  explainabilityLabel?: string;
  summary?: GeneratedSummary | null;
  reviewerName?: string;
  reviewerDecision?: string;
  clinicalNotes?: string;
}

export async function generateAndDownloadPdfReport(params: PdfReportParams): Promise<string> {
  const {
    slice,
    analyzedAt,
    heatmapOpacity,
    explainabilityLabel = 'Explainable AI Heatmap',
    summary,
    reviewerName,
    reviewerDecision,
    clinicalNotes,
  } = params;

  const doc = new jsPDF({ unit: 'pt', format: 'a4' });
  const pageW = doc.internal.pageSize.getWidth();
  const pageH = doc.internal.pageSize.getHeight();
  const margin = 42;
  const contentW = pageW - margin * 2;
  let y = 0;

  const ensureSpace = (needed: number) => {
    if (y + needed > pageH - 54) {
      doc.addPage();
      y = 48;
    }
  };

  // Header Banner
  doc.setFillColor(11, 22, 40);
  doc.rect(0, 0, pageW, 78, 'F');
  doc.setTextColor(255, 255, 255);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(20);
  doc.text('NeuroScan AI', margin, 36);
  doc.setTextColor(34, 211, 238);
  doc.setFontSize(10);
  doc.setFont('helvetica', 'normal');
  doc.text('Brain MRI Classification Report — Educational & Research Prototype', margin, 54);

  const dateStr = new Date(analyzedAt).toLocaleString();
  doc.setTextColor(203, 213, 225);
  doc.setFontSize(8.5);
  doc.text(`Analysis Date: ${dateStr}`, pageW - margin, 36, { align: 'right' });
  doc.text('Not for Medical Diagnosis', pageW - margin, 52, { align: 'right' });

  y = 102;

  // Scan metadata
  doc.setDrawColor(226, 232, 240);
  doc.setFillColor(248, 250, 252);
  doc.roundedRect(margin, y, contentW, 44, 4, 4, 'FD');
  doc.setTextColor(71, 85, 105);
  doc.setFontSize(8);
  doc.text('FILE NAME', margin + 12, y + 16);
  doc.text('IMAGE DIMENSIONS', margin + 215, y + 16);
  doc.text('SHA-256 PREFIX', margin + 335, y + 16);
  doc.text('PRIVACY', margin + 435, y + 16);

  doc.setTextColor(15, 23, 42);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(9);
  const shortName = slice.filename.length > 30 ? `${slice.filename.slice(0, 27)}…` : slice.filename;
  doc.text(shortName, margin + 12, y + 32);
  doc.text(`${slice.preprocessing.originalWidth} × ${slice.preprocessing.originalHeight} px`, margin + 215, y + 32);
  doc.text(slice.sha256.slice(0, 12), margin + 335, y + 32);
  doc.text('No PII Stored', margin + 435, y + 32);

  y += 66;

  // 1. Predicted Class & Model Confidence
  const pred = slice.baselinePrediction;
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(12);
  doc.setTextColor(15, 23, 42);
  doc.text('1. Predicted Class & Model Confidence Scores', margin, y);
  y += 14;

  const isFlagged = pred.isFlaggedAbnormal;
  doc.setFillColor(isFlagged ? 255 : 240, isFlagged ? 251 : 253, isFlagged ? 235 : 250);
  doc.setDrawColor(isFlagged ? 245 : 20, isFlagged ? 158 : 184, isFlagged ? 11 : 166);
  doc.roundedRect(margin, y, contentW, 46, 4, 4, 'FD');

  doc.setFont('helvetica', 'bold');
  doc.setFontSize(13);
  doc.setTextColor(isFlagged ? 180 : 15, isFlagged ? 83 : 118, isFlagged ? 9 : 110);
  doc.text(`Predicted Class: ${CLASS_DISPLAY_NAME[pred.predictedClass]}`, margin + 14, y + 21);

  doc.setFont('helvetica', 'normal');
  doc.setFontSize(9);
  doc.setTextColor(51, 65, 85);
  doc.text(
    `Top Model Confidence: ${(pred.confidence * 100).toFixed(1)}%   |   Abnormality Score: ${(pred.anomalyScore * 100).toFixed(1)}%   |   Screening Flag: ${isFlagged ? 'Potentially Abnormal' : 'Not Flagged'}`,
    margin + 14,
    y + 37
  );

  y += 62;

  const classes: MriClass[] = ['glioma', 'meningioma', 'pituitary', 'notumor'];
  for (const cls of classes) {
    const prob = pred.probabilities[cls];
    const barX = margin + 96;
    const barW = contentW - 146;
    doc.setFont('helvetica', cls === pred.predictedClass ? 'bold' : 'normal');
    doc.setFontSize(9);
    doc.setTextColor(30, 41, 59);
    doc.text(CLASS_DISPLAY_NAME[cls], margin + 4, y + 8);
    doc.setFillColor(226, 232, 240);
    doc.roundedRect(barX, y + 1, barW, 8, 2, 2, 'F');
    doc.setFillColor(cls === pred.predictedClass ? 8 : 148, cls === pred.predictedClass ? 145 : 163, cls === pred.predictedClass ? 178 : 184);
    doc.roundedRect(barX, y + 1, Math.max(2, barW * prob), 8, 2, 2, 'F');
    doc.setFont('helvetica', 'normal');
    doc.text(`${(prob * 100).toFixed(1)}%`, pageW - margin - 4, y + 8, { align: 'right' });
    y += 16;
  }

  doc.setFontSize(7.5);
  doc.setTextColor(100, 116, 139);
  doc.text('Scores reflect model confidence only — NOT the probability of a medical diagnosis.', margin, y + 4);
  y += 16;
  if (pred.isUncertain) {
    doc.setTextColor(180, 83, 9);
    doc.setFont('helvetica', 'bold');
    const warnLines = doc.splitTextToSize(
      `UNCERTAIN PREDICTION WARNING: ${pred.uncertaintyReason || 'Low model confidence or narrow class margin.'}`,
      contentW
    );
    doc.text(warnLines, margin, y + 2);
    doc.setFont('helvetica', 'normal');
    y += warnLines.length * 10 + 6;
  }
  y += 10;

  // 2. Original MRI & Heatmap
  ensureSpace(230);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(12);
  doc.setTextColor(15, 23, 42);
  doc.text('2. Original MRI & Explainable Heatmap', margin, y);
  y += 12;

  const [origPng, heatPng] = await Promise.all([
    renderMriSnapshotPng(slice.publicUrl, slice.heatmapGrid, false, heatmapOpacity),
    renderMriSnapshotPng(slice.publicUrl, slice.heatmapGrid, true, heatmapOpacity),
  ]);

  const imgBox = 185;
  const gap = 24;
  const leftX = margin + (contentW - imgBox * 2 - gap) / 2;
  doc.addImage(origPng, 'PNG', leftX, y, imgBox, imgBox);
  doc.addImage(heatPng, 'PNG', leftX + imgBox + gap, y, imgBox, imgBox);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(8.5);
  doc.setTextColor(71, 85, 105);
  doc.text('Original MRI Slice', leftX + imgBox / 2, y + imgBox + 12, { align: 'center' });
  doc.text(
    `${explainabilityLabel} (${Math.round(heatmapOpacity * 100)}%)`,
    leftX + imgBox + gap + imgBox / 2,
    y + imgBox + 12,
    { align: 'center' }
  );
  y += imgBox + 26;

  doc.setFontSize(8);
  doc.setTextColor(100, 116, 139);
  const heatNote = 'The heatmap highlights image regions influencing the model prediction. It is NOT a confirmed tumor boundary.';
  const heatLines = doc.splitTextToSize(heatNote, contentW);
  doc.text(heatLines, margin, y);
  y += heatLines.length * 10 + 14;

  // 3. Summary (optional)
  if (summary) {
    ensureSpace(80);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(12);
    doc.setTextColor(15, 23, 42);
    doc.text('3. Structured Findings Summary', margin, y);
    y += 14;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.8);
    doc.setTextColor(30, 41, 59);
    const sLines = doc.splitTextToSize(summary.summary.narrativeSummary, contentW);
    ensureSpace(sLines.length * 11 + 10);
    doc.text(sLines, margin, y);
    y += sLines.length * 11 + 14;
  }

  // 4. Reviewer notes (optional)
  if (reviewerName || reviewerDecision || clinicalNotes) {
    ensureSpace(85);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(12);
    doc.setTextColor(15, 23, 42);
    doc.text('4. Reviewer Notes & Sign-Off', margin, y);
    y += 14;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(9);
    doc.setTextColor(30, 41, 59);
    if (reviewerName) {
      doc.text(`Reviewer: ${reviewerName}`, margin, y);
      y += 13;
    }
    if (reviewerDecision) {
      doc.text(`Decision: ${reviewerDecision}`, margin, y);
      y += 13;
    }
    if (clinicalNotes) {
      const nLines = doc.splitTextToSize(`Notes: ${clinicalNotes}`, contentW);
      doc.text(nLines, margin, y);
      y += nLines.length * 11 + 10;
    }
  }

  // 5. Model Limitations & Mandatory Educational Disclaimer
  ensureSpace(78);
  doc.setFillColor(254, 242, 242);
  doc.setDrawColor(252, 165, 165);
  const discText =
    'MODEL LIMITATIONS & DISCLAIMER: This report is generated by NeuroScan AI for educational and research purposes only — it is NOT a medical diagnosis. Trained on the Mars-Shot-X-Dataset (5,712 2D JPEG slices without patient IDs or an official test split). Single 2D slices cannot replace complete volumetric clinical review. False positives and false negatives can occur. Consult a qualified medical professional for clinical decisions.';
  const dLines = doc.splitTextToSize(discText, contentW - 20);
  const dH = dLines.length * 10.5 + 18;
  doc.roundedRect(margin, y, contentW, dH, 4, 4, 'FD');
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(7.8);
  doc.setTextColor(127, 29, 29);
  doc.text(dLines, margin + 10, y + 14);

  const totalPages = doc.getNumberOfPages();
  for (let p = 1; p <= totalPages; p++) {
    doc.setPage(p);
    doc.setFontSize(7.5);
    doc.setTextColor(148, 163, 184);
    doc.text(
      `NeuroScan AI · Educational & Research Prototype · Page ${p} of ${totalPages}`,
      pageW / 2,
      pageH - 22,
      { align: 'center' }
    );
  }

  const safeBase = slice.filename.replace(/[^a-zA-Z0-9_-]+/g, '_').replace(/_jpg$/i, '');
  const stamp = new Date(analyzedAt).toISOString().slice(0, 10);
  const outName = `NeuroScan_AI_Report_${safeBase}_${stamp}.pdf`;
  doc.save(outName);
  return outName;
}
