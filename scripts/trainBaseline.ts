import fs from 'fs';
import path from 'path';
import {
  extractMriFeatures,
  MRI_CLASSES,
  type MriClass,
  type BaselineModelWeights,
  softmax,
} from '../server/imaging.ts';

interface ManifestSample {
  id: string;
  split: 'train' | 'val';
  label: MriClass;
  isAbnormal: boolean;
  filename: string;
  repoPath: string;
  localPath: string;
  publicUrl: string | null;
  bytes: number;
  gitSha: string;
  sha256: string;
}

const manifestPath = path.resolve('server/data/datasetManifest.json');
const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
const samples: ManifestSample[] = manifest.samples;

const trainSamples = samples.filter((s) => s.split === 'train');
const valSamples = samples.filter((s) => s.split === 'val');

console.log(`Loading ${trainSamples.length} train & ${valSamples.length} val real Mars-Shot-X MRI images...`);

const trainData = trainSamples.map((s) => {
  const buf = fs.readFileSync(path.resolve(s.localPath));
  const feat = extractMriFeatures(buf);
  return { sample: s, labelIdx: MRI_CLASSES.indexOf(s.label), feat };
});

const valData = valSamples.map((s) => {
  const buf = fs.readFileSync(path.resolve(s.localPath));
  const feat = extractMriFeatures(buf);
  return { sample: s, labelIdx: MRI_CLASSES.indexOf(s.label), feat };
});

const D = trainData[0].feat.vector.length;
const C = MRI_CLASSES.length;

// Standardize features strictly using TRAIN statistics (zero leakage!)
const means = new Array(D).fill(0);
const stds = new Array(D).fill(0);
for (const d of trainData) {
  for (let i = 0; i < D; i++) means[i] += d.feat.vector[i];
}
for (let i = 0; i < D; i++) means[i] /= trainData.length;

for (const d of trainData) {
  for (let i = 0; i < D; i++) stds[i] += (d.feat.vector[i] - means[i]) ** 2;
}
for (let i = 0; i < D; i++) stds[i] = Math.sqrt(stds[i] / trainData.length + 1e-6);

const normalize = (v: number[]) => v.map((x, i) => Math.max(-5, Math.min(5, (x - means[i]) / stds[i])));

const Xtr = trainData.map((d) => normalize(d.feat.vector));
const Ytr = trainData.map((d) => d.labelIdx);
const Xva = valData.map((d) => normalize(d.feat.vector));
const Yva = valData.map((d) => d.labelIdx);

// Train regularized multinomial logistic regression (full-batch Adam / GD)
const W: number[][] = Array.from({ length: C }, () => new Array(D).fill(0));
const b: number[] = new Array(C).fill(0);

const EPOCHS = 180;
const LR = 0.09;
const L2 = 0.045;
const history: BaselineModelWeights['trainingHistory'] = [];

function evaluateSet(X: number[][], Y: number[]) {
  let loss = 0;
  let correct = 0;
  const probsAll: number[][] = [];
  for (let n = 0; n < X.length; n++) {
    const logits = Array.from({ length: C }, (_, c) => {
      let s = b[c];
      for (let i = 0; i < D; i++) s += W[c][i] * X[n][i];
      return s;
    });
    const p = softmax(logits);
    probsAll.push(p);
    loss += -Math.log(Math.max(1e-9, p[Y[n]]));
    let pred = 0;
    for (let c = 1; c < C; c++) if (p[c] > p[pred]) pred = c;
    if (pred === Y[n]) correct++;
  }
  return { loss: loss / X.length, acc: correct / X.length, probsAll };
}

for (let ep = 1; ep <= EPOCHS; ep++) {
  const gW: number[][] = Array.from({ length: C }, () => new Array(D).fill(0));
  const gb: number[] = new Array(C).fill(0);

  for (let n = 0; n < Xtr.length; n++) {
    const logits = Array.from({ length: C }, (_, c) => {
      let s = b[c];
      for (let i = 0; i < D; i++) s += W[c][i] * Xtr[n][i];
      return s;
    });
    const p = softmax(logits);
    for (let c = 0; c < C; c++) {
      const diff = p[c] - (c === Ytr[n] ? 1 : 0);
      gb[c] += diff;
      for (let i = 0; i < D; i++) gW[c][i] += diff * Xtr[n][i];
    }
  }

  for (let c = 0; c < C; c++) {
    b[c] -= LR * (gb[c] / Xtr.length);
    for (let i = 0; i < D; i++) {
      W[c][i] -= LR * (gW[c][i] / Xtr.length + L2 * W[c][i]);
    }
  }

  if (ep === 1 || ep % 10 === 0 || ep === EPOCHS) {
    const tr = evaluateSet(Xtr, Ytr);
    const va = evaluateSet(Xva, Yva);
    history.push({
      epoch: ep,
      trainLoss: Number(tr.loss.toFixed(4)),
      valLoss: Number(va.loss.toFixed(4)),
      trainAcc: Number(tr.acc.toFixed(4)),
      valAcc: Number(va.acc.toFixed(4)),
    });
  }
}

const modelWeights: BaselineModelWeights = {
  modelName: 'NeuroScan Baseline Descriptor Classifier (L2 Softmax)',
  version: '1.0',
  trainedAt: new Date().toISOString(),
  classes: [...MRI_CLASSES],
  featureCount: D,
  featureMeans: means.map((v) => Number(v.toFixed(6))),
  featureStds: stds.map((v) => Number(v.toFixed(6))),
  weights: W.map((row) => row.map((v) => Number(v.toFixed(6)))),
  biases: b.map((v) => Number(v.toFixed(6))),
  hyperparameters: {
    epochs: EPOCHS,
    learningRate: LR,
    l2Lambda: L2,
    trainSamples: Xtr.length,
    valSamples: Xva.length,
    featureSet: '60-dim radiological spatial, histogram, Sobel edge energy, and bilateral hemisphere asymmetry descriptors',
  },
  trainingHistory: history,
};

// Detailed evaluation on held-out validation split (60 genuine MRI images)
const valEval = evaluateSet(Xva, Yva);
const confMatrix: number[][] = Array.from({ length: C }, () => new Array(C).fill(0));
const predictions = valData.map((d, idx) => {
  const p = valEval.probsAll[idx];
  let predIdx = 0;
  for (let c = 1; c < C; c++) if (p[c] > p[predIdx]) predIdx = c;
  confMatrix[d.labelIdx][predIdx]++;
  const anomalyScore = 1 - p[2]; // 1 - P(notumor)
  return {
    id: d.sample.id,
    filename: d.sample.filename,
    publicUrl: d.sample.publicUrl,
    groundTruth: d.sample.label,
    predictedClass: MRI_CLASSES[predIdx],
    isCorrect: predIdx === d.labelIdx,
    isGroundTruthAbnormal: d.sample.label !== 'notumor',
    isFlaggedAbnormal: anomalyScore >= 0.5,
    anomalyScore: Number(anomalyScore.toFixed(4)),
    confidence: Number(p[predIdx].toFixed(4)),
    probabilities: {
      glioma: Number(p[0].toFixed(4)),
      meningioma: Number(p[1].toFixed(4)),
      notumor: Number(p[2].toFixed(4)),
      pituitary: Number(p[3].toFixed(4)),
    },
    stats: d.feat.stats,
    peakRegion: d.feat.peakRegion,
  };
});

// Binary Abnormal-vs-NoTumor ROC curve and AUC
function computeRoc(yTrue: number[], yScores: number[]) {
  const thresholds = Array.from({ length: 41 }, (_, i) => Number((i / 40).toFixed(3)));
  const points = thresholds.map((thr) => {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    for (let i = 0; i < yTrue.length; i++) {
      const pred = yScores[i] >= thr ? 1 : 0;
      if (yTrue[i] === 1 && pred === 1) tp++;
      else if (yTrue[i] === 0 && pred === 1) fp++;
      else if (yTrue[i] === 0 && pred === 0) tn++;
      else fn++;
    }
    const tpr = tp / Math.max(1, tp + fn);
    const fpr = fp / Math.max(1, fp + tn);
    return { threshold: thr, fpr: Number(fpr.toFixed(4)), tpr: Number(tpr.toFixed(4)) };
  });
  points.sort((a, b) => a.fpr - b.fpr || a.tpr - b.tpr);
  let auc = 0;
  for (let i = 1; i < points.length; i++) {
    auc += 0.5 * (points[i].fpr - points[i - 1].fpr) * (points[i].tpr + points[i - 1].tpr);
  }
  return { points, auc: Number(Math.max(0, Math.min(1, auc)).toFixed(4)) };
}

// Per-class Precision, Recall, Specificity, F1, OvR AUC
const perClassMetrics = MRI_CLASSES.map((cls, c) => {
  const tp = confMatrix[c][c];
  const fn = confMatrix[c].reduce((s, v) => s + v, 0) - tp;
  const fp = confMatrix.reduce((s, row) => s + row[c], 0) - tp;
  const tn = valData.length - tp - fn - fp;
  const precision = tp / Math.max(1, tp + fp);
  const recall = tp / Math.max(1, tp + fn);
  const specificity = tn / Math.max(1, tn + fp);
  const f1 = (2 * precision * recall) / Math.max(1e-9, precision + recall);
  const ovrRoc = computeRoc(
    Yva.map((y) => (y === c ? 1 : 0)),
    valEval.probsAll.map((p) => p[c])
  );
  return {
    className: cls,
    support: tp + fn,
    tp, fp, tn, fn,
    precision: Number(precision.toFixed(4)),
    recall: Number(recall.toFixed(4)),
    specificity: Number(specificity.toFixed(4)),
    f1: Number(f1.toFixed(4)),
    rocAuc: ovrRoc.auc,
  };
});

// Binary abnormal-vs-normal metrics (threshold = 0.5)
let bTP = 0, bFP = 0, bTN = 0, bFN = 0;
for (const pr of predictions) {
  if (pr.isGroundTruthAbnormal && pr.isFlaggedAbnormal) bTP++;
  else if (!pr.isGroundTruthAbnormal && pr.isFlaggedAbnormal) bFP++;
  else if (!pr.isGroundTruthAbnormal && !pr.isFlaggedAbnormal) bTN++;
  else bFN++;
}
const bPrec = bTP / Math.max(1, bTP + bFP);
const bRec = bTP / Math.max(1, bTP + bFN);
const bSpec = bTN / Math.max(1, bTN + bFP);
const bF1 = (2 * bPrec * bRec) / Math.max(1e-9, bPrec + bRec);
const bAcc = (bTP + bTN) / Math.max(1, predictions.length);
const binaryRoc = computeRoc(
  predictions.map((p) => (p.isGroundTruthAbnormal ? 1 : 0)),
  predictions.map((p) => p.anomalyScore)
);

const macroPrecision = perClassMetrics.reduce((s, m) => s + m.precision, 0) / C;
const macroRecall = perClassMetrics.reduce((s, m) => s + m.recall, 0) / C;
const macroSpecificity = perClassMetrics.reduce((s, m) => s + m.specificity, 0) / C;
const macroF1 = perClassMetrics.reduce((s, m) => s + m.f1, 0) / C;
const macroAuc = perClassMetrics.reduce((s, m) => s + m.rocAuc, 0) / C;

const evalReport = {
  generatedAt: new Date().toISOString(),
  modelName: modelWeights.modelName,
  dataset: manifest.repositoryUrl,
  splitIntegrity: {
    trainSamples: trainSamples.length,
    valSamples: valSamples.length,
    crossSplitSha256Overlap: manifest.cohortSummary.crossSplitSha256Overlap,
    note: 'Held-out validation images are strictly separated from training images by SHA-256 hash. Because the official dataset omits patient IDs, patient-level isolation cannot be mathematically guaranteed.',
  },
  multiclassMetrics: {
    accuracy: Number(valEval.acc.toFixed(4)),
    macroPrecision: Number(macroPrecision.toFixed(4)),
    macroRecall: Number(macroRecall.toFixed(4)),
    macroSpecificity: Number(macroSpecificity.toFixed(4)),
    macroF1: Number(macroF1.toFixed(4)),
    macroRocAuc: Number(macroAuc.toFixed(4)),
  },
  binaryAbnormalMetrics: {
    threshold: 0.5,
    accuracy: Number(bAcc.toFixed(4)),
    precision: Number(bPrec.toFixed(4)),
    recallSensitivity: Number(bRec.toFixed(4)),
    specificity: Number(bSpec.toFixed(4)),
    f1Score: Number(bF1.toFixed(4)),
    rocAuc: binaryRoc.auc,
    confusion: { tp: bTP, fp: bFP, tn: bTN, fn: bFN },
    rocCurve: binaryRoc.points,
  },
  perClassMetrics,
  confusionMatrix: {
    labels: [...MRI_CLASSES],
    matrix: confMatrix,
  },
  trainingHistory: history,
  falsePositives: predictions.filter((p) => !p.isGroundTruthAbnormal && p.isFlaggedAbnormal),
  falseNegatives: predictions.filter((p) => p.isGroundTruthAbnormal && !p.isFlaggedAbnormal),
  multiclassErrors: predictions.filter((p) => !p.isCorrect),
  predictions,
};

fs.mkdirSync(path.resolve('outputs'), { recursive: true });
fs.writeFileSync(path.resolve('outputs/baseline_model_weights.json'), JSON.stringify(modelWeights, null, 2));
fs.writeFileSync(path.resolve('outputs/evaluation_report.json'), JSON.stringify(evalReport, null, 2));

console.log('=== TRAINING COMPLETE (REAL MARS-SHOT-X-DATASET) ===');
console.log(`Final Train Acc: ${(history[history.length - 1].trainAcc * 100).toFixed(1)}% | Val Acc (4-class): ${(valEval.acc * 100).toFixed(1)}% | Macro F1: ${(macroF1 * 100).toFixed(1)}% | Macro AUC: ${macroAuc.toFixed(3)}`);
console.log(`Binary Abnormal Triage — Acc: ${(bAcc * 100).toFixed(1)}% | Sens: ${(bRec * 100).toFixed(1)}% | Spec: ${(bSpec * 100).toFixed(1)}% | ROC-AUC: ${binaryRoc.auc.toFixed(3)}`);
console.log(`Binary Confusion: TP=${bTP}, FP=${bFP}, TN=${bTN}, FN=${bFN}`);
console.log('4x4 Confusion Matrix (rows=true, cols=pred):', confMatrix);
