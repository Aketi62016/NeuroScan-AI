export type MriClass = 'glioma' | 'meningioma' | 'notumor' | 'pituitary';

export interface ClassStat {
  count: number;
  minBytes: number;
  maxBytes: number;
  avgBytes: number;
  totalMB: number;
  prefixes: Record<string, number>;
}

export interface DatasetManifest {
  repositoryUrl: string;
  inspectedAt: string;
  totalRepositoryImages: number;
  totalDirectories: number;
  fileFormats: Record<string, number>;
  hasOfficialTestSplit: boolean;
  hasPatientIds: boolean;
  hasSegmentationMasks: boolean;
  hasReadme: boolean;
  duplicateGitBlobShasInFullRepo: number;
  classDistribution: Record<MriClass, ClassStat>;
  classes: MriClass[];
  cohortSummary: {
    totalDownloaded: number;
    trainCount: number;
    valCount: number;
    crossSplitSha256Overlap: number;
    perClassTrain: Record<MriClass, number>;
    perClassVal: Record<MriClass, number>;
  };
  limitations: string[];
}

export interface PreprocessingStats {
  originalWidth: number;
  originalHeight: number;
  aspectRatio: number;
  isGrayscale: boolean;
  foregroundRatio: number;
  meanIntensity: number;
  stdIntensity: number;
  entropy: number;
  asymmetryScore: number;
  focalHyperintensityRatio: number;
  edgeEnergyMean: number;
  tensorShape: string;
  histogram: number[];
}

export interface ActivationRegion {
  x: number;
  y: number;
  radius: number;
  intensity: number;
  quadrant: string;
}

export interface BaselinePrediction {
  predictedClass: MriClass;
  probabilities: Record<MriClass, number>;
  confidence: number;
  anomalyScore: number;
  isFlaggedAbnormal: boolean;
  isUncertain?: boolean;
  uncertaintyReason?: string | null;
}

export interface VisionAssessment {
  modelUsed: string;
  assessedAt: string;
  disclaimer: string;
  result: {
    predictedClass: MriClass;
    isSuspicious: boolean;
    confidence: number;
    observedPlane: string;
    visualObservations: string;
    regionHint: {
      x: number;
      y: number;
      label: string;
    };
    uncertaintyNote: string;
  };
}

export interface StudySlice {
  sliceIndex: number;
  sampleId: string;
  filename: string;
  repoPath: string | null;
  publicUrl: string;
  preprocessedUrl?: string;
  bytes: number;
  sha256: string;
  groundTruthLabel: MriClass | null;
  isGroundTruthAbnormal: boolean | null;
  preprocessing: PreprocessingStats;
  heatmapGrid: number[][];
  peakRegion: ActivationRegion;
  baselinePrediction: BaselinePrediction;
}

export interface StudyStack {
  id: string;
  name: string;
  description: string;
  isSyntheticStack: boolean;
  isUserUpload?: boolean;
  sliceCount: number;
  slices: StudySlice[];
}

export interface ValidationCatalogItem {
  sampleId: string;
  filename: string;
  repoPath: string;
  publicUrl: string;
  bytes: number;
  sha256: string;
  groundTruthLabel: MriClass;
  isGroundTruthAbnormal: boolean;
  predictedClass: MriClass;
  anomalyScore: number;
  confidence: number;
  isFlaggedAbnormal: boolean;
  isCorrect: boolean;
  asymmetryScore: number;
}

export interface GeneratedSummary {
  modelUsed: string;
  generatedAt: string;
  summary: {
    overallAssessment: string;
    slicesAnalysed: number;
    suspiciousCount: number;
    topSuspiciousSliceNumbers: number[];
    keyFindings: string[];
    highlightedRegionsNote: string;
    uncertaintyAndLimitations: string;
    narrativeSummary: string;
  };
}

export interface JudgeEvaluationRecord {
  id: string;
  studyId: string;
  studyLabel: string;
  evaluatorType: 'llm-as-a-judge' | 'deterministic-fallback';
  modelUsed: string;
  evaluatedAt: string;
  summaryText: string;
  scores: {
    factualConsistency: number;
    clinicalRelevance: number;
    clarityReadability: number;
    completeness: number;
    hallucinationSafety: number;
    groundTruthAlignment: number;
  };
  overallScore: number;
  verdict: string;
  hallucinationFlags: string[];
  strengths: string[];
  improvements: string[];
  criterionRationales: Record<string, string>;
  disclaimer: string;
}

export interface ReviewRecord {
  id: string;
  studyId: string;
  studyLabel: string;
  reviewerName: string;
  finalDecision:
    | 'Agree — Abnormal Findings Present'
    | 'Agree — No Abnormalities Detected'
    | 'Disagree — Override AI Assessment'
    | 'Inconclusive — Request Additional Imaging';
  status: 'in_review' | 'completed';
  sliceDecisions: Record<string, { action: 'accepted' | 'rejected' | 'pending'; note?: string }>;
  clinicalNotes: string;
  updatedAt: string;
  completedAt?: string;
}

export interface EvaluationPredictionItem {
  id: string;
  filename: string;
  publicUrl: string;
  groundTruth: MriClass;
  predictedClass: MriClass;
  isCorrect: boolean;
  isGroundTruthAbnormal: boolean;
  isFlaggedAbnormal: boolean;
  anomalyScore: number;
  confidence: number;
  probabilities: Record<MriClass, number>;
  stats: PreprocessingStats;
  peakRegion: ActivationRegion;
}

export interface EvaluationReport {
  generatedAt: string;
  modelName: string;
  dataset: string;
  splitIntegrity: {
    trainSamples: number;
    valSamples: number;
    crossSplitSha256Overlap: number;
    note: string;
  };
  multiclassMetrics: {
    accuracy: number;
    macroPrecision: number;
    macroRecall: number;
    macroSpecificity: number;
    macroF1: number;
    macroRocAuc: number;
  };
  binaryAbnormalMetrics: {
    threshold: number;
    accuracy: number;
    precision: number;
    recallSensitivity: number;
    specificity: number;
    f1Score: number;
    rocAuc: number;
    confusion: { tp: number; fp: number; tn: number; fn: number };
    rocCurve: Array<{ threshold: number; fpr: number; tpr: number }>;
  };
  perClassMetrics: Array<{
    className: MriClass;
    support: number;
    tp: number;
    fp: number;
    tn: number;
    fn: number;
    precision: number;
    recall: number;
    specificity: number;
    f1: number;
    rocAuc: number;
  }>;
  confusionMatrix: {
    labels: MriClass[];
    matrix: number[][];
  };
  trainingHistory: Array<{
    epoch: number;
    trainLoss: number;
    valLoss: number;
    trainAcc: number;
    valAcc: number;
  }>;
  falsePositives: EvaluationPredictionItem[];
  falseNegatives: EvaluationPredictionItem[];
  multiclassErrors: EvaluationPredictionItem[];
  predictions: EvaluationPredictionItem[];
}

export interface ModelMeta {
  modelName: string;
  version: string;
  trainedAt: string;
  featureCount: number;
  hyperparameters: {
    epochs: number;
    learningRate: number;
    l2Lambda: number;
    trainSamples: number;
    valSamples: number;
    featureSet: string;
  };
}

export type NavSection =
  | 'overview'
  | 'upload'
  | 'gallery'
  | 'findings'
  | 'performance'
  | 'report'
  | 'limitations';

export type AnalysisStageId =
  | 'upload'
  | 'validation'
  | 'preprocessing'
  | 'classification'
  | 'visualization'
  | 'completed';

export interface AnalysisTrackerState {
  activeStage: AnalysisStageId | null;
  completedStages: AnalysisStageId[];
  errorStage: AnalysisStageId | null;
  errorMessage: string | null;
}

export interface BackendStatus {
  fastApiReachable: boolean;
  fastApiError: string | null;
  proxyApiKeyConfigured: boolean;
  fastApiKeyConfigured: boolean;
  cnnWeightsPresent: boolean;
  cnnReady: boolean;
  baselineLocalReady: boolean;
  activeClassificationEngine: string;
}

export interface SingleAnalysisResponse {
  analyzedAt: string;
  engineType?: 'cnn-gradcam' | 'baseline-local';
  modelName?: string;
  slice: StudySlice & { isUserUpload?: boolean };
  explainability: {
    method: string;
    isGradCam?: boolean;
    note: string;
  };
  study: StudyStack;
}

export const CLASS_DISPLAY_NAME: Record<MriClass, string> = {
  glioma: 'Glioma',
  meningioma: 'Meningioma',
  notumor: 'No Tumor',
  pituitary: 'Pituitary',
};
