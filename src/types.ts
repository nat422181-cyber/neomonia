export interface RocPoint {
  fpr: number;
  tpr: number;
  threshold: number;
}

export interface EvaluationMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  specificity: number;
  f1Score: number;
  auroc: number;
  confusionMatrix: {
    tp: number;
    fp: number;
    tn: number;
    fn: number;
  };
  rocCurve: RocPoint[];
  trainCounts: {
    normal: number;
    pneumonia: number;
    total: number;
  };
  testCounts: {
    normal: number;
    pneumonia: number;
    total: number;
  };
  seed: number;
  baseModel: string;
}

export interface PredictionResponse {
  predictedClass: 'Normal' | 'Pneumonia';
  confidence: number;
  probabilities: {
    normal: number;
    pneumonia: number;
  };
  uncertain: boolean;
  summary: string;
  heatmap: {
    width: number;
    height: number;
    values: number[];
  };
  imageInfo?: {
    width: number;
    height: number;
    format: 'jpeg' | 'png';
  };
}
