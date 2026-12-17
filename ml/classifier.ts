export interface TrainedLinearModel {
  version: number;
  baseModel: string;
  seed: number;
  classes: ['Normal', 'Pneumonia'];
  featureDim: number;
  l2Lambda: number;
  featureMean: number[];
  featureStd: number[];
  weights: number[];
  bias: number;
  trainCounts: {
    normal: number;
    pneumonia: number;
    total: number;
  };
  trainedAt: string;
}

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

export interface PredictionResult {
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
}

export function createSeededRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function seededShuffle<T>(items: T[], seed: number): T[] {
  const rng = createSeededRng(seed);
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy;
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const ez = Math.exp(-z);
    return 1 / (1 + ez);
  }
  const ez = Math.exp(z);
  return ez / (1 + ez);
}

export function trainLogisticRegression(
  embeddings: Float32Array[],
  labels: (0 | 1)[],
  options: {
    seed: number;
    l2Lambda?: number;
    learningRate?: number;
    iterations?: number;
  }
): TrainedLinearModel {
  const n = embeddings.length;
  if (n === 0) throw new Error('Cannot train on zero samples.');
  const dim = embeddings[0].length;
  const l2Lambda = options.l2Lambda ?? 1.0;
  const lr = options.learningRate ?? 0.08;
  const iterations = options.iterations ?? 600;

  // Compute feature mean and std on training set only
  const mean = new Array<number>(dim).fill(0);
  for (let i = 0; i < n; i++) {
    const x = embeddings[i];
    for (let j = 0; j < dim; j++) {
      mean[j] += x[j];
    }
  }
  for (let j = 0; j < dim; j++) {
    mean[j] /= n;
  }

  const std = new Array<number>(dim).fill(0);
  for (let i = 0; i < n; i++) {
    const x = embeddings[i];
    for (let j = 0; j < dim; j++) {
      const diff = x[j] - mean[j];
      std[j] += diff * diff;
    }
  }
  for (let j = 0; j < dim; j++) {
    std[j] = Math.sqrt(std[j] / n);
    if (std[j] < 1e-6) std[j] = 1.0;
  }

  // Standardize matrix
  const X: Float64Array[] = new Array(n);
  for (let i = 0; i < n; i++) {
    const row = new Float64Array(dim);
    const src = embeddings[i];
    for (let j = 0; j < dim; j++) {
      row[j] = (src[j] - mean[j]) / std[j];
    }
    X[i] = row;
  }

  // Deterministic zero-initialization (convex objective -> unique global minimum)
  const w = new Float64Array(dim);
  let b = 0;

  // Nesterov-accelerated full-batch gradient descent
  const vW = new Float64Array(dim);
  let vB = 0;
  const momentum = 0.9;

  for (let iter = 0; iter < iterations; iter++) {
    const gradW = new Float64Array(dim);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      const row = X[i];
      let z = b;
      for (let j = 0; j < dim; j++) {
        z += (w[j] + momentum * vW[j]) * row[j];
      }
      z += momentum * vB;
      const p = sigmoid(z);
      const err = p - labels[i];
      gradB += err;
      for (let j = 0; j < dim; j++) {
        gradW[j] += err * row[j];
      }
    }

    const invN = 1 / n;
    gradB *= invN;
    vB = momentum * vB - lr * gradB;
    b += vB;

    for (let j = 0; j < dim; j++) {
      const g = gradW[j] * invN + (l2Lambda * invN) * (w[j] + momentum * vW[j]);
      vW[j] = momentum * vW[j] - lr * g;
      w[j] += vW[j];
    }
  }

  const normalCount = labels.filter((y) => y === 0).length;
  const pneumoniaCount = labels.filter((y) => y === 1).length;

  return {
    version: 1,
    baseModel: 'MobileNetV2 (alpha=1.0, ImageNet pretrained)',
    seed: options.seed,
    classes: ['Normal', 'Pneumonia'],
    featureDim: dim,
    l2Lambda,
    featureMean: mean,
    featureStd: std,
    weights: Array.from(w),
    bias: b,
    trainCounts: {
      normal: normalCount,
      pneumonia: pneumoniaCount,
      total: labels.length,
    },
    trainedAt: new Date().toISOString(),
  };
}

export function predictProbability(
  model: TrainedLinearModel,
  embedding: Float32Array
): number {
  let z = model.bias;
  for (let j = 0; j < model.featureDim; j++) {
    const normVal = (embedding[j] - model.featureMean[j]) / model.featureStd[j];
    z += model.weights[j] * normVal;
  }
  return sigmoid(z);
}

/**
 * Computes exact Class Activation Map (CAM) over the 7x7 spatial MobileNetV2 feature map,
 * then bilinearly upsamples it to a smooth 56x56 grid normalized to [0, 1].
 */
export function computeClassActivationHeatmap(
  model: TrainedLinearModel,
  spatialMap: Float32Array,
  spatialHeight: number,
  spatialWidth: number,
  channels: number,
  predictedClass: 'Normal' | 'Pneumonia',
  outputSize = 56
): { width: number; height: number; values: number[] } {
  const sign = predictedClass === 'Pneumonia' ? 1 : -1;
  const coarse = new Float32Array(spatialHeight * spatialWidth);

  for (let y = 0; y < spatialHeight; y++) {
    for (let x = 0; x < spatialWidth; x++) {
      const offset = (y * spatialWidth + x) * channels;
      let score = 0;
      for (let c = 0; c < channels; c++) {
        // Weight scaled by 1/std preserves exact linear probe contribution per spatial location
        const effectiveWeight = (sign * model.weights[c]) / model.featureStd[c];
        score += effectiveWeight * spatialMap[offset + c];
      }
      // ReLU retains positive evidence supporting the predicted class
      coarse[y * spatialWidth + x] = Math.max(0, score);
    }
  }

  // Normalize coarse map before upsampling, fallback if all zero
  let maxVal = 0;
  for (let i = 0; i < coarse.length; i++) {
    if (coarse[i] > maxVal) maxVal = coarse[i];
  }
  if (maxVal > 1e-8) {
    for (let i = 0; i < coarse.length; i++) {
      coarse[i] /= maxVal;
    }
  }

  // Bilinear upsampling to outputSize x outputSize for smooth clinical overlay
  const upsampled = new Array<number>(outputSize * outputSize);
  for (let oy = 0; oy < outputSize; oy++) {
    const sy = ((oy + 0.5) * spatialHeight) / outputSize - 0.5;
    const y0 = Math.max(0, Math.min(spatialHeight - 1, Math.floor(sy)));
    const y1 = Math.max(0, Math.min(spatialHeight - 1, y0 + 1));
    const fy = Math.max(0, Math.min(1, sy - y0));

    for (let ox = 0; ox < outputSize; ox++) {
      const sx = ((ox + 0.5) * spatialWidth) / outputSize - 0.5;
      const x0 = Math.max(0, Math.min(spatialWidth - 1, Math.floor(sx)));
      const x1 = Math.max(0, Math.min(spatialWidth - 1, x0 + 1));
      const fx = Math.max(0, Math.min(1, sx - x0));

      const v00 = coarse[y0 * spatialWidth + x0];
      const v10 = coarse[y0 * spatialWidth + x1];
      const v01 = coarse[y1 * spatialWidth + x0];
      const v11 = coarse[y1 * spatialWidth + x1];

      const top = v00 * (1 - fx) + v10 * fx;
      const bottom = v01 * (1 - fx) + v11 * fx;
      const val = top * (1 - fy) + bottom * fy;
      upsampled[oy * outputSize + ox] = Number(val.toFixed(4));
    }
  }

  return {
    width: outputSize,
    height: outputSize,
    values: upsampled,
  };
}

export function buildPredictionResult(
  model: TrainedLinearModel,
  embedding: Float32Array,
  spatialMap: Float32Array,
  spatialHeight: number,
  spatialWidth: number,
  channels: number
): PredictionResult {
  const pPneumonia = predictProbability(model, embedding);
  const pNormal = 1 - pPneumonia;
  const predictedClass: 'Normal' | 'Pneumonia' = pPneumonia >= 0.5 ? 'Pneumonia' : 'Normal';
  const confidence = predictedClass === 'Pneumonia' ? pPneumonia : pNormal;
  const confidencePct = Math.round(confidence * 100);
  const uncertain = confidence < 0.6;

  const summary = uncertain
    ? `The model predicts ${predictedClass} with ${confidencePct}% confidence. Because confidence is below 60%, this result is uncertain.`
    : `The model predicts ${predictedClass} with ${confidencePct}% confidence.`;

  const heatmap = computeClassActivationHeatmap(
    model,
    spatialMap,
    spatialHeight,
    spatialWidth,
    channels,
    predictedClass,
    56
  );

  return {
    predictedClass,
    confidence,
    probabilities: {
      normal: pNormal,
      pneumonia: pPneumonia,
    },
    uncertain,
    summary,
    heatmap,
  };
}

export function evaluateTestSet(
  model: TrainedLinearModel,
  testEmbeddings: Float32Array[],
  testLabels: (0 | 1)[]
): EvaluationMetrics {
  const scores = testEmbeddings.map((emb) => predictProbability(model, emb));
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;

  for (let i = 0; i < scores.length; i++) {
    const pred = scores[i] >= 0.5 ? 1 : 0;
    const actual = testLabels[i];
    if (pred === 1 && actual === 1) tp++;
    else if (pred === 1 && actual === 0) fp++;
    else if (pred === 0 && actual === 0) tn++;
    else fn++;
  }

  const total = scores.length;
  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;

  // Compute exact ROC curve and AUROC using sorted prediction probabilities
  const totalPos = testLabels.filter((y) => y === 1).length;
  const totalNeg = testLabels.filter((y) => y === 0).length;

  const paired = scores.map((score, idx) => ({ score, label: testLabels[idx] }));
  paired.sort((a, b) => b.score - a.score);

  const rocCurve: RocPoint[] = [{ fpr: 0, tpr: 0, threshold: 1 }];
  let cumTp = 0;
  let cumFp = 0;

  for (let i = 0; i < paired.length; i++) {
    if (paired[i].label === 1) cumTp++;
    else cumFp++;

    // Only emit a point at the end of a tie group
    if (i === paired.length - 1 || paired[i].score !== paired[i + 1].score) {
      rocCurve.push({
        fpr: totalNeg > 0 ? Number((cumFp / totalNeg).toFixed(4)) : 0,
        tpr: totalPos > 0 ? Number((cumTp / totalPos).toFixed(4)) : 0,
        threshold: Number(paired[i].score.toFixed(4)),
      });
    }
  }

  let auroc = 0;
  for (let i = 1; i < rocCurve.length; i++) {
    const dx = rocCurve[i].fpr - rocCurve[i - 1].fpr;
    const avgY = (rocCurve[i].tpr + rocCurve[i - 1].tpr) / 2;
    auroc += dx * avgY;
  }

  return {
    accuracy,
    precision,
    recall,
    specificity,
    f1Score,
    auroc,
    confusionMatrix: { tp, fp, tn, fn },
    rocCurve,
    trainCounts: model.trainCounts,
    testCounts: {
      normal: totalNeg,
      pneumonia: totalPos,
      total,
    },
    seed: model.seed,
    baseModel: model.baseModel,
  };
}
