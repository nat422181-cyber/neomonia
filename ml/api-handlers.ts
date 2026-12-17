import express from 'express';
import multer from 'multer';
import fs from 'node:fs';
import path from 'node:path';
import { decodeImageBuffer, InvalidImageError } from './image-decoder.ts';
import { MobileNetFeatureExtractor } from './mobilenet-extractor.ts';
import {
  buildPredictionResult,
  type EvaluationMetrics,
  type TrainedLinearModel,
} from './classifier.ts';

function resolveModelFile(filename: string): string {
  const fromCwd = path.resolve(process.cwd(), 'model', filename);
  if (fs.existsSync(fromCwd)) return fromCwd;
  const fromModule = path.resolve(path.dirname(new URL(import.meta.url).pathname), '..', 'model', filename);
  return fromModule;
}

let cachedModel: TrainedLinearModel | null = null;
let cachedMetrics: EvaluationMetrics | null = null;
let sharedExtractor: MobileNetFeatureExtractor | null = null;

export function getSavedModel(): TrainedLinearModel {
  if (cachedModel) return cachedModel;
  const modelPath = resolveModelFile('chestscan-model.json');
  if (!fs.existsSync(modelPath)) {
    throw new Error(
      'Saved model not found. Run `npm run train` first to generate model/chestscan-model.json.'
    );
  }
  cachedModel = JSON.parse(fs.readFileSync(modelPath, 'utf-8')) as TrainedLinearModel;
  return cachedModel;
}

export function getSavedMetrics(): EvaluationMetrics {
  if (cachedMetrics) return cachedMetrics;
  const metricsPath = resolveModelFile('metrics.json');
  if (!fs.existsSync(metricsPath)) {
    throw new Error(
      'Saved metrics not found. Run `npm run train` first to generate model/metrics.json.'
    );
  }
  cachedMetrics = JSON.parse(fs.readFileSync(metricsPath, 'utf-8')) as EvaluationMetrics;
  return cachedMetrics;
}

export function getSharedExtractor(): MobileNetFeatureExtractor {
  if (!sharedExtractor) {
    sharedExtractor = new MobileNetFeatureExtractor();
  }
  return sharedExtractor;
}

export function handleHealth(_req: express.Request, res: express.Response): void {
  res.json({ ok: true });
}

export function handleMetrics(_req: express.Request, res: express.Response): void {
  try {
    const metrics = getSavedMetrics();
    res.json(metrics);
  } catch (err) {
    console.error('Metrics load error:', err);
    res.status(500).json({ error: 'Saved model metrics could not be loaded.' });
  }
}

export const imageUploadMiddleware = multer({
  storage: multer.memoryStorage(),
  limits: {
    fileSize: 15 * 1024 * 1024, // 15 MB (Vercel serverless enforces 4.5 MB at edge)
    files: 1,
  },
}).single('image');

export async function handlePredict(req: express.Request, res: express.Response): Promise<void> {
  try {
    if (!req.file || !req.file.buffer) {
      res.status(400).json({
        error: 'No file was uploaded. Please choose a JPG or PNG chest X-ray image.',
      });
      return;
    }

    const trainedModel = getSavedModel();
    const extractor = getSharedExtractor();
    const decoded = decodeImageBuffer(req.file.buffer);
    const features = await extractor.extract(decoded);
    const result = buildPredictionResult(
      trainedModel,
      features.embedding,
      features.spatialMap,
      features.spatialHeight,
      features.spatialWidth,
      features.channels
    );

    res.json({
      ...result,
      imageInfo: {
        width: decoded.width,
        height: decoded.height,
        format: decoded.format,
      },
    });
  } catch (err) {
    if (err instanceof InvalidImageError) {
      res.status(400).json({ error: err.message });
      return;
    }
    console.error('Prediction error:', err);
    res.status(500).json({
      error: 'Unable to analyze this image right now. Please try another JPG or PNG X-ray.',
    });
  }
}

export function handleUploadError(
  err: unknown,
  _req: express.Request,
  res: express.Response,
  next: express.NextFunction
): void {
  if (err instanceof multer.MulterError) {
    if (err.code === 'LIMIT_FILE_SIZE') {
      res.status(400).json({
        error: 'The uploaded file is too large. Please upload a JPG or PNG image under 15 MB.',
      });
      return;
    }
    res.status(400).json({ error: `Upload failed: ${err.message}` });
    return;
  }
  next(err);
}
