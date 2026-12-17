import fs from 'node:fs';
import path from 'node:path';
import { decodeImageBuffer } from '../ml/image-decoder.ts';
import { MobileNetFeatureExtractor } from '../ml/mobilenet-extractor.ts';
import {
  evaluateTestSet,
  seededShuffle,
  trainLogisticRegression,
} from '../ml/classifier.ts';

const SEED = 42;
const MAX_TOTAL_TRAIN_IMAGES = 50;
const TRAIN_PER_CLASS = 25;
const TEST_PER_CLASS = 40; // 80 balanced held-out test images (within 40–100)

const DATA_DIR = path.resolve(process.cwd(), 'data');
const MODEL_DIR = path.resolve(process.cwd(), 'model');
const MODEL_FILE = path.join(MODEL_DIR, 'chestscan-model.json');
const METRICS_FILE = path.join(MODEL_DIR, 'metrics.json');

interface HfRow {
  row: {
    image: { src: string };
    label: number;
  };
}

async function fetchDatasetUrls(
  split: 'train' | 'test',
  label: 0 | 1,
  poolSize: number
): Promise<string[]> {
  const url = `https://datasets-server.huggingface.co/filter?dataset=hf-vision/chest-xray-pneumonia&config=default&split=${split}&where=%22label%22%3D${label}&offset=0&length=${poolSize}`;
  const res = await fetch(url);
  if (!res.ok) {
    throw new Error(`Failed to query dataset (${split}, label=${label}): HTTP ${res.status}`);
  }
  const data = (await res.json()) as { rows: HfRow[] };
  return data.rows.map((r) => r.row.image.src);
}

async function downloadImages(urls: string[], targetDir: string, prefix: string): Promise<void> {
  fs.mkdirSync(targetDir, { recursive: true });
  const batchSize = 8;
  for (let i = 0; i < urls.length; i += batchSize) {
    const batch = urls.slice(i, i + batchSize);
    await Promise.all(
      batch.map(async (src, idx) => {
        const index = i + idx + 1;
        const outPath = path.join(targetDir, `${prefix}_${String(index).padStart(3, '0')}.jpg`);
        if (fs.existsSync(outPath)) return;
        const res = await fetch(src);
        if (!res.ok) {
          throw new Error(`Failed to download ${outPath}: HTTP ${res.status}`);
        }
        const buf = Buffer.from(await res.arrayBuffer());
        fs.writeFileSync(outPath, buf);
      })
    );
  }
}

function listImages(dir: string): string[] {
  if (!fs.existsSync(dir)) return [];
  return fs
    .readdirSync(dir)
    .filter((f) => /\.(jpe?g|png)$/i.test(f))
    .sort()
    .map((f) => path.join(dir, f));
}

async function ensureDatasetReady(): Promise<void> {
  const trainNormalDir = path.join(DATA_DIR, 'train', 'NORMAL');
  const trainPneumoniaDir = path.join(DATA_DIR, 'train', 'PNEUMONIA');
  const testNormalDir = path.join(DATA_DIR, 'test', 'NORMAL');
  const testPneumoniaDir = path.join(DATA_DIR, 'test', 'PNEUMONIA');

  const needDownload =
    listImages(trainNormalDir).length < TRAIN_PER_CLASS ||
    listImages(trainPneumoniaDir).length < TRAIN_PER_CLASS ||
    listImages(testNormalDir).length < TEST_PER_CLASS ||
    listImages(testPneumoniaDir).length < TEST_PER_CLASS;

  if (!needDownload) {
    return;
  }

  console.log('Downloading balanced subset from Kaggle Chest X-Ray Images (Pneumonia) mirror...');

  const [trainNormPool, trainPneuPool, testNormPool, testPneuPool] = await Promise.all([
    fetchDatasetUrls('train', 0, 100),
    fetchDatasetUrls('train', 1, 100),
    fetchDatasetUrls('test', 0, 100),
    fetchDatasetUrls('test', 1, 100),
  ]);

  const selectedTrainNorm = seededShuffle(trainNormPool, SEED + 1).slice(0, TRAIN_PER_CLASS);
  const selectedTrainPneu = seededShuffle(trainPneuPool, SEED + 2).slice(0, TRAIN_PER_CLASS);
  const selectedTestNorm = seededShuffle(testNormPool, SEED + 3).slice(0, TEST_PER_CLASS);
  const selectedTestPneu = seededShuffle(testPneuPool, SEED + 4).slice(0, TEST_PER_CLASS);

  await Promise.all([
    downloadImages(selectedTrainNorm, trainNormalDir, 'train_normal'),
    downloadImages(selectedTrainPneu, trainPneumoniaDir, 'train_pneumonia'),
    downloadImages(selectedTestNorm, testNormalDir, 'test_normal'),
    downloadImages(selectedTestPneu, testPneumoniaDir, 'test_pneumonia'),
  ]);

  console.log('Dataset subset downloaded to ./data');
}

async function main(): Promise<void> {
  const startTime = Date.now();
  await ensureDatasetReady();

  // Load and deterministically cap training images to <= 50 total (25 per class)
  const allTrainNormal = listImages(path.join(DATA_DIR, 'train', 'NORMAL'));
  const allTrainPneumonia = listImages(path.join(DATA_DIR, 'train', 'PNEUMONIA'));

  const trainNormalFiles = seededShuffle(allTrainNormal, SEED + 10).slice(0, TRAIN_PER_CLASS);
  const trainPneumoniaFiles = seededShuffle(allTrainPneumonia, SEED + 20).slice(0, TRAIN_PER_CLASS);

  const totalTrainCount = trainNormalFiles.length + trainPneumoniaFiles.length;
  if (totalTrainCount > MAX_TOTAL_TRAIN_IMAGES) {
    throw new Error(
      `Training limit exceeded: got ${totalTrainCount} images, maximum allowed is ${MAX_TOTAL_TRAIN_IMAGES}.`
    );
  }
  if (totalTrainCount === 0) {
    throw new Error('No training images found in data/train.');
  }

  console.log('--------------------------------------------------');
  console.log(`Seed: ${SEED}`);
  console.log(`Training image counts per class (enforced limit <= ${MAX_TOTAL_TRAIN_IMAGES} total):`);
  console.log(`  NORMAL:    ${trainNormalFiles.length}`);
  console.log(`  PNEUMONIA: ${trainPneumoniaFiles.length}`);
  console.log(`  TOTAL:     ${totalTrainCount} / ${MAX_TOTAL_TRAIN_IMAGES}`);

  const testNormalFiles = listImages(path.join(DATA_DIR, 'test', 'NORMAL')).slice(0, TEST_PER_CLASS);
  const testPneumoniaFiles = listImages(path.join(DATA_DIR, 'test', 'PNEUMONIA')).slice(0, TEST_PER_CLASS);

  console.log('Held-out test image counts per class:');
  console.log(`  NORMAL:    ${testNormalFiles.length}`);
  console.log(`  PNEUMONIA: ${testPneumoniaFiles.length}`);
  console.log(`  TOTAL:     ${testNormalFiles.length + testPneumoniaFiles.length}`);
  console.log('--------------------------------------------------');

  console.log('Loading pretrained MobileNetV2 feature extractor...');
  const extractor = new MobileNetFeatureExtractor();
  await extractor.init(true);

  const trainSamples: Array<{ file: string; label: 0 | 1 }> = seededShuffle(
    [
      ...trainNormalFiles.map((file) => ({ file, label: 0 as const })),
      ...trainPneumoniaFiles.map((file) => ({ file, label: 1 as const })),
    ],
    SEED + 30
  );

  console.log(`Extracting embeddings for ${trainSamples.length} training images...`);
  const trainEmbeddings: Float32Array[] = [];
  const trainLabels: (0 | 1)[] = [];
  for (let i = 0; i < trainSamples.length; i++) {
    const buf = fs.readFileSync(trainSamples[i].file);
    const decoded = decodeImageBuffer(buf);
    const feat = await extractor.extract(decoded);
    trainEmbeddings.push(feat.embedding);
    trainLabels.push(trainSamples[i].label);
  }

  console.log('Training L2-regularized logistic regression head...');
  const trainedModel = trainLogisticRegression(trainEmbeddings, trainLabels, {
    seed: SEED,
    l2Lambda: 2.5,
    learningRate: 0.08,
    iterations: 600,
  });

  const testSamples: Array<{ file: string; label: 0 | 1 }> = [
    ...testNormalFiles.map((file) => ({ file, label: 0 as const })),
    ...testPneumoniaFiles.map((file) => ({ file, label: 1 as const })),
  ];

  console.log(`Evaluating on ${testSamples.length} held-out test images...`);
  const testEmbeddings: Float32Array[] = [];
  const testLabels: (0 | 1)[] = [];
  for (let i = 0; i < testSamples.length; i++) {
    const buf = fs.readFileSync(testSamples[i].file);
    const decoded = decodeImageBuffer(buf);
    const feat = await extractor.extract(decoded);
    testEmbeddings.push(feat.embedding);
    testLabels.push(testSamples[i].label);
  }

  const metrics = evaluateTestSet(trainedModel, testEmbeddings, testLabels);

  fs.mkdirSync(MODEL_DIR, { recursive: true });
  fs.writeFileSync(MODEL_FILE, JSON.stringify(trainedModel, null, 2));
  fs.writeFileSync(METRICS_FILE, JSON.stringify(metrics, null, 2));

  const elapsedSec = ((Date.now() - startTime) / 1000).toFixed(1);
  console.log('--------------------------------------------------');
  console.log(`Training & evaluation complete in ${elapsedSec}s`);
  console.log(`Accuracy:    ${(metrics.accuracy * 100).toFixed(1)}%`);
  console.log(`Precision:   ${(metrics.precision * 100).toFixed(1)}%`);
  console.log(`Recall:      ${(metrics.recall * 100).toFixed(1)}%`);
  console.log(`Specificity: ${(metrics.specificity * 100).toFixed(1)}%`);
  console.log(`F1 Score:    ${(metrics.f1Score * 100).toFixed(1)}%`);
  console.log(`AUROC:       ${metrics.auroc.toFixed(3)}`);
  console.log(`Confusion Matrix: TP=${metrics.confusionMatrix.tp}, FP=${metrics.confusionMatrix.fp}, TN=${metrics.confusionMatrix.tn}, FN=${metrics.confusionMatrix.fn}`);
  console.log(`Saved model -> ${MODEL_FILE}`);
  console.log(`Saved metrics -> ${METRICS_FILE}`);
}

main().catch((err) => {
  console.error('Training failed:', err);
  process.exit(1);
});
