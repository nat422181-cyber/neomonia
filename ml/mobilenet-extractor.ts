import type * as tfType from '@tensorflow/tfjs';
import fs from 'node:fs';
import path from 'node:path';
import type { DecodedImage } from './image-decoder.ts';

const SPATIAL_LAYER_NAME = 'module_apply_default/MobilenetV2/Conv_1/Relu6';
const POOLED_LAYER_NAME = 'module_apply_default/MobilenetV2/Logits/AvgPool';
const IMAGE_SIZE = 224;
const LOCAL_CACHE_DIR = path.resolve(process.cwd(), 'model', 'mobilenet_v2');

export interface ExtractedFeatures {
  embedding: Float32Array;
  spatialMap: Float32Array;
  spatialHeight: number;
  spatialWidth: number;
  channels: number;
}

type GraphModel = tfType.GraphModel;

async function loadFromLocalCache(tf: typeof tfType): Promise<GraphModel | null> {
  const metaPath = path.join(LOCAL_CACHE_DIR, 'model.json');
  const weightsPath = path.join(LOCAL_CACHE_DIR, 'weights.bin');
  if (!fs.existsSync(metaPath) || !fs.existsSync(weightsPath)) {
    return null;
  }

  const meta = JSON.parse(fs.readFileSync(metaPath, 'utf-8'));
  const weightBuffer = fs.readFileSync(weightsPath);
  const weightArrayBuffer = weightBuffer.buffer.slice(
    weightBuffer.byteOffset,
    weightBuffer.byteOffset + weightBuffer.byteLength
  );

  const handler: tfType.io.IOHandler = {
    load: async () => ({
      modelTopology: meta.modelTopology,
      weightSpecs: meta.weightSpecs,
      weightData: weightArrayBuffer,
      format: meta.format,
      generatedBy: meta.generatedBy,
      convertedBy: meta.convertedBy,
    }),
  };

  return tf.loadGraphModel(handler);
}

export async function saveToLocalCache(graphModel: GraphModel): Promise<void> {
  fs.mkdirSync(LOCAL_CACHE_DIR, { recursive: true });
  await graphModel.save({
    save: async (artifacts: tfType.io.ModelArtifacts) => {
      const meta = {
        modelTopology: artifacts.modelTopology,
        weightSpecs: artifacts.weightSpecs,
        format: artifacts.format,
        generatedBy: artifacts.generatedBy,
        convertedBy: artifacts.convertedBy,
      };
      fs.writeFileSync(path.join(LOCAL_CACHE_DIR, 'model.json'), JSON.stringify(meta));
      if (artifacts.weightData) {
        const rawBytes = Array.isArray(artifacts.weightData)
          ? Buffer.concat(artifacts.weightData.map((ab) => Buffer.from(ab)))
          : Buffer.from(artifacts.weightData);
        fs.writeFileSync(path.join(LOCAL_CACHE_DIR, 'weights.bin'), rawBytes);
      }
      return {
        modelArtifactsInfo: {
          dateSaved: new Date(),
          modelTopologyType: 'GraphDef' as const,
        },
      };
    },
  });
}

export class MobileNetFeatureExtractor {
  private tf: typeof tfType | null = null;
  private graphModel: GraphModel | null = null;
  private initPromise: Promise<void> | null = null;

  async init(cacheToDisk = false): Promise<void> {
    if (this.graphModel && this.tf) return;
    if (this.initPromise) return this.initPromise;

    this.initPromise = (async () => {
      const tf = await import('@tensorflow/tfjs');
      this.tf = tf;
      await tf.ready();

      const cached = await loadFromLocalCache(tf);
      if (cached) {
        this.graphModel = cached;
      } else {
        const mobilenet = await import('@tensorflow-models/mobilenet');
        const loaded = await mobilenet.load({ version: 2, alpha: 1.0 });
        this.graphModel = (loaded as unknown as { model: GraphModel }).model;
        if (cacheToDisk) {
          await saveToLocalCache(this.graphModel);
        }
      }

      // Keep init() fast for serverless cold starts; call warmup() explicitly in long-lived servers
    })();

    return this.initPromise;
  }

  async warmup(): Promise<void> {
    await this.init(false);
    if (!this.graphModel || !this.tf) return;
    this.tf.tidy(() => {
      const dummy = this.tf!.zeros([1, IMAGE_SIZE, IMAGE_SIZE, 3], 'float32');
      this.graphModel!.execute(dummy, [SPATIAL_LAYER_NAME, POOLED_LAYER_NAME]);
    });
  }

  async extract(image: DecodedImage): Promise<ExtractedFeatures> {
    await this.init();
    if (!this.graphModel || !this.tf) {
      throw new Error('MobileNetV2 feature extractor failed to initialize.');
    }

    const tf = this.tf;
    const { embeddingData, spatialData, spatialShape } = tf.tidy(() => {
      const raw = tf.tensor3d(image.rgb, [image.height, image.width, 3], 'int32');
      // MobileNetV2 TFHub model expects pixel values scaled to [0, 1]
      const normalized = tf.div(tf.cast(raw, 'float32'), 255.0) as tfType.Tensor3D;
      const resized =
        image.height === IMAGE_SIZE && image.width === IMAGE_SIZE
          ? normalized
          : tf.image.resizeBilinear(normalized, [IMAGE_SIZE, IMAGE_SIZE], true);
      const batched = tf.reshape(resized, [1, IMAGE_SIZE, IMAGE_SIZE, 3]);

      const outputs = this.graphModel!.execute(batched, [
        SPATIAL_LAYER_NAME,
        POOLED_LAYER_NAME,
      ]) as tfType.Tensor[];

      const spatialTensor = outputs[0]; // [1, 7, 7, 1280]
      const pooledTensor = outputs[1]; // [1, 1, 1, 1280]

      return {
        embeddingData: pooledTensor.dataSync() as Float32Array,
        spatialData: spatialTensor.dataSync() as Float32Array,
        spatialShape: spatialTensor.shape,
      };
    });

    return {
      embedding: new Float32Array(embeddingData),
      spatialMap: new Float32Array(spatialData),
      spatialHeight: spatialShape[1] ?? 7,
      spatialWidth: spatialShape[2] ?? 7,
      channels: spatialShape[3] ?? 1280,
    };
  }
}
