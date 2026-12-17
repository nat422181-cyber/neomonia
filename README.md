# ChestScan Demo

A student transfer-learning demo that predicts whether an uploaded chest X-ray shows **Normal** lungs or **Pneumonia** using a lightweight pretrained image model (**MobileNetV2**, ImageNet weights) adapted with only **50 labelled images**.

## How It Works

1. **Pretrained Backbone**: Extracts `1280`-dimensional global-average-pooled features and `7×7×1280` spatial activation maps from frozen MobileNetV2 (`alpha=1.0`).
2. **Few-Shot Linear Classifier**: Trains an L2-regularized logistic regression classifier on 50 labelled images (25 Normal, 25 Pneumonia) from the public Kaggle Chest X-Ray Images (Pneumonia) dataset using a fixed random seed (`42`).
3. **Explainability**: Computes an exact Class Activation Map (CAM) over the spatial feature map to highlight image regions influencing the prediction.
4. **Instant Serving**: Loads the saved classifier (`model/chestscan-model.json`) and held-out test metrics (`model/metrics.json`) directly at server startup without retraining.

## Setup

Install dependencies (Node.js 20+ recommended):

```bash
npm install
```

## Train the Model (Optional — Pre-trained Artifacts Included)

Saved weights and test metrics are already included in `model/`. To re-run training from scratch (downloads a balanced 50-image training subset + 80-image held-out test set to `./data` if not present, enforces the 50-image training limit, and prints per-class counts):

```bash
npm run train
```

## Run the App

Development mode (Express API + Vite middleware on port 3000):

```bash
npm run dev
```

Production build and start:

```bash
npm run build
NODE_ENV=production npm start
```

Then open `http://localhost:3000`.

## Deploy to Vercel

The project includes `vercel.json` and serverless API routes in `api/` (`api/health.ts`, `api/metrics.ts`, `api/predict.ts`) configured to bundle the saved `model/` artifacts:

1. Push the repository (including the `model/` folder) to GitHub, GitLab, or Bitbucket, and import it in Vercel — or deploy directly with the Vercel CLI:
   ```bash
   npx vercel --prod
   ```
2. Vercel automatically runs `npm run build` (`vite build` -> `dist/`) and deploys the `/api/*` serverless functions.
3. Note: Vercel Serverless Functions have a 4.5 MB request body limit for uploaded images.

## Disclaimer

This is a student demo, not a medical diagnosis.
