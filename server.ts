import express from 'express';
import path from 'node:path';
import { createServer as createViteServer } from 'vite';
import {
  getSavedMetrics,
  getSavedModel,
  getSharedExtractor,
  handleHealth,
  handleMetrics,
  handlePredict,
  handleUploadError,
  imageUploadMiddleware,
} from './ml/api-handlers.ts';

const PORT =
  process.env.NODE_ENV === 'production' ? Number(process.env.PORT || 3000) : 3000;

async function startServer() {
  // Verify saved artifacts exist at startup
  getSavedModel();
  getSavedMetrics();

  const app = express();

  app.get('/api/health', handleHealth);
  app.get('/api/metrics', handleMetrics);
  app.post('/api/predict', imageUploadMiddleware, handlePredict);
  app.use(handleUploadError);

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ChestScan Demo server listening on http://localhost:${PORT}`);
    // Warm up pretrained MobileNetV2 backbone after port is bound so startup is instant
    setTimeout(() => {
      getSharedExtractor()
        .warmup()
        .catch((err) => {
          console.error('Failed to preload MobileNetV2 backbone:', err);
        });
    }, 100);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
