import express from 'express';
import fs from 'node:fs';
import path from 'node:path';

// Keep /api/metrics lightweight (no TensorFlow.js import) for instant cold starts on Vercel
const app = express();

app.get('*', (_req, res) => {
  try {
    const metricsPath = path.resolve(process.cwd(), 'model', 'metrics.json');
    if (!fs.existsSync(metricsPath)) {
      res.status(500).json({ error: 'Saved model metrics not found.' });
      return;
    }
    const raw = fs.readFileSync(metricsPath, 'utf-8');
    res.setHeader('Content-Type', 'application/json');
    res.send(raw);
  } catch (err) {
    console.error('Metrics error:', err);
    res.status(500).json({ error: 'Could not load saved model metrics.' });
  }
});

export default app;
