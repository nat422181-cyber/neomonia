import express from 'express';
import { handleHealth } from '../ml/api-handlers.ts';

const app = express();
app.get('*', handleHealth);

export default app;
