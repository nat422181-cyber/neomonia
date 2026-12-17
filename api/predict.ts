import express from 'express';
import {
  handlePredict,
  handleUploadError,
  imageUploadMiddleware,
} from '../ml/api-handlers.ts';

export const config = {
  api: {
    bodyParser: false,
  },
};

const app = express();

app.post('*', imageUploadMiddleware, handlePredict);
app.use(handleUploadError);

export default app;
