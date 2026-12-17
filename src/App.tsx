import { AlertCircle, Loader2, Upload, X } from 'lucide-react';
import { type ChangeEvent, type DragEvent, useEffect, useRef, useState } from 'react';
import { AboutSection } from './components/AboutSection.tsx';
import { HeatmapViewer } from './components/HeatmapViewer.tsx';
import { ModelPerformanceCard } from './components/ModelPerformanceCard.tsx';
import type { EvaluationMetrics, PredictionResponse } from './types.ts';

export default function App() {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [imageDimensions, setImageDimensions] = useState<{ width: number; height: number } | null>(
    null
  );
  const [dragActive, setDragActive] = useState(false);

  const [uploadError, setUploadError] = useState<string | null>(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);

  const [metrics, setMetrics] = useState<EvaluationMetrics | null>(null);
  const [metricsLoading, setMetricsLoading] = useState(true);
  const [metricsError, setMetricsError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetch('/api/metrics')
      .then(async (res) => {
        if (!res.ok) {
          throw new Error('Could not load saved model performance metrics.');
        }
        return (await res.json()) as EvaluationMetrics;
      })
      .then((data) => {
        if (active) {
          setMetrics(data);
          setMetricsLoading(false);
        }
      })
      .catch((err: unknown) => {
        if (active) {
          setMetricsError(
            err instanceof Error ? err.message : 'Unable to load saved model metrics.'
          );
          setMetricsLoading(false);
        }
      });

    return () => {
      active = false;
    };
  }, []);

  // Revoke object URL when preview changes or component unmounts
  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  function clearSelection() {
    setSelectedFile(null);
    setPreviewUrl(null);
    setImageDimensions(null);
    setPrediction(null);
    setUploadError(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  }

  function handleCandidateFile(file: File | undefined | null) {
    if (!file) return;

    setPrediction(null);
    setUploadError(null);

    const allowedMimeTypes = new Set(['image/jpeg', 'image/jpg', 'image/png']);
    const hasAllowedExt = /\.(jpe?g|png)$/i.test(file.name);

    if (file.type && !allowedMimeTypes.has(file.type.toLowerCase())) {
      setSelectedFile(null);
      setPreviewUrl(null);
      setImageDimensions(null);
      setUploadError(
        'That file is not a JPG or PNG image. Please upload a valid chest X-ray image (.jpg or .png).'
      );
      return;
    }

    if (!file.type && !hasAllowedExt) {
      setSelectedFile(null);
      setPreviewUrl(null);
      setImageDimensions(null);
      setUploadError(
        'Unsupported file type. Please upload a chest X-ray image in JPG or PNG format.'
      );
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    const probe = new Image();
    probe.onload = () => {
      if (probe.naturalWidth < 16 || probe.naturalHeight < 16) {
        URL.revokeObjectURL(objectUrl);
        setSelectedFile(null);
        setPreviewUrl(null);
        setImageDimensions(null);
        setUploadError('The selected image is too small to be analyzed as a chest X-ray.');
        return;
      }
      setSelectedFile(file);
      setPreviewUrl(objectUrl);
      setImageDimensions({ width: probe.naturalWidth, height: probe.naturalHeight });
    };
    probe.onerror = () => {
      URL.revokeObjectURL(objectUrl);
      setSelectedFile(null);
      setPreviewUrl(null);
      setImageDimensions(null);
      setUploadError(
        'This file could not be opened as an image. Please select a valid JPG or PNG chest X-ray.'
      );
    };
    probe.src = objectUrl;
  }

  function onFileInputChange(e: ChangeEvent<HTMLInputElement>) {
    handleCandidateFile(e.target.files?.[0]);
  }

  function onDragOver(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(true);
  }

  function onDragLeave(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
  }

  function onDrop(e: DragEvent<HTMLDivElement>) {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    handleCandidateFile(e.dataTransfer.files?.[0]);
  }

  async function handleAnalyze() {
    if (!selectedFile || analyzing) return;

    setAnalyzing(true);
    setUploadError(null);

    try {
      const formData = new FormData();
      formData.append('image', selectedFile);

      const response = await fetch('/api/predict', {
        method: 'POST',
        body: formData,
      });

      if (response.status === 413) {
        setPrediction(null);
        setUploadError(
          'This image exceeds the 4.5 MB serverless upload limit. Please resize or choose a smaller JPG or PNG image.'
        );
        return;
      }

      const rawText = await response.text();
      let payload: (PredictionResponse & { error?: string }) | null = null;
      try {
        payload = rawText ? (JSON.parse(rawText) as PredictionResponse & { error?: string }) : null;
      } catch {
        payload = null;
      }

      if (!response.ok || !payload) {
        setPrediction(null);
        setUploadError(
          payload?.error ||
            'Could not analyze the uploaded file. Please try a valid JPG or PNG image.'
        );
        return;
      }

      setPrediction(payload);
    } catch {
      setPrediction(null);
      setUploadError('Network error while analyzing the X-ray. Please try again.');
    } finally {
      setAnalyzing(false);
    }
  }

  const normalPct = prediction ? Math.round(prediction.probabilities.normal * 100) : 0;
  const pneumoniaPct = prediction ? Math.round(prediction.probabilities.pneumonia * 100) : 0;
  const confidencePct = prediction ? Math.round(prediction.confidence * 100) : 0;

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      <main className="flex-1 w-full max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-10 sm:py-14 space-y-8">
        {/* 1. Title and one-line description */}
        <header className="space-y-2">
          <h1 className="text-3xl sm:text-4xl font-bold tracking-tight text-slate-900">
            ChestScan Demo
          </h1>
          <p className="text-base text-slate-600 max-w-2xl">
            Upload a chest X-ray to predict Normal lungs or Pneumonia using a lightweight pretrained
            transfer-learning model.
          </p>
        </header>

        {/* 2. Upload box, 3. Image preview, 4. Analyze button */}
        <section
          aria-label="Chest X-ray upload and analysis"
          className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8 space-y-6"
        >
          {/* Upload dropzone */}
          <div
            onDragOver={onDragOver}
            onDragLeave={onDragLeave}
            onDrop={onDrop}
            onClick={() => fileInputRef.current?.click()}
            role="button"
            tabIndex={0}
            onKeyDown={(e) => {
              if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                fileInputRef.current?.click();
              }
            }}
            className={`border-2 border-dashed rounded-lg p-6 sm:p-8 text-center cursor-pointer transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 ${
              dragActive
                ? 'border-blue-600 bg-blue-50/50'
                : 'border-slate-300 hover:border-blue-500 hover:bg-slate-50/80'
            }`}
          >
            <input
              ref={fileInputRef}
              type="file"
              accept=".jpg,.jpeg,.png,image/jpeg,image/png"
              onChange={onFileInputChange}
              className="sr-only"
              aria-label="Upload chest X-ray image (JPG or PNG)"
            />
            <div className="mx-auto w-10 h-10 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center mb-3">
              <Upload className="w-5 h-5" aria-hidden="true" />
            </div>
            <p className="text-sm font-medium text-slate-900">
              Drop a chest X-ray here, or <span className="text-blue-600 underline">browse</span>
            </p>
            <p className="mt-1 text-xs text-slate-500">JPG or PNG up to 15 MB</p>
          </div>

          {/* Friendly validation / upload error message */}
          {uploadError && (
            <div
              role="alert"
              className="flex items-start gap-2.5 p-3.5 rounded-lg border border-rose-200 bg-rose-50 text-sm text-rose-800"
            >
              <AlertCircle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{uploadError}</span>
            </div>
          )}

          {/* Image Preview */}
          {previewUrl && selectedFile && (
            <div className="border border-slate-200 rounded-lg overflow-hidden bg-slate-50">
              <div className="px-4 py-2.5 bg-white border-b border-slate-200 flex items-center justify-between gap-4">
                <div className="min-w-0 flex items-center gap-2 text-xs text-slate-600">
                  <span className="font-medium text-slate-900 truncate">{selectedFile.name}</span>
                  {imageDimensions && (
                    <>
                      <span aria-hidden="true">·</span>
                      <span className="font-mono tabular-nums shrink-0">
                        {imageDimensions.width} × {imageDimensions.height} px
                      </span>
                    </>
                  )}
                </div>
                <button
                  type="button"
                  onClick={clearSelection}
                  className="inline-flex items-center gap-1 text-xs font-medium text-slate-500 hover:text-slate-900 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 rounded px-1.5 py-1"
                >
                  <X className="w-3.5 h-3.5" aria-hidden="true" />
                  Clear
                </button>
              </div>
              <div className="bg-slate-950 flex items-center justify-center p-4">
                <img
                  src={previewUrl}
                  alt="Uploaded chest X-ray preview"
                  className="max-h-[340px] w-auto object-contain rounded"
                  referrerPolicy="no-referrer"
                />
              </div>
            </div>
          )}

          {/* Analyze Button */}
          <div className="flex items-center gap-4">
            <button
              type="button"
              onClick={handleAnalyze}
              disabled={!selectedFile || analyzing}
              className="inline-flex items-center justify-center gap-2 px-6 py-2.5 rounded-lg text-sm font-semibold text-white bg-blue-600 hover:bg-blue-700 disabled:bg-slate-200 disabled:text-slate-500 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-offset-2"
            >
              {analyzing && <Loader2 className="w-4 h-4 animate-spin" aria-hidden="true" />}
              {analyzing ? 'Analyzing X-ray...' : 'Analyze'}
            </button>

            {!selectedFile && !analyzing && (
              <span className="text-xs text-slate-500">
                Select a JPG or PNG image above to enable analysis.
              </span>
            )}
          </div>
        </section>

        {/* 5. Results section */}
        {prediction && previewUrl && (
          <section
            aria-labelledby="results-heading"
            className="bg-white border border-slate-200 rounded-xl p-6 sm:p-8 space-y-6"
          >
            <div className="border-b border-slate-200 pb-4 space-y-2">
              <h2 id="results-heading" className="text-lg font-semibold text-slate-900">
                Analysis result
              </h2>
              <p className="text-base text-slate-800">{prediction.summary}</p>
              {prediction.uncertain && (
                <div className="flex items-start gap-2 pt-1 text-sm text-amber-800 bg-amber-50 border border-amber-200 rounded-lg px-3.5 py-2.5">
                  <AlertCircle
                    className="w-4 h-4 text-amber-600 shrink-0 mt-0.5"
                    aria-hidden="true"
                  />
                  <span>
                    Low confidence (&lt; 60%): the model is uncertain between Normal and Pneumonia
                    for this image.
                  </span>
                </div>
              )}
            </div>

            {/* Prediction, Confidence, and Two Probability Bars */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-6 items-center">
              <div className="border border-slate-200 rounded-lg p-4 bg-slate-50 space-y-1">
                <div className="text-xs text-slate-500">Predicted class</div>
                <div className="text-2xl font-bold text-slate-900">{prediction.predictedClass}</div>
                <div className="text-xs font-mono tabular-nums text-slate-600">
                  Confidence: {confidencePct}%
                </div>
              </div>

              <div className="sm:col-span-2 space-y-4">
                {/* Normal probability bar */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-medium text-slate-800">Normal</span>
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {normalPct}%
                    </span>
                  </div>
                  <div className="w-full h-3 bg-slate-100 rounded-md overflow-hidden border border-slate-200/80">
                    <div
                      className={`h-full transition-all duration-300 ${
                        prediction.predictedClass === 'Normal' ? 'bg-blue-600' : 'bg-slate-400'
                      }`}
                      style={{ width: `${normalPct}%` }}
                    />
                  </div>
                </div>

                {/* Pneumonia probability bar */}
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between text-sm">
                    <span className="font-medium text-slate-800">Pneumonia</span>
                    <span className="font-mono tabular-nums font-medium text-slate-900">
                      {pneumoniaPct}%
                    </span>
                  </div>
                  <div className="w-full h-3 bg-slate-100 rounded-md overflow-hidden border border-slate-200/80">
                    <div
                      className={`h-full transition-all duration-300 ${
                        prediction.predictedClass === 'Pneumonia' ? 'bg-blue-600' : 'bg-slate-400'
                      }`}
                      style={{ width: `${pneumoniaPct}%` }}
                    />
                  </div>
                </div>
              </div>
            </div>

            {/* Heatmap overlay beside original image */}
            <div className="pt-2 border-t border-slate-200">
              <HeatmapViewer
                imageUrl={previewUrl}
                heatmap={prediction.heatmap}
                predictedClass={prediction.predictedClass}
              />
            </div>
          </section>
        )}

        {/* 6. Model performance card */}
        <ModelPerformanceCard
          metrics={metrics}
          loading={metricsLoading}
          error={metricsError}
        />

        {/* 7. About this project (collapsible) */}
        <AboutSection />
      </main>

      {/* 8. Always-visible disclaimer footer */}
      <footer className="border-t border-slate-200 bg-white">
        <div className="max-w-4xl mx-auto px-4 sm:px-6 lg:px-8 py-5 text-center text-xs sm:text-sm text-slate-600">
          This is a student demo, not a medical diagnosis.
        </div>
      </footer>
    </div>
  );
}
