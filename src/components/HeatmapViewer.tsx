import { useEffect, useRef } from 'react';

interface HeatmapViewerProps {
  imageUrl: string;
  heatmap: {
    width: number;
    height: number;
    values: number[];
  };
  predictedClass: 'Normal' | 'Pneumonia';
}

/**
 * Maps a normalized activation value [0, 1] to an RGBA clinical thermal ramp
 * (transparent at very low values so underlying lung anatomy stays crisp).
 */
function activationToRgba(t: number): [number, number, number, number] {
  const clamped = Math.max(0, Math.min(1, t));
  if (clamped < 0.12) {
    return [0, 0, 0, 0];
  }

  // Smooth multi-stop ramp: Cyan -> Amber -> Orange -> Crimson
  let r = 0;
  let g = 0;
  let b = 0;

  if (clamped < 0.45) {
    const k = (clamped - 0.12) / 0.33;
    r = Math.round(6 + k * (245 - 6));
    g = Math.round(182 + k * (158 - 182));
    b = Math.round(212 + k * (11 - 212));
  } else if (clamped < 0.75) {
    const k = (clamped - 0.45) / 0.3;
    r = Math.round(245 + k * (249 - 245));
    g = Math.round(158 + k * (115 - 158));
    b = Math.round(11 + k * (22 - 11));
  } else {
    const k = (clamped - 0.75) / 0.25;
    r = Math.round(249 + k * (220 - 249));
    g = Math.round(115 + k * (38 - 115));
    b = Math.round(22 + k * (38 - 22));
  }

  const alpha = Math.round(Math.min(0.72, 0.18 + clamped * 0.56) * 255);
  return [r, g, b, alpha];
}

export function HeatmapViewer({ imageUrl, heatmap, predictedClass }: HeatmapViewerProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      const targetW = img.naturalWidth || 512;
      const targetH = img.naturalHeight || 512;
      canvas.width = targetW;
      canvas.height = targetH;

      // 1. Draw original X-ray
      ctx.clearRect(0, 0, targetW, targetH);
      ctx.drawImage(img, 0, 0, targetW, targetH);

      // 2. Render heatmap grid onto an offscreen canvas, then draw smoothly scaled over X-ray
      const offscreen = document.createElement('canvas');
      offscreen.width = heatmap.width;
      offscreen.height = heatmap.height;
      const offCtx = offscreen.getContext('2d');
      if (!offCtx) return;

      const imgData = offCtx.createImageData(heatmap.width, heatmap.height);
      for (let i = 0; i < heatmap.values.length; i++) {
        const [r, g, b, a] = activationToRgba(heatmap.values[i]);
        const p = i * 4;
        imgData.data[p] = r;
        imgData.data[p + 1] = g;
        imgData.data[p + 2] = b;
        imgData.data[p + 3] = a;
      }
      offCtx.putImageData(imgData, 0, 0);

      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(offscreen, 0, 0, targetW, targetH);
      ctx.restore();
    };
    img.src = imageUrl;

    return () => {
      cancelled = true;
    };
  }, [imageUrl, heatmap]);

  return (
    <div className="space-y-4">
      <div>
        <h3 className="text-sm font-semibold text-slate-900">What the model looked at</h3>
        <p className="mt-1 text-sm text-slate-600">
          Highlighted regions contributed most strongly to the <span className="font-medium text-slate-900">{predictedClass}</span> prediction.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 items-stretch">
        <figure className="flex flex-col border border-slate-200 rounded-lg overflow-hidden bg-slate-950">
          <div className="flex-1 flex items-center justify-center min-h-[240px]">
            <img
              src={imageUrl}
              alt="Original uploaded chest X-ray"
              className="w-full h-full max-h-[360px] object-contain"
              referrerPolicy="no-referrer"
            />
          </div>
          <figcaption className="px-3 py-2 bg-white border-t border-slate-200 text-xs font-medium text-slate-700">
            Original X-ray
          </figcaption>
        </figure>

        <figure className="flex flex-col border border-slate-200 rounded-lg overflow-hidden bg-slate-950">
          <div className="flex-1 flex items-center justify-center min-h-[240px]">
            <canvas
              ref={canvasRef}
              aria-label={`Class activation heatmap overlay for ${predictedClass}`}
              className="w-full h-full max-h-[360px] object-contain"
            />
          </div>
          <figcaption className="px-3 py-2 bg-white border-t border-slate-200 flex items-center justify-between gap-3">
            <span className="text-xs font-medium text-slate-700">Attention heatmap overlay</span>
            <div className="flex items-center gap-1.5 text-[11px] font-mono text-slate-500">
              <span>Low</span>
              <span
                aria-hidden="true"
                className="inline-block w-16 h-2 rounded-sm"
                style={{
                  background:
                    'linear-gradient(90deg, rgba(6,182,212,0.5) 0%, rgba(245,158,11,0.8) 50%, rgba(220,38,38,0.95) 100%)',
                }}
              />
              <span>High</span>
            </div>
          </figcaption>
        </figure>
      </div>
    </div>
  );
}
