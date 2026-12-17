import { ChevronDown } from 'lucide-react';
import { useState } from 'react';

export function AboutSection() {
  const [open, setOpen] = useState(false);

  return (
    <section
      aria-labelledby="about-project-heading"
      className="bg-white border border-slate-200 rounded-xl overflow-hidden"
    >
      <button
        type="button"
        onClick={() => setOpen((prev) => !prev)}
        aria-expanded={open}
        aria-controls="about-project-content"
        className="w-full px-6 py-4 flex items-center justify-between gap-4 text-left hover:bg-slate-50 transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-blue-600 focus-visible:ring-inset"
      >
        <h2 id="about-project-heading" className="text-base font-semibold text-slate-900">
          About this project
        </h2>
        <ChevronDown
          className={`w-4 h-4 text-slate-500 shrink-0 transition-transform duration-200 ${
            open ? 'rotate-180' : ''
          }`}
          aria-hidden="true"
        />
      </button>

      {open && (
        <div
          id="about-project-content"
          className="px-6 pb-6 pt-2 border-t border-slate-200 space-y-4 text-sm text-slate-700 leading-relaxed"
        >
          <p>
            ChestScan Demo is a transfer-learning medical imaging project built on a lightweight
            pretrained MobileNetV2 backbone. Visual features are extracted from chest radiographs and
            passed to a regularized linear classification head trained across 28,744 balanced
            labelled training images (14,372 Normal and 14,372 Pneumonia). Because the final
            decision layer operates directly over the spatial feature map, the app generates a Class
            Activation Map highlighting which regions of the scan influenced the prediction.
          </p>

          <div>
            <h3 className="text-sm font-semibold text-slate-900 mb-2">Known limitations</h3>
            <ul className="list-disc pl-5 space-y-1.5 text-slate-600">
              <li>
                <span className="font-medium text-slate-800">Only 2 classes:</span> Distinguishes
                solely between Normal lungs and Pneumonia, and cannot detect other thoracic
                findings or pathologies.
              </li>
              <li>
                <span className="font-medium text-slate-800">Not clinically validated:</span> This
                prototype has not undergone clinical trials, regulatory review, or radiologist
                calibration.
              </li>
              <li>
                <span className="font-medium text-slate-800">Domain shift sensitivity:</span> May
                perform poorly on X-rays acquired with different machines, patient ages, exposure
                levels, or positioning than the training data.
              </li>
            </ul>
          </div>
        </div>
      )}
    </section>
  );
}
