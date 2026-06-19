export default function AboutPage() {
  return (
    <div className="mx-auto max-w-3xl px-6 py-16">
      <h1 className="mb-8 text-3xl font-bold text-slate-950">About</h1>

      <section className="mb-10">
        <h2 className="mb-3 text-xl font-semibold text-slate-950">
          What This Tool Does
        </h2>
        <p className="leading-relaxed text-slate-600">
          This web application is a research prototype for binary chest imaging
          classification. It returns a model prediction (`Fibrosis` / `Normal`),
          class probabilities, and a Grad-CAM overlay for supportive review.
        </p>
      </section>

      <section className="mb-10">
        <h2 className="mb-3 text-xl font-semibold text-slate-950">
          Current Repository Scope
        </h2>
        <ul className="space-y-2 text-slate-600">
          <li>
            <span className="font-medium text-slate-950">Inputs:</span>{" "}
            Single uploaded DICOM image or chest X-ray image
          </li>
          <li>
            <span className="font-medium text-slate-950">Model family:</span>{" "}
            EfficientNet-B3 (via timm)
          </li>
          <li>
            <span className="font-medium text-slate-950">Output:</span> Binary
            label, class probabilities, Grad-CAM heatmap, PDF report
          </li>
          <li>
            <span className="font-medium text-slate-950">Validation status:</span>{" "}
            Not validated for clinical diagnosis or full CT study
            interpretation
          </li>
          <li>
            <span className="font-medium text-slate-950">Intended use:</span>{" "}
            Research, experimentation, and engineering review only
          </li>
        </ul>
      </section>

      <section className="mb-10">
        <h2 className="mb-3 text-xl font-semibold text-slate-950">
          Datasets & References
        </h2>
        <ul className="list-inside list-disc space-y-2 text-slate-600">
          <li>OSIC Pulmonary Fibrosis Progression (Kaggle)</li>
          <li>Pulmonary Fibrosis Dataset (Kaggle)</li>
          <li>ChestX-ray14 (NIH)</li>
          <li>
            Fibrosis-Net (DarwinAI) &mdash; Frontiers in AI, 2021
          </li>
          <li>
            FibroVit &mdash; PMC, 2023
          </li>
        </ul>
      </section>

      <section className="rounded-3xl border-2 border-amber-300 bg-amber-50 p-6">
        <h2 className="mb-2 text-lg font-bold text-amber-800">Disclaimer</h2>
        <p className="text-sm leading-relaxed text-amber-700">
          This tool is for <strong>research and educational purposes only</strong>.
          It is <strong>not</strong> a substitute for professional medical
          diagnosis, patient triage, or treatment planning. Do not use this
          repository to make clinical decisions.
        </p>
      </section>
    </div>
  );
}
