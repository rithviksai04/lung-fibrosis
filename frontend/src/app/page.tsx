import Link from "next/link";

export default function Home() {
  return (
    <div className="mx-auto max-w-5xl px-6 py-16">
      <section className="mb-20 text-center">
        <p className="text-sm font-semibold uppercase tracking-[0.3em] text-sky-700">
          Research Prototype
        </p>
        <h1 className="mt-4 text-5xl font-bold text-slate-950">
          Review Chest Imaging with <span className="text-sky-600">AI</span>
        </h1>
        <p className="mx-auto mb-8 mt-6 max-w-2xl text-lg text-slate-600">
          Upload a single DICOM image or chest X-ray image and receive a
          research-only prediction, class probabilities, Grad-CAM overlay, and
          downloadable PDF summary.
        </p>
        <Link
          href="/upload"
          className="inline-flex rounded-full bg-sky-600 px-8 py-3 font-semibold text-white transition hover:bg-sky-700"
        >
          Upload an Image
        </Link>
        <p className="mx-auto mt-4 max-w-2xl text-sm text-amber-700">
          Do not use this output as a diagnosis or a substitute for specialist
          review.
        </p>
      </section>

      <section className="mb-20">
        <h2 className="mb-12 text-center text-2xl font-bold text-slate-950">
          How It Works
        </h2>
        <div className="grid grid-cols-1 gap-8 md:grid-cols-3">
          {[
            {
              step: "1",
              title: "Upload",
              desc: "Upload a single DICOM image or a chest X-ray image (PNG/JPG).",
            },
            {
              step: "2",
              title: "Analyze",
              desc: "The backend preprocesses the image and runs the current EfficientNet-B3-based model.",
            },
            {
              step: "3",
              title: "Results",
              desc: "Review a prediction, class probabilities, Grad-CAM visualization, and PDF export.",
            },
          ].map((item) => (
            <div
              key={item.step}
              className="rounded-3xl border border-slate-200 bg-white p-6 text-center shadow-sm"
            >
              <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-full bg-sky-100 text-lg font-bold text-sky-700">
                {item.step}
              </div>
              <h3 className="mb-2 font-semibold text-slate-950">{item.title}</h3>
              <p className="text-sm text-slate-600">{item.desc}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="text-center">
        <h2 className="mb-6 text-2xl font-bold text-slate-950">Built With</h2>
        <div className="flex flex-wrap justify-center gap-3 text-sm text-slate-600">
          {[
            "EfficientNet-B3",
            "PyTorch",
            "Grad-CAM",
            "FastAPI",
            "Next.js",
            "Tailwind CSS",
          ].map((tech) => (
            <span
              key={tech}
              className="rounded-full border border-slate-200 px-4 py-1.5"
            >
              {tech}
            </span>
          ))}
        </div>
      </section>
    </div>
  );
}
