import Link from "next/link";

import HeatmapPanel from "./heatmap-panel";
import { buildHeatmapUrl, buildReportUrl } from "@/lib/api";
import { fetchPrediction } from "@/lib/backend";

function getTokenFromSearchParams(
  searchParams: Record<string, string | string[] | undefined>
) {
  const token = searchParams.token ?? searchParams.scan_token;
  return typeof token === "string" ? token : null;
}

function MissingTokenState() {
  return (
    <div className="mx-auto max-w-3xl px-6 py-16 text-center">
      <div className="rounded-2xl border border-amber-200 bg-amber-50 px-6 py-5 text-amber-900">
        A valid scan token is required to view these results.
      </div>
      <Link
        href="/upload"
        className="mt-5 inline-flex rounded-full bg-sky-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-sky-700"
      >
        Upload a new image
      </Link>
    </div>
  );
}

export default async function ResultsPage({
  params,
  searchParams,
}: {
  params: Promise<{ id: string }>;
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const { id } = await params;
  const resolvedSearchParams = await searchParams;
  const scanToken = getTokenFromSearchParams(resolvedSearchParams);

  if (!scanToken) {
    return <MissingTokenState />;
  }

  let result;
  let errorMessage: string | null = null;

  try {
    result = await fetchPrediction(id, scanToken);
  } catch (error) {
    errorMessage =
      error instanceof Error ? error.message : "Failed to load results";
  }

  if (!result || errorMessage) {
    return (
      <div className="mx-auto max-w-3xl px-6 py-16 text-center">
        <div className="rounded-2xl border border-rose-200 bg-rose-50 px-6 py-5 text-rose-800">
          {errorMessage ?? "Failed to load results"}
        </div>
        <Link
          href="/upload"
          className="mt-5 inline-flex rounded-full bg-sky-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-sky-700"
        >
          Upload another image
        </Link>
      </div>
    );
  }

  const isFibrosis = result.prediction === "Fibrosis";
  const reportUrl = buildReportUrl(result.scan_id, scanToken);
  const heatmapUrl = buildHeatmapUrl(result.scan_id, scanToken);

  return (
    <div className="mx-auto max-w-4xl px-6 py-16">
      <div className="mb-8">
        <p className="text-sm font-semibold uppercase tracking-[0.2em] text-sky-700">
          Research Output
        </p>
        <h1 className="mt-2 text-3xl font-bold text-slate-950">
          Prediction Results
        </h1>
        <p className="mt-2 text-sm text-slate-500">Scan ID: {result.scan_id}</p>
      </div>

      <section
        className={`mb-8 rounded-3xl border p-8 shadow-sm ${
          isFibrosis
            ? "border-rose-200 bg-rose-50"
            : "border-emerald-200 bg-emerald-50"
        }`}
        aria-labelledby="prediction-heading"
      >
        <div className="flex flex-col gap-6 md:flex-row md:items-center md:justify-between">
          <div>
            <p className="text-sm font-medium text-slate-600">
              Predicted research label
            </p>
            <h2
              id="prediction-heading"
              className={`mt-2 text-3xl font-bold ${
                isFibrosis ? "text-rose-800" : "text-emerald-800"
              }`}
            >
              {result.prediction}
            </h2>
            <p className="mt-2 max-w-xl text-sm text-slate-700">
              This output is not a diagnosis. Review it as a model estimate only
              and confirm all findings with qualified clinical review.
            </p>
          </div>

          <div className="min-w-60 rounded-2xl border border-white/70 bg-white/80 p-5">
            <div className="flex items-center justify-between text-xs font-semibold uppercase tracking-[0.2em] text-slate-500">
              <span>Model confidence</span>
              <span>{(result.confidence * 100).toFixed(1)}%</span>
            </div>
            <div className="mt-3 h-3 overflow-hidden rounded-full bg-slate-200">
              <div
                className={`h-full rounded-full transition-all duration-500 ${
                  isFibrosis ? "bg-rose-500" : "bg-emerald-500"
                }`}
                style={{ width: `${result.confidence * 100}%` }}
              />
            </div>
            <p className="mt-3 text-xs text-slate-500">
              Decision threshold: {(result.threshold * 100).toFixed(0)}%
              {result.cached ? " | Cached" : ""}
            </p>
          </div>
        </div>

        <div className="mt-6 grid gap-4 sm:grid-cols-2">
          {Object.entries(result.class_probabilities).map(([name, prob]) => (
            <div
              key={name}
              className="rounded-2xl border border-white/80 bg-white/90 px-5 py-4"
            >
              <p className="text-sm font-medium text-slate-600">{name}</p>
              <p className="mt-1 text-2xl font-semibold text-slate-950">
                {(prob * 100).toFixed(1)}%
              </p>
            </div>
          ))}
        </div>
      </section>

      <HeatmapPanel heatmapUrl={heatmapUrl} scanId={result.scan_id} />

      <div className="mt-8 flex flex-col gap-4 sm:flex-row">
        <a
          href={reportUrl}
          target="_blank"
          rel="noopener noreferrer"
          className="flex-1 rounded-full bg-sky-600 px-6 py-3 text-center font-semibold text-white transition hover:bg-sky-700"
        >
          Download PDF Report
        </a>
        <Link
          href="/upload"
          className="flex-1 rounded-full border border-slate-300 px-6 py-3 text-center font-semibold text-slate-700 transition hover:border-sky-300 hover:bg-sky-50 hover:text-sky-700"
        >
          Upload Another Image
        </Link>
      </div>
    </div>
  );
}
