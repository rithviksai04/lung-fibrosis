"use client";

import Image from "next/image";
import { useState } from "react";

interface HeatmapPanelProps {
  heatmapUrl: string;
  scanId: string;
}

export default function HeatmapPanel({
  heatmapUrl,
  scanId,
}: HeatmapPanelProps) {
  const [showHeatmap, setShowHeatmap] = useState(false);

  return (
    <section
      className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
      aria-labelledby="heatmap-heading"
    >
      <div className="mb-4 flex items-center justify-between gap-4">
        <div>
          <h2 id="heatmap-heading" className="text-lg font-semibold text-slate-950">
            Grad-CAM Heatmap
          </h2>
          <p className="mt-1 text-sm text-slate-600">
            Supportive visualization only. It does not prove disease location or
            clinical causality.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setShowHeatmap((value) => !value)}
          className="rounded-full border border-slate-300 px-4 py-2 text-sm font-medium text-slate-700 transition hover:border-sky-300 hover:bg-sky-50 hover:text-sky-700"
          aria-expanded={showHeatmap}
          aria-controls="heatmap-image"
        >
          {showHeatmap ? "Hide" : "Show"} Heatmap
        </button>
      </div>

      {showHeatmap ? (
        <div
          id="heatmap-image"
          className="relative mx-auto aspect-square w-full max-w-md overflow-hidden rounded-2xl border border-slate-200 bg-slate-50"
        >
          <Image
            src={heatmapUrl}
            alt={`Grad-CAM heatmap for scan ${scanId}`}
            fill
            unoptimized
            sizes="(max-width: 768px) 100vw, 448px"
            className="object-contain"
          />
        </div>
      ) : (
        <p className="text-sm text-slate-500">
          Reveal the heatmap to inspect which image regions contributed most to
          the model output.
        </p>
      )}
    </section>
  );
}
