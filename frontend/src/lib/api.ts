export interface PredictionResult {
  scan_id: string;
  prediction: string;
  confidence: number;
  class_probabilities: Record<string, number>;
  threshold: number;
  cached: boolean;
}

function appendScanToken(pathname: string, scanToken: string) {
  const separator = pathname.includes("?") ? "&" : "?";
  return `${pathname}${separator}scan_token=${encodeURIComponent(scanToken)}`;
}

export function buildHeatmapUrl(scanId: string, scanToken: string) {
  return appendScanToken(`/api/scans/${encodeURIComponent(scanId)}/heatmap`, scanToken);
}

export function buildReportUrl(scanId: string, scanToken: string) {
  return appendScanToken(`/api/scans/${encodeURIComponent(scanId)}/report`, scanToken);
}
