import "server-only";

import { PredictionResult } from "./api";

const DEFAULT_BACKEND_API_URL = "http://localhost:8000";
const DEFAULT_API_KEY_HEADER = "X-API-Key";

function normalizeBaseUrl(value: string | undefined) {
  return (value ?? DEFAULT_BACKEND_API_URL).replace(/\/$/, "");
}

export function getBackendApiUrl() {
  return normalizeBaseUrl(
    process.env.API_INTERNAL_URL ?? process.env.NEXT_PUBLIC_API_URL
  );
}

export function getBackendApiKeyHeader() {
  return process.env.BACKEND_API_KEY_HEADER ?? DEFAULT_API_KEY_HEADER;
}

export function buildBackendHeaders(headers?: HeadersInit) {
  const result = new Headers(headers);
  const apiKey = process.env.BACKEND_API_KEY;
  if (apiKey) {
    result.set(getBackendApiKeyHeader(), apiKey);
  }
  return result;
}

export async function fetchBackend(pathname: string, init?: RequestInit) {
  const response = await fetch(`${getBackendApiUrl()}${pathname}`, {
    ...init,
    headers: buildBackendHeaders(init?.headers),
  });
  return response;
}

export async function fetchPrediction(
  scanId: string,
  scanToken: string
): Promise<PredictionResult> {
  const response = await fetchBackend(
    `/predict?scan_id=${encodeURIComponent(scanId)}&scan_token=${encodeURIComponent(scanToken)}`,
    {
      method: "POST",
      cache: "no-store",
    }
  );

  if (!response.ok) {
    let detail = "Failed to load prediction";
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload.detail) {
        detail = payload.detail;
      }
    } catch {}

    throw new Error(detail);
  }

  return (await response.json()) as PredictionResult;
}

export function proxyBackendResponse(upstream: Response) {
  const headers = new Headers();
  const copiedHeaders = [
    "cache-control",
    "content-disposition",
    "content-length",
    "content-type",
  ];

  for (const headerName of copiedHeaders) {
    const value = upstream.headers.get(headerName);
    if (value) {
      headers.set(headerName, value);
    }
  }

  return new Response(upstream.body, {
    status: upstream.status,
    headers,
  });
}
