import { fetchBackend, proxyBackendResponse } from "@/lib/backend";

export const runtime = "nodejs";

function getScanToken(request: Request) {
  const url = new URL(request.url);
  return url.searchParams.get("scan_token") ?? url.searchParams.get("token");
}

export async function GET(
  request: Request,
  { params }: { params: Promise<{ id: string }> }
) {
  const { id } = await params;
  const scanToken = getScanToken(request);
  const query = scanToken
    ? `?scan_token=${encodeURIComponent(scanToken)}`
    : "";

  const upstream = await fetchBackend(`/heatmap/${encodeURIComponent(id)}${query}`, {
    cache: "no-store",
  });
  return proxyBackendResponse(upstream);
}
