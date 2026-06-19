import { fetchBackend, proxyBackendResponse } from "@/lib/backend";

export const runtime = "nodejs";

export async function POST(request: Request) {
  const formData = await request.formData();
  const upstream = await fetchBackend("/upload", {
    method: "POST",
    body: formData,
    cache: "no-store",
  });
  return proxyBackendResponse(upstream);
}
