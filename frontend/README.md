# Frontend

Next.js 16 App Router frontend for the lung fibrosis research viewer.

## Runtime model

- Internal server-side backend API base URL: `API_INTERNAL_URL`
- Optional backend API key for server-side proxying: `BACKEND_API_KEY`
- Optional backend API key header name: `BACKEND_API_KEY_HEADER` (defaults to `X-API-Key`)
- Site URL for metadata: `NEXT_PUBLIC_SITE_URL`

The results route is server-rendered and expects a per-scan token in the query string. Uploads receive this token from the backend and redirect to:

```text
/results/{scan_id}?token={scan_token}
```

## Commands

```bash
npm run dev
npm run lint
npm run typecheck
npm run build
```

## Notes

- `next/link` is used for app navigation.
- `next/image` is used where it is appropriate for result rendering.
- Browser requests go through Next.js route handlers under `/api/scans/*`; the browser does not need direct access to the backend API key.
- Security headers are configured in [`next.config.ts`](/home/jitheswar/Lung-Phribosis/frontend/next.config.ts).
- The app is intentionally marked `noindex` via App Router metadata/robots handling because the project is research-only.
