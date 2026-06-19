import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

const siteUrl = process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000";

export const metadata: Metadata = {
  metadataBase: new URL(siteUrl),
  title: {
    default: "Lung Fibrosis Research Viewer",
    template: "%s | Lung Fibrosis Research Viewer",
  },
  description:
    "Research-only chest imaging review prototype for model predictions, Grad-CAM visualizations, and downloadable reports.",
  robots: {
    index: false,
    follow: false,
  },
  openGraph: {
    title: "Lung Fibrosis Research Viewer",
    description:
      "Research-only chest imaging review prototype for model predictions and explainability overlays.",
    url: siteUrl,
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full antialiased">
      <body className="min-h-full flex flex-col">
        <nav className="border-b border-slate-200 bg-white/95 backdrop-blur">
          <div className="mx-auto flex max-w-5xl items-center justify-between px-6 py-4">
            <Link href="/" className="text-xl font-bold text-slate-950">
              LungFibrosis<span className="text-sky-600">AI</span>
            </Link>
            <div className="flex gap-6 text-sm font-medium text-slate-600">
              <Link href="/upload" className="transition hover:text-sky-600">
                Upload Scan
              </Link>
              <Link href="/about" className="transition hover:text-sky-600">
                About
              </Link>
            </div>
          </div>
        </nav>

        <main className="flex-1">{children}</main>

        <footer className="border-t border-slate-200 bg-slate-50">
          <div className="mx-auto max-w-5xl px-6 py-4 text-center text-xs text-slate-500">
            <p className="mb-1 font-semibold text-amber-700">
              This tool is for research and educational purposes only. It is NOT
              a substitute for professional medical diagnosis.
            </p>
            <p>
              Current repository support is limited to single uploaded images and
              research reports, not full clinical workflows.
            </p>
          </div>
        </footer>
      </body>
    </html>
  );
}
