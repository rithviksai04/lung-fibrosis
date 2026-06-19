"use client";

import { useCallback, useEffect, useState, useTransition } from "react";
import Image from "next/image";
import { useRouter } from "next/navigation";
import { useDropzone } from "react-dropzone";

export default function UploadPage() {
  const router = useRouter();
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isPending, startTransition] = useTransition();

  const onDrop = useCallback((accepted: File[]) => {
    const f = accepted[0];
    if (!f) return;
    setFile(f);
    setError(null);
  }, []);

  useEffect(() => {
    if (!file || !file.type.startsWith("image/")) {
      setPreview((current) => {
        if (current) {
          URL.revokeObjectURL(current);
        }
        return null;
      });
      return;
    }

    const nextPreview = URL.createObjectURL(file);
    setPreview((current) => {
      if (current) {
        URL.revokeObjectURL(current);
      }
      return nextPreview;
    });

    return () => URL.revokeObjectURL(nextPreview);
  }, [file]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    onDropRejected: () => {
      setError("Please upload one valid PNG, JPG, or DICOM file under 50MB.");
    },
    accept: {
      "image/png": [".png"],
      "image/jpeg": [".jpg", ".jpeg"],
      "application/dicom": [".dcm"],
    },
    maxFiles: 1,
    maxSize: 50 * 1024 * 1024, // 50MB
  });

  const handleUpload = async () => {
    if (!file) return;

    setUploading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const uploadRes = await fetch("/api/scans/upload", {
        method: "POST",
        body: formData,
      });

      if (!uploadRes.ok) {
        const err = await uploadRes.json();
        throw new Error(err.detail || "Upload failed");
      }

      const { scan_id, scan_token } = (await uploadRes.json()) as {
        scan_id?: string;
        scan_token?: string;
      };
      if (!scan_id || !scan_token) {
        throw new Error("Upload completed without a usable scan token");
      }

      startTransition(() => {
        router.push(
          `/results/${encodeURIComponent(scan_id)}?token=${encodeURIComponent(scan_token)}`
        );
      });
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong");
    } finally {
      setUploading(false);
    }
  };

  const isBusy = uploading || isPending;

  return (
    <div className="mx-auto max-w-2xl px-6 py-16">
      <h1 className="mb-2 text-3xl font-bold text-slate-950">
        Upload Chest Imaging
      </h1>
      <p className="mb-2 text-slate-600">
        Upload a single DICOM image (`.dcm`) or a chest X-ray image (`.png`,
        `.jpg`, `.jpeg`) for research-only analysis.
      </p>
      <p id="upload-help" className="mb-8 text-sm text-amber-700">
        This tool is not validated for clinical diagnosis or full CT study
        interpretation.
      </p>

      <div
        {...getRootProps({
          role: "button",
          tabIndex: 0,
          "aria-label": "Upload a DICOM or chest X-ray image",
          "aria-describedby": "upload-help",
        })}
        className={`cursor-pointer rounded-3xl border-2 border-dashed p-12 text-center transition ${
          isDragActive
            ? "border-sky-500 bg-sky-50"
            : "border-slate-300 hover:border-sky-400 hover:bg-slate-50"
        }`}
      >
        <input {...getInputProps()} />
        {file ? (
          <div>
            {preview && (
              <Image
                src={preview}
                alt="Preview of the uploaded chest image"
                unoptimized
                width={320}
                height={320}
                className="mx-auto mb-4 max-h-48 w-auto rounded-2xl"
              />
            )}
            <p className="font-medium text-slate-950">{file.name}</p>
            <p className="text-sm text-slate-500">
              {(file.size / (1024 * 1024)).toFixed(2)} MB
            </p>
            <p className="mt-2 text-xs text-sky-700">
              Click or drag to replace
            </p>
          </div>
        ) : (
          <div>
            <div className="mb-3 text-4xl text-slate-400">+</div>
            <p className="font-medium text-slate-700">
              {isDragActive
                ? "Drop the file here"
                : "Drag & drop a scan, or click to browse"}
            </p>
            <p className="mt-1 text-sm text-slate-500">
              Supports: DICOM (.dcm), PNG, JPG &middot; Max 50MB
            </p>
          </div>
        )}
      </div>

      {error && (
        <div
          className="mt-4 rounded-2xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-700"
          role="alert"
        >
          {error}
        </div>
      )}

      <button
        onClick={handleUpload}
        disabled={!file || isBusy}
        className={`mt-6 w-full rounded-full px-6 py-3 font-semibold text-white transition ${
          !file || isBusy
            ? "cursor-not-allowed bg-slate-300"
            : "bg-sky-600 hover:bg-sky-700"
        }`}
      >
        {isBusy ? "Analyzing..." : "Analyze Image"}
      </button>

      {isBusy && (
        <p className="mt-3 text-center text-sm text-slate-500" aria-live="polite">
          Uploading, preprocessing, and running inference. This may take a few
          seconds.
        </p>
      )}
    </div>
  );
}
