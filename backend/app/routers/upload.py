"""Upload endpoint — accept DICOM or image files."""

from pathlib import Path

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request, UploadFile, status

from ..config import ALLOWED_EXTENSIONS
from ..dependencies import require_api_key
from ..schemas import UploadResponse
from ..services.preprocessing import preprocess_upload
from ..services.storage import (
    create_scan_record,
    get_raw_path,
    purge_expired_artifacts,
)

router = APIRouter(dependencies=[Depends(require_api_key)])


async def _read_upload(file: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    total_size = 0

    while True:
        chunk = await file.read(1024 * 1024)
        if not chunk:
            break
        total_size += len(chunk)
        if total_size > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"File too large. Max: {max_bytes // (1024 * 1024)}MB",
            )
        chunks.append(chunk)

    return b"".join(chunks)


@router.post("/upload", response_model=UploadResponse)
async def upload_scan(file: UploadFile, request: Request):
    """Upload a single DICOM image or chest image for analysis."""
    settings = request.app.state.settings
    purge_expired_artifacts()

    filename = file.filename or "upload.bin"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type: {suffix}. Allowed: {sorted(ALLOWED_EXTENSIONS)}",
        )

    contents = await _read_upload(file, settings.max_file_size_mb * 1024 * 1024)

    try:
        image_array = preprocess_upload(contents, filename)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Preprocessing failed: {exc}",
        ) from exc
    finally:
        await file.close()

    scan_id, scan_token, scan_dir = create_scan_record(filename=filename, suffix=suffix)
    np.save(scan_dir / "preprocessed.npy", image_array)

    if settings.store_raw_uploads:
        raw_path = get_raw_path(scan_id, suffix)
        raw_path.write_bytes(contents)

    return UploadResponse(
        scan_id=scan_id,
        scan_token=scan_token,
        filename=filename,
        message="Scan uploaded and preprocessed successfully",
    )
