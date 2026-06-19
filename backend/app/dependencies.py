"""Common FastAPI dependencies."""

from __future__ import annotations

import asyncio
import hmac
from dataclasses import dataclass
from typing import Any

from fastapi import Header, HTTPException, Query, Request, status

from .services.storage import load_scan_metadata, verify_scan_token


@dataclass(frozen=True)
class ModelContext:
    """Shared runtime state for model-backed routes."""

    model: Any
    device: Any
    lock: asyncio.Lock


def get_model_context(request: Request) -> ModelContext:
    """Return the loaded model context or fail fast if startup failed."""
    model = getattr(request.app.state, "model", None)
    device = getattr(request.app.state, "device", None)
    lock = getattr(request.app.state, "model_lock", None)

    if model is None or device is None or lock is None:
        startup_error = getattr(request.app.state, "startup_error", None)
        detail = "Model is not ready"
        if startup_error:
            detail = f"{detail}: {startup_error}"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        )

    return ModelContext(model=model, device=device, lock=lock)


def require_api_key(request: Request) -> None:
    """Optionally require a shared API key for backend access."""
    settings = request.app.state.settings
    expected_key = settings.api_key
    if not expected_key:
        return

    provided_key = request.headers.get(settings.api_key_header)
    if provided_key and hmac.compare_digest(provided_key, expected_key):
        return

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Valid API key required",
    )


def require_scan_access(
    scan_id: str,
    scan_token: str | None = Query(default=None),
    x_scan_token: str | None = Header(default=None, alias="X-Scan-Token"),
) -> dict[str, Any]:
    """Authorize access to scan artifacts with a per-upload token."""
    metadata = load_scan_metadata(scan_id)
    if metadata is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Scan not found")

    token = scan_token or x_scan_token
    if not token or not verify_scan_token(metadata, token):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Valid scan token required",
        )

    return metadata
