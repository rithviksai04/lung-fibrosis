"""Helpers for scan artifacts, metadata, and retention."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from ..config import get_settings

logger = logging.getLogger(__name__)

SCAN_METADATA_FILENAME = "scan.json"
PREDICTION_FILENAME = "prediction.json"
PREPROCESSED_FILENAME = "preprocessed.npy"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _isoformat(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat()


def _parse_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def create_scan_record(filename: str, suffix: str) -> tuple[str, str, Path]:
    """Create a new scan directory and return its id and access token."""
    settings = get_settings()

    for _ in range(10):
        scan_id = secrets.token_hex(8)
        scan_dir = settings.uploads_dir / scan_id
        if not scan_dir.exists():
            scan_dir.mkdir(parents=True, exist_ok=False)
            break
    else:
        raise RuntimeError("Unable to allocate a unique scan id")

    token = secrets.token_urlsafe(24)
    metadata = {
        "scan_id": scan_id,
        "filename": filename,
        "suffix": suffix,
        "created_at": _isoformat(_utcnow()),
        "token_hash": hashlib.sha256(token.encode("utf-8")).hexdigest(),
    }
    _write_json(scan_dir / SCAN_METADATA_FILENAME, metadata)
    return scan_id, token, scan_dir


def get_scan_dir(scan_id: str) -> Path:
    """Return the artifact directory for a scan id."""
    if not scan_id or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789" for char in scan_id.lower()):
        raise ValueError("Invalid scan id")
    return get_settings().uploads_dir / scan_id


def get_preprocessed_path(scan_id: str) -> Path:
    return get_scan_dir(scan_id) / PREPROCESSED_FILENAME


def get_prediction_path(scan_id: str) -> Path:
    return get_scan_dir(scan_id) / PREDICTION_FILENAME


def get_heatmap_path(scan_id: str) -> Path:
    return get_settings().results_dir / f"{scan_id}_heatmap.png"


def get_report_path(scan_id: str) -> Path:
    return get_settings().results_dir / f"{scan_id}_report.pdf"


def get_raw_path(scan_id: str, suffix: str) -> Path:
    return get_scan_dir(scan_id) / f"raw{suffix}"


def load_scan_metadata(scan_id: str) -> dict[str, Any] | None:
    """Load metadata for a scan if present."""
    try:
        metadata_path = get_scan_dir(scan_id) / SCAN_METADATA_FILENAME
    except ValueError:
        return None

    if not metadata_path.exists():
        return None

    try:
        return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Failed to load metadata for scan %s", scan_id)
        return None


def verify_scan_token(metadata: dict[str, Any], token: str) -> bool:
    """Verify a provided access token against stored metadata."""
    expected = metadata.get("token_hash")
    if not isinstance(expected, str):
        return False
    actual = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return hmac.compare_digest(expected, actual)


def load_prediction(scan_id: str) -> dict[str, Any] | None:
    """Load a cached prediction payload."""
    try:
        prediction_path = get_prediction_path(scan_id)
    except ValueError:
        return None

    if not prediction_path.exists():
        return None

    try:
        return json.loads(prediction_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning("Failed to load cached prediction for scan %s", scan_id)
        return None


def save_prediction(scan_id: str, payload: dict[str, Any]) -> None:
    """Persist a prediction payload beside the scan artifacts."""
    _write_json(get_prediction_path(scan_id), payload)


def purge_expired_artifacts() -> int:
    """Delete old uploads and generated files based on retention settings."""
    settings = get_settings()
    retention_hours = settings.artifact_retention_hours
    if retention_hours <= 0:
        return 0

    cutoff = _utcnow() - timedelta(hours=retention_hours)
    removed = 0

    for scan_dir in settings.uploads_dir.iterdir():
        if not scan_dir.is_dir():
            continue

        metadata_path = scan_dir / SCAN_METADATA_FILENAME
        created_at = None
        if metadata_path.exists():
            metadata = load_scan_metadata(scan_dir.name)
            created_at = _parse_datetime(
                metadata.get("created_at") if metadata else None
            )
        if created_at is None:
            created_at = datetime.fromtimestamp(
                scan_dir.stat().st_mtime, tz=timezone.utc
            )

        if created_at >= cutoff:
            continue

        scan_id = scan_dir.name
        shutil.rmtree(scan_dir, ignore_errors=True)
        get_heatmap_path(scan_id).unlink(missing_ok=True)
        get_report_path(scan_id).unlink(missing_ok=True)
        removed += 1

    if removed:
        logger.info("Purged %s expired scan artifact set(s)", removed)
    return removed


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
