"""Application configuration."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed environment-backed settings."""

    model_config = SettingsConfigDict(
        env_prefix="LUNG_FIBROSIS_",
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: Literal["development", "test", "production"] = "development"
    api_title: str = "Lung Fibrosis Detection API"
    api_description: str = (
        "Binary classification of lung fibrosis from uploaded chest imaging. "
        "Research and educational use only."
    )
    api_version: str = "0.2.0"
    log_level: str = "INFO"
    allow_docs: bool = True
    api_key: str | None = None
    api_key_header: str = "X-API-Key"

    weights_dir: Path = BASE_DIR / "weights"
    uploads_dir: Path = BASE_DIR / "uploads"
    results_dir: Path = BASE_DIR / "results"
    model_weights: Path = BASE_DIR / "weights" / "best.pth"

    num_classes: int = 2
    class_names: tuple[str, ...] = ("Normal", "Fibrosis")
    image_size: int = 224

    allowed_extensions: tuple[str, ...] = (".dcm", ".png", ".jpg", ".jpeg")
    max_file_size_mb: int = 50
    store_raw_uploads: bool = False
    artifact_retention_hours: int = 24

    frontend_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:3000"]
    )
    trusted_hosts: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "testserver"]
    )
    request_id_header: str = "X-Request-ID"

    @field_validator("api_key", mode="before")
    @classmethod
    def normalize_api_key(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("frontend_origins", "trusted_hosts", mode="before")
    @classmethod
    def parse_list_setting(cls, value: Any) -> Any:
        """Allow JSON arrays or comma-separated env var values."""
        if value is None or isinstance(value, list):
            return value
        if isinstance(value, tuple):
            return list(value)
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return []
            if stripped.startswith("["):
                parsed = json.loads(stripped)
                if isinstance(parsed, list):
                    return parsed
            return [item.strip() for item in stripped.split(",") if item.strip()]
        return value

    def ensure_directories(self) -> None:
        for directory in (self.weights_dir, self.uploads_dir, self.results_dir):
            directory.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.ensure_directories()
    return settings


settings = get_settings()

WEIGHTS_DIR = settings.weights_dir
UPLOADS_DIR = settings.uploads_dir
RESULTS_DIR = settings.results_dir

MODEL_WEIGHTS = settings.model_weights
NUM_CLASSES = settings.num_classes
CLASS_NAMES = list(settings.class_names)
IMAGE_SIZE = settings.image_size

ALLOWED_EXTENSIONS = set(settings.allowed_extensions)
MAX_FILE_SIZE_MB = settings.max_file_size_mb
FRONTEND_ORIGIN = settings.frontend_origins[0] if settings.frontend_origins else ""
