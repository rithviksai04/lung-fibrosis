"""Pydantic request/response schemas."""

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    scan_id: str
    scan_token: str
    filename: str
    message: str


class PredictionResponse(BaseModel):
    scan_id: str
    prediction: str
    confidence: float
    class_probabilities: dict[str, float]
    threshold: float = 0.5
    cached: bool = False


class HeatmapResponse(BaseModel):
    scan_id: str
    heatmap_url: str
    prediction: str
    confidence: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    ready: bool
    details: dict[str, str | bool | int | None] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    detail: str
