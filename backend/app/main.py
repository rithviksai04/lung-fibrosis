"""
FastAPI application for lung fibrosis detection.

Run: uvicorn app.main:app --reload
Docs: http://localhost:8000/docs
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware

from .config import get_settings
from .routers import heatmap, predict, report, upload
from .schemas import HealthResponse
from .services.inference import load_model
from .services.storage import purge_expired_artifacts

settings = get_settings()
logger = logging.getLogger(__name__)


def configure_logging() -> None:
    """Set a consistent application log format."""
    level_name = settings.log_level.upper()
    level = getattr(logging, level_name, logging.INFO)
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load ML model at startup, release on shutdown."""
    configure_logging()
    app.state.settings = settings
    app.state.model = None
    app.state.device = None
    app.state.model_lock = asyncio.Lock()
    app.state.startup_error = None

    purge_expired_artifacts()

    try:
        model, device = load_model(weights_path=settings.model_weights)
        app.state.model = model
        app.state.device = device
        logger.info("Model loaded on %s", device)
    except Exception as exc:  # pragma: no cover - exercised via readiness checks
        app.state.startup_error = str(exc)
        logger.exception("Failed to initialize model runtime")

    yield
    logger.info("Shutting down API")


app = FastAPI(
    title=settings.api_title,
    description=settings.api_description,
    version=settings.api_version,
    lifespan=lifespan,
    docs_url="/docs" if settings.allow_docs else None,
    redoc_url="/redoc" if settings.allow_docs else None,
    openapi_url="/openapi.json" if settings.allow_docs else None,
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=settings.trusted_hosts or ["localhost", "127.0.0.1"],
)
app.add_middleware(GZipMiddleware, minimum_size=1024)

# CORS for Next.js frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.frontend_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(upload.router, tags=["Upload"])
app.include_router(predict.router, tags=["Prediction"])
app.include_router(heatmap.router, tags=["Heatmap"])
app.include_router(report.router, tags=["Report"])


@app.middleware("http")
async def request_context_middleware(request, call_next):
    """Attach request ids and write access logs."""
    request_id = request.headers.get(settings.request_id_header) or uuid.uuid4().hex
    request.state.request_id = request_id
    started_at = time.perf_counter()

    response = await call_next(request)

    duration_ms = (time.perf_counter() - started_at) * 1000
    response.headers[settings.request_id_header] = request_id
    logger.info(
        "%s %s -> %s in %.2fms [request_id=%s]",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
        request_id,
    )
    return response


@app.get("/health", response_model=HealthResponse)
async def health_check():
    model_loaded = hasattr(app.state, "model") and app.state.model is not None
    ready = model_loaded and not getattr(app.state, "startup_error", None)
    return HealthResponse(
        status="ok" if ready else "degraded",
        model_loaded=model_loaded,
        ready=ready,
        details={
            "environment": settings.app_env,
            "weights_present": settings.model_weights.exists(),
            "api_key_enabled": bool(settings.api_key),
            "startup_error": getattr(app.state, "startup_error", None),
        },
    )


@app.get("/health/live", response_model=HealthResponse)
async def liveness_check():
    model_loaded = hasattr(app.state, "model") and app.state.model is not None
    return HealthResponse(
        status="ok",
        model_loaded=model_loaded,
        ready=True,
        details={
            "environment": settings.app_env,
            "api_key_enabled": bool(settings.api_key),
        },
    )


@app.get("/health/ready", response_model=HealthResponse)
async def readiness_check():
    model_loaded = hasattr(app.state, "model") and app.state.model is not None
    ready = model_loaded and not getattr(app.state, "startup_error", None)
    return HealthResponse(
        status="ok" if ready else "degraded",
        model_loaded=model_loaded,
        ready=ready,
        details={
            "weights_present": settings.model_weights.exists(),
            "api_key_enabled": bool(settings.api_key),
            "startup_error": getattr(app.state, "startup_error", None),
        },
    )
