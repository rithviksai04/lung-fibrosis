"""Prediction endpoint — run model inference."""

import numpy as np
from fastapi import APIRouter, Depends, HTTPException

from ..dependencies import (
    ModelContext,
    get_model_context,
    require_api_key,
    require_scan_access,
)
from ..schemas import PredictionResponse
from ..services.inference import predict
from ..services.storage import get_preprocessed_path, load_prediction, save_prediction

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.post("/predict", response_model=PredictionResponse)
async def predict_scan(
    scan_id: str,
    _: dict = Depends(require_scan_access),
    model_context: ModelContext = Depends(get_model_context),
):
    """Run inference on an uploaded scan."""
    cached_prediction = load_prediction(scan_id)
    if cached_prediction is not None:
        return PredictionResponse(scan_id=scan_id, **cached_prediction, cached=True)

    preprocessed_path = get_preprocessed_path(scan_id)
    if not preprocessed_path.exists():
        raise HTTPException(status_code=404, detail=f"Scan not found: {scan_id}")

    image_array = np.load(preprocessed_path)
    async with model_context.lock:
        result = predict(model_context.model, image_array, model_context.device)
    save_prediction(scan_id, result)

    return PredictionResponse(scan_id=scan_id, **result)
