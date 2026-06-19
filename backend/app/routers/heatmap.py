"""Heatmap endpoint — generate Grad-CAM overlay."""

import numpy as np
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse

from ..dependencies import (
    ModelContext,
    get_model_context,
    require_api_key,
    require_scan_access,
)
from ..services.gradcam import generate_heatmap, save_heatmap
from ..services.storage import get_heatmap_path, get_preprocessed_path

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("/heatmap/{scan_id}")
async def get_heatmap(
    scan_id: str,
    _: dict = Depends(require_scan_access),
    model_context: ModelContext = Depends(get_model_context),
):
    """Generate and return Grad-CAM heatmap for a scan."""
    preprocessed_path = get_preprocessed_path(scan_id)
    if not preprocessed_path.exists():
        raise HTTPException(status_code=404, detail=f"Scan not found: {scan_id}")

    heatmap_path = get_heatmap_path(scan_id)
    if not heatmap_path.exists():
        image_array = np.load(preprocessed_path)
        async with model_context.lock:
            visualization, _, _ = generate_heatmap(
                model_context.model, image_array, model_context.device
            )
        save_heatmap(visualization, str(heatmap_path))

    return FileResponse(
        str(heatmap_path),
        media_type="image/png",
        filename=f"{scan_id}_heatmap.png",
    )
