"""Report endpoint — generate PDF summary."""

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
from ..services.inference import predict
from ..services.report import generate_report
from ..services.storage import (
    get_heatmap_path,
    get_preprocessed_path,
    get_report_path,
    load_prediction,
    save_prediction,
)

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.get("/report/{scan_id}")
async def get_report(
    scan_id: str,
    _: dict = Depends(require_scan_access),
    model_context: ModelContext = Depends(get_model_context),
):
    """Generate and return a PDF report for a scan."""
    preprocessed_path = get_preprocessed_path(scan_id)
    if not preprocessed_path.exists():
        raise HTTPException(status_code=404, detail=f"Scan not found: {scan_id}")

    report_path = get_report_path(scan_id)
    if report_path.exists():
        return FileResponse(
            str(report_path), media_type="application/pdf",
            filename=f"fibrosis_report_{scan_id}.pdf",
        )

    image_array = np.load(preprocessed_path)

    result = load_prediction(scan_id)
    if result is None:
        async with model_context.lock:
            result = predict(model_context.model, image_array, model_context.device)
        save_prediction(scan_id, result)

    heatmap_path = get_heatmap_path(scan_id)
    if not heatmap_path.exists():
        async with model_context.lock:
            visualization, _, _ = generate_heatmap(
                model_context.model, image_array, model_context.device
            )
        save_heatmap(visualization, str(heatmap_path))

    generate_report(
        scan_id=scan_id,
        prediction=result["prediction"],
        confidence=result["confidence"],
        class_probabilities=result["class_probabilities"],
        heatmap_path=str(heatmap_path),
        output_path=str(report_path),
    )

    return FileResponse(
        str(report_path), media_type="application/pdf",
        filename=f"fibrosis_report_{scan_id}.pdf",
    )
