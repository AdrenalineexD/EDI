"""
Unified Router Bridge for AETHER-Deforestation Stage 2B U-Net
=============================================================
Exposes the AETHER-Deforestation REST endpoints (/health, /api/v1/model,
/api/v1/deforestation/analyze, /api/v1/deforestation/predict-mask,
/api/v1/deforestation/mask/{mask_id}) directly inside the main FastAPI server
on port 8000 so Wildfire + Spread + Deforestation all run together.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path
from fastapi import APIRouter, File, HTTPException, Response, UploadFile, status
from fastapi.responses import FileResponse

AETHER_ROOT = (
    Path(__file__).resolve().parent.parent.parent.parent
    / "Forest Monitoring"
    / "AETHER-Deforestation"
)

_aether_available = False
_aether_error = ""

if AETHER_ROOT.exists():
    if str(AETHER_ROOT) not in sys.path:
        sys.path.insert(0, str(AETHER_ROOT))
    try:
        from backend.config import MASK_OUTPUT_DIR  # type: ignore
        from backend.schemas import (  # type: ignore
            DeforestationAnalysisResponse,
            HealthResponse,
            ModelInfoResponse,
        )
        from backend.services.inference_service import InferenceService  # type: ignore
        from backend.services.model_service import get_model_service  # type: ignore
        _aether_available = True
    except Exception as exc:
        _aether_error = str(exc)
else:
    _aether_error = f"AETHER-Deforestation directory not found at {AETHER_ROOT}"

router = APIRouter(tags=["Deforestation U-Net"])


def init_deforestation_model() -> bool:
    """Loads the locked Stage 2B U-Net model if available."""
    if not _aether_available:
        print(f"[Deforestation] Unavailable: {_aether_error}")
        return False
    try:
        ms = get_model_service()
        if not ms.loaded:
            ms.load_model()
        return ms.loaded
    except Exception as exc:
        print(f"[Deforestation] Startup model load error: {exc}")
        return False


@router.get("/health", response_model=HealthResponse if _aether_available else None)
async def deforestation_health():
    if not _aether_available:
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "model_integrity": "FAIL",
            "model": "Stage2B-EarlyFusion-U-Net",
            "threshold": 0.25,
            "device": "none",
            "detail": _aether_error,
        }
    ms = get_model_service()
    info = ms.get_info()
    healthy = bool(info["model_loaded"] and info["integrity_verified"])
    return {
        "status": "healthy" if healthy else "unhealthy",
        "model_loaded": info["model_loaded"],
        "model_integrity": "PASS" if info["integrity_verified"] else "FAIL",
        "model": "Stage2B-EarlyFusion-U-Net",
        "threshold": info["threshold"],
        "device": info["device"],
    }


@router.get("/api/v1/model")
async def get_deforestation_model_info():
    if not _aether_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Deforestation module unavailable: {_aether_error}",
        )
    ms = get_model_service()
    if not ms.loaded:
        ms.load_model()
    return ms.get_info()


@router.post("/api/v1/deforestation/analyze")
async def analyze_deforestation(
    before_image: UploadFile = File(..., description="Before satellite image (480x480 RGB)"),
    after_image: UploadFile = File(..., description="After satellite image (480x480 RGB)"),
):
    if not _aether_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Deforestation module unavailable: {_aether_error}",
        )
    ms = get_model_service()
    if not ms.loaded:
        ms.load_model()
    return await InferenceService.process_analysis_request(before_image, after_image)


@router.post("/api/v1/deforestation/predict-mask")
async def predict_deforestation_mask(
    before_image: UploadFile = File(..., description="Before satellite image (480x480 RGB)"),
    after_image: UploadFile = File(..., description="After satellite image (480x480 RGB)"),
):
    if not _aether_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Deforestation module unavailable: {_aether_error}",
        )
    ms = get_model_service()
    if not ms.loaded:
        ms.load_model()
    png_bytes, mask_id, summary = await InferenceService.process_predict_mask_request(
        before_image, after_image
    )
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={
            "X-Mask-ID": mask_id,
            "X-Deforestation-Pixels": str(summary["predicted_pixels"]),
            "X-Deforestation-Percent": str(summary["predicted_percentage"]),
        },
    )


@router.get("/api/v1/deforestation/mask/{mask_id}")
async def get_deforestation_mask(mask_id: str):
    if not _aether_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Deforestation module unavailable.",
        )
    if not re.match(r"^mask_[a-f0-9]{12}\.png$", mask_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid mask ID format.",
        )
    file_path = (MASK_OUTPUT_DIR / mask_id).resolve()
    if not file_path.exists() or not str(file_path).startswith(str(MASK_OUTPUT_DIR.resolve())):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Requested mask image not found.",
        )
    return FileResponse(file_path, media_type="image/png")
