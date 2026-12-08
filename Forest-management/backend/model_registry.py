"""
Central AI/ML Model Registry
============================
Provides clear, human-readable names, architectural descriptions, and resolved
filesystem paths for every model in the AETHER Forest Intelligence Platform.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

BACKEND_DIR = Path(__file__).resolve().parent
MODELS_DIR = BACKEND_DIR / "models"
DATA_DIR = BACKEND_DIR / "data"
PROJECT_ROOT = BACKEND_DIR.parent.parent

# ── Resolved Model File Paths ─────────────────────────────────────────────────
WILDFIRE_DETECTOR_WEIGHTS = MODELS_DIR / "wildfire_smoke_detector_sainet_v11.1.pt"
CONTEXT_DETECTOR_WEIGHTS = MODELS_DIR / "context_object_detector_yolov8n.pt"
SPREAD_RF_MODEL_PATH = MODELS_DIR / "spread_random_forest_ros.joblib"
SPREAD_XGB_MODEL_PATH = MODELS_DIR / "spread_xgboost_ros.json"
SPREAD_METRICS_PATH = MODELS_DIR / "spread_benchmark_metrics.json"
SPREAD_DATASET_PATH = DATA_DIR / "wildfire_spread_dataset.csv"

DEFORESTATION_UNET_WEIGHTS = (
    PROJECT_ROOT
    / "Forest Monitoring"
    / "AETHER-Deforestation"
    / "checkpoints"
    / "stage2b"
    / "best_model.pth"
)

# ── Human-Readable Model Catalog ──────────────────────────────────────────────
MODEL_CATALOG: List[Dict[str, Any]] = [
    {
        "id": "wildfire-smoke-detector",
        "display_name": "Wildfire & Smoke Vision Detector (SAINet v11.1)",
        "short_name": "SAINet v11.1",
        "architecture": "YOLO26m / SAINet v11.1",
        "task": "Real-time wildfire flame and smoke plume object detection",
        "classes": ["smoke", "fire"],
        "file": WILDFIRE_DETECTOR_WEIGHTS.name,
        "path": str(WILDFIRE_DETECTOR_WEIGHTS),
    },
    {
        "id": "situational-context-detector",
        "display_name": "Habitation & Context Object Detector (YOLOv8n)",
        "short_name": "YOLOv8n (COCO-80)",
        "architecture": "YOLOv8 Nano",
        "task": "Detects humans, vehicles, and animals to prioritize habitated zones in alerts",
        "classes": ["person", "car", "truck", "bus", "motorcycle", "cow", "horse", "dog", "bear"],
        "file": CONTEXT_DETECTOR_WEIGHTS.name,
        "path": str(CONTEXT_DETECTOR_WEIGHTS),
    },
    {
        "id": "spread-random-forest",
        "display_name": "Wildfire Spread Rate Predictor — Random Forest",
        "short_name": "Random Forest ROS",
        "architecture": "scikit-learn RandomForestRegressor (160 trees)",
        "task": "Predicts wildfire Rate of Spread (m/min) from weather, moisture & terrain",
        "file": SPREAD_RF_MODEL_PATH.name,
        "path": str(SPREAD_RF_MODEL_PATH),
    },
    {
        "id": "spread-xgboost",
        "display_name": "Wildfire Spread Rate Predictor — XGBoost",
        "short_name": "XGBoost ROS",
        "architecture": "XGBRegressor (220 boosted trees)",
        "task": "Non-linear residual spread velocity prediction across fuel & wind regimes",
        "file": SPREAD_XGB_MODEL_PATH.name,
        "path": str(SPREAD_XGB_MODEL_PATH),
    },
    {
        "id": "spread-hybrid-ca",
        "display_name": "H-AETHER-CA Hybrid Spread Propagation Engine",
        "short_name": "H-AETHER-CA Hybrid",
        "architecture": "Rothermel Physics Prior + RF + XGBoost + Anisotropic Cellular Automata",
        "task": "1h / 3h / 6h / 10h wildfire perimeter forecasting & Habitated Zone ETA",
        "file": "spread_service.py",
        "path": str(BACKEND_DIR / "services" / "spread_service.py"),
    },
    {
        "id": "deforestation-unet",
        "display_name": "Deforestation Canopy-Loss Segmenter (Early-Fusion U-Net)",
        "short_name": "Early-Fusion U-Net (Stage 2B)",
        "architecture": "6-Channel Bi-Temporal Early-Fusion U-Net",
        "task": "Pixel-level forest loss segmentation from Before/After satellite imagery",
        "file": DEFORESTATION_UNET_WEIGHTS.name,
        "path": str(DEFORESTATION_UNET_WEIGHTS),
    },
]


def get_model_catalog_status() -> List[Dict[str, Any]]:
    """Returns the model catalog enriched with on-disk availability."""
    out: List[Dict[str, Any]] = []
    for entry in MODEL_CATALOG:
        p = Path(entry["path"])
        out.append({
            **entry,
            "available_on_disk": p.exists(),
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2) if p.exists() else 0.0,
        })
    return out
