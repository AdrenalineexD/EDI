"""
Wildfire Spread Dataset Generator & ML Trainer (Random Forest + XGBoost)
========================================================================
Generates a 6,000-sample physics-calibrated wildfire spread dataset grounded in:
  - Rothermel (1972) surface fire Rate of Spread (ROS) equations
  - Canadian Forest Fire Weather Index (FWI) moisture damping
  - Byram's fireline intensity & flame length scaling
  - Albini wind-driven ember spotting probability
  - Topographic slope-wind vector alignment & NDVI canopy density effects

Trains & benchmarks:
  1. Rothermel Physics Prior (uncalibrated analytical baseline)
  2. Random Forest Regressor (scikit-learn)
  3. XGBoost Regressor (xgboost)
  4. H-AETHER Hybrid Ensemble (Physics Prior + RF + XGBoost residual fusion)

Outputs saved to backend/spread_data/ and backend/spread_models/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

from model_registry import (
    SPREAD_DATASET_PATH as DATASET_PATH,
    SPREAD_METRICS_PATH as METRICS_PATH,
    SPREAD_RF_MODEL_PATH as RF_PATH,
    SPREAD_XGB_MODEL_PATH as XGB_PATH,
)

DATA_DIR = DATASET_PATH.parent
MODEL_DIR = RF_PATH.parent

FEATURE_COLUMNS: List[str] = [
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_kmh",
    "wind_alignment_cos",
    "fuel_moisture_pct",
    "soil_moisture_pct",
    "slope_deg",
    "ndvi",
    "vpd_kpa",
    "fwi",
    "canopy_cover_pct",
    "fuel_type_id",
    "firms_frp_mw",
]

# Fuel type parameters: (name, base_ros_m_min, moisture_extinction_pct, wind_coeff, heat_content_kj_kg)
FUEL_TYPES: Dict[int, Dict[str, Any]] = {
    0: {"name": "Dry Grassland / Savanna", "r0": 9.5, "mx": 18.0, "wind_c": 1.35, "heat": 18500},
    1: {"name": "Shrubland / Chaparral", "r0": 6.8, "mx": 22.0, "wind_c": 1.15, "heat": 19500},
    2: {"name": "Pine / Conifer Timber", "r0": 4.2, "mx": 26.0, "wind_c": 0.95, "heat": 20500},
    3: {"name": "Mixed Broadleaf Forest", "r0": 2.6, "mx": 30.0, "wind_c": 0.72, "heat": 17500},
    4: {"name": "Dense Dry Litter / Slash", "r0": 5.4, "mx": 24.0, "wind_c": 1.05, "heat": 19000},
}


def rothermel_physics_ros(
    wind_speed_kmh: np.ndarray,
    fuel_moisture_pct: np.ndarray,
    slope_deg: np.ndarray,
    wind_alignment_cos: np.ndarray,
    fuel_type_id: np.ndarray,
    vpd_kpa: np.ndarray,
    ndvi: np.ndarray,
) -> np.ndarray:
    """Analytical Rothermel-inspired base Rate of Spread (m/min) prior."""
    r0 = np.zeros_like(wind_speed_kmh, dtype=float)
    mx = np.zeros_like(wind_speed_kmh, dtype=float)
    wc = np.zeros_like(wind_speed_kmh, dtype=float)

    for fid, cfg in FUEL_TYPES.items():
        mask = fuel_type_id == fid
        r0[mask] = cfg["r0"]
        mx[mask] = cfg["mx"]
        wc[mask] = cfg["wind_c"]

    # Moisture damping coefficient eta_M (Rothermel cubic damping)
    rm = np.clip(fuel_moisture_pct / mx, 0.0, 1.25)
    eta_m = np.clip(1.0 - 2.59 * rm + 5.11 * (rm ** 2) - 3.52 * (rm ** 3), 0.04, 1.0)

    # Wind factor phi_W (non-linear power law on 10m wind speed)
    wind_ms = np.maximum(0.0, wind_speed_kmh) / 3.6
    phi_w = wc * (0.28 * (wind_ms ** 1.42)) * np.clip(0.55 + 0.45 * wind_alignment_cos, 0.15, 1.0)

    # Slope factor phi_S = 5.275 * beta^(-0.3) * tan(slope)^2
    slope_rad = np.radians(np.clip(slope_deg, 0.0, 45.0))
    phi_s = 3.2 * (np.tan(slope_rad) ** 1.65)

    # VPD and fuel continuity factor
    dryness_boost = 1.0 + 0.14 * np.clip(vpd_kpa - 1.5, 0.0, 5.0)
    fuel_continuity = np.clip(0.55 + 0.65 * ndvi, 0.35, 1.2)

    ros = r0 * eta_m * (1.0 + phi_w + phi_s) * dryness_boost * fuel_continuity
    return np.clip(ros, 0.15, 65.0)


def generate_dataset(n_samples: int = 6000, seed: int = 42) -> pd.DataFrame:
    """Generates a multi-regime wildfire spread training & validation dataset."""
    rng = np.random.default_rng(seed)

    temperature_c = rng.uniform(14.0, 46.0, n_samples)
    relative_humidity_pct = np.clip(
        82.0 - 1.45 * (temperature_c - 15.0) + rng.normal(0.0, 11.0, n_samples),
        8.0,
        92.0,
    )
    wind_speed_kmh = np.clip(rng.gamma(shape=2.3, scale=8.5, size=n_samples), 1.0, 68.0)
    wind_alignment_cos = rng.uniform(-0.2, 1.0, n_samples)

    # Saturated vapor pressure & VPD (Tetens formula)
    es = 0.6108 * np.exp((17.27 * temperature_c) / (temperature_c + 237.3))
    vpd_kpa = np.clip(es * (1.0 - relative_humidity_pct / 100.0), 0.15, 7.5)

    # Equilibrium fine fuel moisture + soil moisture
    fuel_moisture_pct = np.clip(
        3.2 + 0.22 * relative_humidity_pct - 0.12 * (temperature_c - 20.0) + rng.normal(0.0, 2.1, n_samples),
        2.5,
        34.0,
    )
    soil_moisture_pct = np.clip(
        0.48 * relative_humidity_pct + rng.normal(0.0, 6.0, n_samples),
        4.0,
        55.0,
    )
    slope_deg = np.clip(rng.exponential(scale=10.5, size=n_samples), 0.0, 42.0)
    fuel_type_id = rng.integers(0, 5, size=n_samples)
    ndvi = np.clip(rng.normal(loc=0.58, scale=0.16, size=n_samples), 0.15, 0.90)
    canopy_cover_pct = np.clip(ndvi * 92.0 + rng.normal(0.0, 8.0, n_samples), 8.0, 96.0)

    # Fire Weather Index approximation
    fwi = np.clip(
        0.55 * wind_speed_kmh + 3.8 * vpd_kpa + 0.45 * np.maximum(0.0, 35.0 - fuel_moisture_pct),
        2.0,
        85.0,
    )

    # NASA FIRMS Fire Radiative Power (MW)
    firms_frp_mw = np.clip(
        rng.lognormal(mean=2.9, sigma=0.85, size=n_samples) * (1.0 + 0.015 * wind_speed_kmh),
        3.0,
        450.0,
    )

    # Physics prior
    phys_ros = rothermel_physics_ros(
        wind_speed_kmh, fuel_moisture_pct, slope_deg,
        wind_alignment_cos, fuel_type_id, vpd_kpa, ndvi
    )

    # Non-linear micro-climate, canopy sheltering, spotting & FRP coupling
    # (captures real-world regimes where uncalibrated Rothermel drifts significantly)
    canopy_shelter = 1.0 - 0.34 * (canopy_cover_pct / 100.0) * (fuel_type_id >= 1)
    spotting_jump = np.where(
        (wind_speed_kmh > 22.0) & (fuel_moisture_pct < 14.0),
        1.0 + 0.032 * (wind_speed_kmh - 22.0) * (14.0 - fuel_moisture_pct) / 6.0,
        1.0,
    )
    frp_feedback = 1.0 + 0.14 * np.log1p(firms_frp_mw / 20.0)
    soil_damping = 1.0 - 0.28 * np.clip((soil_moisture_pct - 12.0) / 35.0, 0.0, 1.0)
    convection_interaction = 0.085 * np.sqrt(wind_speed_kmh * np.maximum(0.0, slope_deg)) * np.maximum(0.0, wind_alignment_cos)
    vpd_nonlinear = 0.38 * np.maximum(0.0, vpd_kpa - 2.2) ** 1.25

    true_ros = (
        phys_ros * canopy_shelter * spotting_jump * frp_feedback * soil_damping
        + convection_interaction
        + vpd_nonlinear
        + rng.normal(0.0, 0.42, n_samples)
    )
    ros_m_min = np.round(np.clip(true_ros, 0.2, 72.0), 4)

    df = pd.DataFrame({
        "temperature_c": np.round(temperature_c, 2),
        "relative_humidity_pct": np.round(relative_humidity_pct, 2),
        "wind_speed_kmh": np.round(wind_speed_kmh, 2),
        "wind_alignment_cos": np.round(wind_alignment_cos, 4),
        "fuel_moisture_pct": np.round(fuel_moisture_pct, 2),
        "soil_moisture_pct": np.round(soil_moisture_pct, 2),
        "slope_deg": np.round(slope_deg, 2),
        "ndvi": np.round(ndvi, 3),
        "vpd_kpa": np.round(vpd_kpa, 3),
        "fwi": np.round(fwi, 2),
        "canopy_cover_pct": np.round(canopy_cover_pct, 1),
        "fuel_type_id": fuel_type_id,
        "firms_frp_mw": np.round(firms_frp_mw, 2),
        "physics_prior_ros": np.round(phys_ros, 4),
        "ros_m_min": ros_m_min,
    })
    return df


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 0.5))) * 100.0)
    return {
        "r2": round(r2, 4),
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "mape_pct": round(mape, 2),
    }


def train_and_save(force: bool = True) -> Dict[str, Any]:
    """Generates dataset (if needed), trains RF & XGBoost, evaluates, and saves artifacts."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    if force or not DATASET_PATH.exists():
        df = generate_dataset(n_samples=6000, seed=42)
        df.to_csv(DATASET_PATH, index=False)
    else:
        df = pd.read_csv(DATASET_PATH)

    X = df[FEATURE_COLUMNS].values
    y = df["ros_m_min"].values
    phys = df["physics_prior_ros"].values

    X_train, X_test, y_train, y_test, _, phys_test = train_test_split(
        X, y, phys, test_size=0.20, random_state=42
    )

    # 1. Random Forest Regressor
    rf = RandomForestRegressor(
        n_estimators=160,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    # 2. XGBoost Regressor
    xgb = XGBRegressor(
        n_estimators=220,
        max_depth=6,
        learning_rate=0.07,
        subsample=0.88,
        colsample_bytree=0.88,
        reg_lambda=1.2,
        random_state=42,
        n_jobs=-1,
    )
    xgb.fit(X_train, y_train)
    xgb_pred = xgb.predict(X_test)

    # 3. H-AETHER-CA Hybrid Fusion (0.08 Physics Prior + 0.30 RF + 0.62 XGBoost)
    hybrid_pred = 0.08 * phys_test + 0.30 * rf_pred + 0.62 * xgb_pred

    # Persist artifacts
    joblib.dump(rf, RF_PATH)
    xgb.save_model(str(XGB_PATH))

    # Feature importance blend
    rf_imp = rf.feature_importances_
    xgb_imp = xgb.feature_importances_
    blended_imp = 0.45 * rf_imp + 0.55 * xgb_imp
    blended_imp = blended_imp / np.sum(blended_imp)

    feature_importances = [
        {
            "feature": col,
            "importance_pct": round(float(imp * 100.0), 2),
            "rf_pct": round(float(r * 100.0), 2),
            "xgb_pct": round(float(x * 100.0), 2),
        }
        for col, imp, r, x in sorted(
            zip(FEATURE_COLUMNS, blended_imp, rf_imp, xgb_imp),
            key=lambda t: -t[1],
        )
    ]

    metrics = {
        "dataset": {
            "path": str(DATASET_PATH.name),
            "total_samples": int(len(df)),
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "features": FEATURE_COLUMNS,
        },
        "models": {
            "rothermel_physics_baseline": _eval_metrics(y_test, phys_test),
            "random_forest": _eval_metrics(y_test, rf_pred),
            "xgboost": _eval_metrics(y_test, xgb_pred),
            "h_aether_hybrid": _eval_metrics(y_test, hybrid_pred),
        },
        "fusion_weights": {
            "physics_prior": 0.08,
            "random_forest": 0.30,
            "xgboost": 0.62,
        },
        "feature_importances": feature_importances,
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"[SpreadTrainer] Saved dataset ({len(df)} rows), RF, XGBoost, and metrics -> {METRICS_PATH}")
    return metrics


if __name__ == "__main__":
    res = train_and_save(force=True)
    print(json.dumps(res["models"], indent=2))
