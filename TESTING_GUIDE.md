# 🧪 Complete Testing & Understanding Guide

This guide explains how every part of the **AETHER Forest Monitoring & Wildfire Management System** works and how to test it both **via automated tests** and **interactively through the Web UI**.

---

## 1. System Architecture at a Glance

Running **two** processes powers the entire platform:

| Service | Command | Port | What It Serves |
| :--- | :--- | :---: | :--- |
| **Unified FastAPI Backend** | `python Forest-management/backend/main.py` | `8000` | SAINet v11.1 + YOLOv8n inference, Habitation Priority Alerts, WebSockets, Wildfire Spread Propagation (RF + XGBoost + Open-Meteo + NASA FIRMS), **and** AETHER Deforestation Stage 2B U-Net |
| **React + Vite Frontend** | `npm run dev --prefix "Forest Monitoring" -- --host` | `5173` | All 12 dashboard pages (proxies `/api`, `/health`, `/ws` to port `8000`) |

---

## 2. Automated End-to-End Test Suite

Run the automated backend test suite (tests **SAINet v11.1**, **YOLOv8n**, **Habitation Escalation & Security/Citizen Alerts**, **Wildfire Spread 1h/3h/6h/10h**, **Open-Meteo & NASA FIRMS**, and **Deforestation Stage 2B U-Net**):

```powershell
python "Forest-management\backend\tests\test_system.py"
```

Run the frontend unit & build checks:

```powershell
cd "Forest Monitoring"
npm test
npm run build
```

---

## 3. Manual / Interactive Testing Walkthrough

### A. Wildfire + Smoke Detection (`SAINet v11.1`) & Situational Context (`YOLOv8n`)
1. Open **[http://localhost:5173/command-center](http://localhost:5173/command-center)**.
2. Verify the top-right badge reads **`BACKEND LIVE`**.
3. **Test with Simulation:**
   - Click **`Run Simulation`**.
   - Watch **Live Detections** draw bounding boxes for `smoke`, `fire`, `person`, `car`, and `dog`.
   - Watch **Incidents** flag **`HABITATED`** and **Backend Alerts** dispatch priority alerts to **`SECURITY`**, **`FIREFIGHTER`**, **`EMERGENCY_OPERATOR`**, **`FOREST_OFFICIAL`**, and **`CITIZEN`** with YOLOv8n context counts (`1× person, 1× car, 1× dog`).
4. **Test with Real Images:**
   - Select **`Zone: Habitated Sector (19.076, 72.878)`** or **`Zone: Deep Wildland (21.350, 77.450)`**.
   - Click **`Test Frame (SAINet+YOLO)`** and upload any wildfire/smoke image (especially one with people, cars, or animals!).
   - Compare the **Habitation Score** and **Alert Priority** between a habitated zone vs deep wildland!

### B. Live Camera Vision (`Live Monitoring`)
1. Open **[http://localhost:5173/live](http://localhost:5173/live)**.
2. Ensure **`SAINet + YOLOv8n: ON`** is toggled at the top right.
3. Click **`Allow Camera & Start`**.
4. Every 2 seconds, frames are sent to `POST /api/frame`; detected fire/smoke/humans/vehicles render live bounding boxes and trigger habitation-weighted alerts.

### C. Wildfire Spread Propagation (`1h / 3h / 6h / 10h` + ML + Live APIs)
1. Open **[http://localhost:5173/spread-propagation](http://localhost:5173/spread-propagation)**.
2. Click **`Sync Live Weather`** to pull real-time temperature, humidity, wind speed/direction, and soil moisture from **Open-Meteo**.
3. Click **`Fetch NASA FIRMS`** to load active satellite hotspots (uses keyless **NASA EONET v3** by default, or **NASA FIRMS VIIRS NRT** if you enter a `MAP_KEY`).
4. Click **`Play Time-Lapse`** or switch between **`+1 hr`**, **`+3 hrs`**, **`+6 hrs`**, **`+10 hrs`**, and **`All (1–10h)`** to inspect the nested spread polygons, downwind ember spotting markers, burnt area growth chart, **Random Forest vs XGBoost vs H-AETHER Hybrid** benchmark chart, and **Habitated Zone Time-to-Impact (TTI)** table.
5. Drag **Wind Speed** or **Fuel Moisture** sliders and click **`Update Spread Prediction`** to observe immediate changes in spread reach and ETA.

### D. Deforestation Detection (`Stage 2B Early-Fusion U-Net`)
1. Open **[http://localhost:5173/deforestation](http://localhost:5173/deforestation)**.
2. Verify the backend health banner shows **`Stage2B-EarlyFusion-U-Net`** (`PASS` SHA-256 integrity).
3. Click **`Load Sample Pair`** (loads `480×480` Before & After satellite patches from `/samples/test_000011_A.png` and `test_000011_B.png`) or upload your own `480×480` pair.
4. Click **`Run Deforestation Analysis`** to inspect the predicted binary mask, 8-connectivity DSU hotspot regions, and 4×4 grid priority scores.

---

## 4. Retraining the Spread ML Models
To regenerate the 6,000-sample dataset and retrain **Random Forest** & **XGBoost**:
```powershell
python "Forest-management\backend\ml\train_spread_models.py"
```
This outputs:
- `Forest-management/backend/data/wildfire_spread_dataset.csv`
- `Forest-management/backend/models/spread_random_forest_ros.joblib`
- `Forest-management/backend/models/spread_xgboost_ros.json`
- `Forest-management/backend/models/spread_benchmark_metrics.json`
