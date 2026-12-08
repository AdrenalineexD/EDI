"""
AETHER Unified System — End-to-End Automated Test Suite
========================================================
Tests:
  1. Dual-Model Vision (SAINet v11.1 + YOLOv8n) health & frame inference
  2. Habitated Zone Priority Escalation & Security/Fire/Citizen Alert Enrichment
  3. Wildfire Spread Propagation (1h, 3h, 6h, 10h) + RF/XGBoost/Hybrid ML + Weather + FIRMS
  4. AETHER Deforestation Stage 2B U-Net (/health, /api/v1/model, /api/v1/deforestation/analyze)

Run:
    python Forest-management/backend/test_system.py
"""
from __future__ import annotations

import asyncio
import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import main  # noqa: E402
from services.habitation_service import assess_habitation  # noqa: E402


def _make_dummy_jpeg(width: int = 640, height: int = 480) -> bytes:
    img = Image.new("RGB", (width, height), color=(34, 85, 34))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def run_all_tests() -> None:
    print("=" * 72)
    print("AETHER UNIFIED SYSTEM — END-TO-END TEST SUITE")
    print("=" * 72)

    with TestClient(main.app) as client:
        # 1. Wildfire & Context Models Health
        r = client.get("/api/health")
        assert r.status_code == 200, f"/api/health failed: {r.text}"
        h = r.json()
        assert h["ok"] is True
        assert h["model_loaded"] is True, "SAINet v11.1 failed to load!"
        assert h["context_model_loaded"] is True, "YOLOv8n failed to load!"
        print(f"[PASS] 1. Wildfire Health: SAINet={h['model_classes']}, YOLOv8n={h['context_class_count']} classes")

        # 2. Frame Inference Endpoint (/api/frame)
        img_bytes = _make_dummy_jpeg()
        r = client.post(
            "/api/frame",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={"lat": "19.0760", "lon": "72.8777", "source_id": "TEST-CAM-01"},
        )
        assert r.status_code == 200, f"/api/frame failed: {r.text}"
        frame_res = r.json()
        assert "detections" in frame_res and "habitation" in frame_res
        print(f"[PASS] 2. /api/frame inference OK (detections={len(frame_res['detections'])})")

        # 3. Habitation Priority Escalation & Alert Dispatch
        wildland_hab = assess_habitation(21.3500, 77.4500, [])
        assert wildland_hab["is_habitated_zone"] is False
        assert wildland_hab["priority_boosted"] is False

        pop_context = [
            {"class": "person", "confidence": 0.92, "bbox": [10, 10, 100, 200], "source": "context"},
            {"class": "car", "confidence": 0.88, "bbox": [150, 80, 320, 220], "source": "context"},
            {"class": "cow", "confidence": 0.81, "bbox": [350, 140, 440, 240], "source": "context"},
        ]
        pop_hab = assess_habitation(19.0760, 72.8777, pop_context)
        assert pop_hab["is_habitated_zone"] is True
        assert pop_hab["priority_boosted"] is True
        assert pop_hab["habitation_score"] >= 0.8

        fake_obs = {
            "id": "obs-test-hab-1",
            "ts": main._now_iso(),
            "source_id": "TEST-HAB-CAM",
            "source_type": "camera",
            "class": "smoke",
            "confidence": 0.83,
            "location": {"lat": 19.0760, "lon": 72.8777},
        }
        inc = main.INCIDENT_ENGINE.ingest(fake_obs, context=pop_context)
        assert inc["severity"] >= 4, f"Expected severity >= 4 for habitated zone with humans, got {inc['severity']}"
        dispatch = asyncio.run(main.ALERT_ENGINE.dispatch_for(inc, reason="unit_test"))
        roles_sent = {d["role"] for d in dispatch.get("dispatches", [])}
        assert {"SECURITY", "FIREFIGHTER", "CITIZEN"}.issubset(roles_sent), f"Missing roles: {roles_sent}"
        sec_body = main.ALERT_ENGINE._build_body(inc, "SECURITY")["body"]
        assert "1× person" in sec_body and "1× car" in sec_body and "1× cow" in sec_body
        print(f"[PASS] 3. Habitation Escalation: score={pop_hab['habitation_score']}, sev={inc['severity']}, roles={sorted(roles_sent)}")

        # 4. Wildfire Spread Propagation (1h, 3h, 6h, 10h) + ML + Weather + FIRMS
        r = client.get("/api/spread/metrics")
        assert r.status_code == 200
        metrics = r.json()
        assert "xgboost" in metrics["models"] and "random_forest" in metrics["models"]

        r = client.post(
            "/api/spread/predict",
            json={
                "lat": 18.5204,
                "lon": 73.8567,
                "temperature_c": 37.5,
                "relative_humidity_pct": 22.0,
                "wind_speed_kmh": 28.0,
                "wind_direction_deg": 315.0,
                "fuel_moisture_pct": 7.5,
                "soil_moisture_pct": 12.0,
                "slope_deg": 15.0,
                "fuel_type_id": 2,
                "firms_frp_mw": 75.0,
                "horizons_hours": [1, 3, 6, 10],
            },
        )
        assert r.status_code == 200, f"/api/spread/predict failed: {r.text}"
        sp = r.json()
        areas = [h["burnt_area_km2"] for h in sp["horizons"]]
        assert len(areas) == 4 and areas == sorted(areas) and areas[-1] > areas[0], f"Non-monotonic spread areas: {areas}"
        assert all(len(h["polygon"]) >= 10 for h in sp["horizons"])
        print(f"[PASS] 4. Spread Propagation (1h->10h areas km²): {areas} | Hybrid ROS={sp['model_predictions']['hybrid_ros_m_min']} m/min")

        r = client.get("/api/spread/weather?lat=18.5204&lon=73.8567")
        assert r.status_code == 200
        w = r.json()
        print(f"[PASS] 5. Weather Telemetry: {w['source']} (T={w['temperature_c']}C, Wind={w['wind_speed_kmh']} km/h, FuelM={w['fuel_moisture_pct']}%)")

        r = client.get("/api/spread/firms?lat=18.5204&lon=73.8567")
        assert r.status_code == 200
        f = r.json()
        assert f["count"] >= 2
        print(f"[PASS] 6. NASA FIRMS / EONET Feed: {f['source']} ({f['count']} hotspots)")

        # 5. AETHER Deforestation Stage 2B U-Net
        r = client.get("/health")
        assert r.status_code == 200
        dh = r.json()
        assert dh["status"] == "healthy" and dh["model_integrity"] == "PASS"

        sample_a = ROOT_DIR / "Forest Monitoring" / "public" / "samples" / "test_000011_A.png"
        sample_b = ROOT_DIR / "Forest Monitoring" / "public" / "samples" / "test_000011_B.png"
        assert sample_a.exists() and sample_b.exists(), "Sample deforestation images missing!"
        r = client.post(
            "/api/v1/deforestation/analyze",
            files={
                "before_image": ("before.png", sample_a.read_bytes(), "image/png"),
                "after_image": ("after.png", sample_b.read_bytes(), "image/png"),
            },
        )
        assert r.status_code == 200, f"Deforestation analyze failed: {r.text}"
        da = r.json()
        assert da["status"] == "success"
        print(f"[PASS] 7. Deforestation U-Net: {da['summary']['predicted_percentage']}% loss, {da['summary']['region_count']} regions, priority={da['priority']['priority_score']}")

    print("=" * 72)
    print("ALL 7 END-TO-END SYSTEM TESTS PASSED!")
    print("=" * 72)


if __name__ == "__main__":
    run_all_tests()
