"""
Habitation-Aware Context Analysis & Priority Escalation Engine
==============================================================
Combines:
  1. YOLOv8n visual detections (humans, vehicles, domestic/wild animals)
  2. Geospatial Habitated Zone Registry (villages, ranger stations, roads, camps)

When wildfire/smoke (SAINet v11.1) is detected near humans, vehicles, livestock,
or mapped habitated zones, the system:
  • Elevates incident severity & alert priority (INFO/WARNING → HIGH/CRITICAL)
  • Routes immediate alerts to SECURITY, FIREFIGHTER, EMERGENCY_OPERATOR,
    FOREST_OFFICIAL, DISASTER_MANAGER, and CITIZEN evacuation channels
  • Attaches full situational context (counts, classes, zone proximity, risk score)
"""
from __future__ import annotations

from math import asin, cos, radians, sin, sqrt
from typing import Any, Dict, List, Optional, Tuple

# Context class groupings for YOLOv8n COCO detections
HUMAN_CLASSES = {"person"}
VEHICLE_CLASSES = {"bicycle", "car", "motorcycle", "bus", "truck", "train", "boat"}
DOMESTIC_ANIMAL_CLASSES = {"dog", "horse", "sheep", "cow", "cat"}
WILDLIFE_CLASSES = {"bird", "elephant", "bear", "zebra", "giraffe"}
CARRIED_ITEM_CLASSES = {"backpack", "umbrella", "handbag", "suitcase"}

# Mapped Habitated / Populated Zones (customizable per deployment region)
HABITATED_ZONES: List[Dict[str, Any]] = [
    {
        "id": "HZ-MUM-01",
        "name": "Aarey Colony Settlement & Forest Checkpost",
        "type": "RESIDENTIAL_SETTLEMENT",
        "lat": 19.1570,
        "lon": 72.8800,
        "radius_m": 3200,
        "population": 4800,
        "priority_weight": 1.0,
    },
    {
        "id": "HZ-MUM-02",
        "name": "Borivali Park Visitor Gate & Transit Corridor",
        "type": "TOURIST_HUB",
        "lat": 19.2288,
        "lon": 72.8647,
        "radius_m": 2500,
        "population": 2200,
        "priority_weight": 0.9,
    },
    {
        "id": "HZ-SIM-01",
        "name": "Sector-4 Forest Ranger Camp & Highway Link",
        "type": "RANGER_BASE_AND_ROAD",
        "lat": 19.0760,
        "lon": 72.8777,
        "radius_m": 2200,
        "population": 850,
        "priority_weight": 0.95,
    },
    {
        "id": "HZ-PUN-01",
        "name": "Sinhagad Foothill Village & Eco-Tourism Zone",
        "type": "VILLAGE_SETTLEMENT",
        "lat": 18.5204,
        "lon": 73.8567,
        "radius_m": 3500,
        "population": 6500,
        "priority_weight": 1.0,
    },
    {
        "id": "HZ-PUN-02",
        "name": "West Command Tower & Patrol Outpost",
        "type": "SECURITY_OUTPOST",
        "lat": 18.5304,
        "lon": 73.8820,
        "radius_m": 1800,
        "population": 120,
        "priority_weight": 0.85,
    },
    {
        "id": "HZ-NAG-01",
        "name": "Tadoba Buffer Village Cluster (Moharli)",
        "type": "VILLAGE_SETTLEMENT",
        "lat": 20.2140,
        "lon": 79.3180,
        "radius_m": 4000,
        "population": 3400,
        "priority_weight": 1.0,
    },
    {
        "id": "HZ-UK-01",
        "name": "Nainital Ridge Residential & School Zone",
        "type": "TOWN_PERIMETER",
        "lat": 29.3803,
        "lon": 79.4636,
        "radius_m": 3000,
        "population": 9200,
        "priority_weight": 1.0,
    },
]


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 points in meters."""
    r = 6_371_000.0
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2.0 * r * asin(min(1.0, sqrt(a)))


def summarize_context_detections(context: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Categorizes YOLOv8n detections into humans, vehicles, domestic animals, wildlife, and items."""
    counts: Dict[str, int] = {}
    humans = 0
    vehicles = 0
    domestic_animals = 0
    wildlife = 0
    items = 0

    for c in context or []:
        cls = (c.get("class") or "").lower().strip()
        if not cls:
            continue
        counts[cls] = counts.get(cls, 0) + 1
        if cls in HUMAN_CLASSES:
            humans += 1
        elif cls in VEHICLE_CLASSES:
            vehicles += 1
        elif cls in DOMESTIC_ANIMAL_CLASSES:
            domestic_animals += 1
        elif cls in WILDLIFE_CLASSES:
            wildlife += 1
        elif cls in CARRIED_ITEM_CLASSES:
            items += 1

    return {
        "counts": counts,
        "humans": humans,
        "vehicles": vehicles,
        "domestic_animals": domestic_animals,
        "wildlife": wildlife,
        "items": items,
        "total_context": len(context or []),
    }


def find_nearest_habitated_zone(lat: float, lon: float) -> Tuple[Optional[Dict[str, Any]], float]:
    """Finds the closest mapped habitated zone and distance in meters."""
    best_zone: Optional[Dict[str, Any]] = None
    best_dist = float("inf")
    for z in HABITATED_ZONES:
        d = haversine_m(lat, lon, z["lat"], z["lon"])
        if d < best_dist:
            best_dist = d
            best_zone = z
    return best_zone, best_dist


def assess_habitation(
    lat: float,
    lon: float,
    context: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Evaluates habitation risk from both:
      - Visual context (YOLOv8n humans / vehicles / livestock / wildlife)
      - Geospatial proximity to mapped habitated zones

    Returns structured metadata used for severity boosting, alert prioritization,
    and alert body enrichment.
    """
    summary = summarize_context_detections(context or [])
    nearest_zone, dist_m = find_nearest_habitated_zone(lat, lon)

    geo_inside = bool(nearest_zone and dist_m <= nearest_zone["radius_m"])
    geo_nearby = bool(nearest_zone and dist_m <= nearest_zone["radius_m"] * 1.75)

    vision_populated = (
        summary["humans"] > 0
        or summary["vehicles"] > 0
        or summary["domestic_animals"] > 0
        or summary["items"] > 0
    )

    # Habitation Risk Score H_vuln in [0, 1]
    score = 0.0
    if summary["humans"] > 0:
        score += min(0.55, 0.35 + 0.10 * summary["humans"])
    if summary["vehicles"] > 0:
        score += min(0.25, 0.15 + 0.05 * summary["vehicles"])
    if summary["domestic_animals"] > 0:
        score += 0.15
    if summary["wildlife"] > 0:
        score += 0.10
    if geo_inside and nearest_zone:
        score += 0.35 * float(nearest_zone.get("priority_weight", 1.0))
    elif geo_nearby and nearest_zone:
        score += 0.18 * float(nearest_zone.get("priority_weight", 1.0))
    score = round(min(1.0, score), 3)

    is_habitated = geo_inside or vision_populated

    if is_habitated and (summary["humans"] > 0 or score >= 0.6):
        priority_tier = "CRITICAL_HABITATED"
        severity_floor = 4 if (summary["humans"] > 0 and geo_inside) else 3
    elif is_habitated or geo_nearby:
        priority_tier = "ELEVATED_HABITATED"
        severity_floor = 2
    elif summary["wildlife"] > 0:
        priority_tier = "WILDLIFE_PRESENT"
        severity_floor = 2
    else:
        priority_tier = "WILDLAND_STANDARD"
        severity_floor = 1

    reasons: List[str] = []
    if summary["humans"] > 0:
        reasons.append(f"{summary['humans']} human(s) detected by YOLOv8n")
    if summary["vehicles"] > 0:
        reasons.append(f"{summary['vehicles']} vehicle(s) detected by YOLOv8n")
    if summary["domestic_animals"] > 0:
        reasons.append(f"{summary['domestic_animals']} domestic animal(s) detected")
    if summary["wildlife"] > 0:
        reasons.append(f"{summary['wildlife']} wildlife animal(s) detected")
    if geo_inside and nearest_zone:
        reasons.append(
            f"Inside {nearest_zone['name']} ({int(dist_m)}m, pop ~{nearest_zone['population']})"
        )
    elif geo_nearby and nearest_zone:
        reasons.append(
            f"Near {nearest_zone['name']} ({int(dist_m)}m away)"
        )

    return {
        "is_habitated_zone": is_habitated,
        "habitation_score": score,
        "priority_tier": priority_tier,
        "priority_boosted": is_habitated,
        "severity_floor": severity_floor,
        "nearest_zone": nearest_zone["name"] if nearest_zone else None,
        "nearest_zone_id": nearest_zone["id"] if nearest_zone else None,
        "nearest_zone_type": nearest_zone["type"] if nearest_zone else None,
        "nearest_zone_distance_m": round(dist_m, 1) if nearest_zone else None,
        "estimated_population_at_risk": nearest_zone["population"] if (geo_inside and nearest_zone) else 0,
        "vision_summary": summary,
        "reasons": reasons,
    }


def format_context_line(context: List[Dict[str, Any]]) -> str:
    """Formats YOLOv8n context detections into a concise readable string."""
    summary = summarize_context_detections(context)
    counts = summary["counts"]
    if not counts:
        return "CONTEXT (YOLOv8n): none detected"
    items = sorted(counts.items(), key=lambda kv: -kv[1])
    return "CONTEXT (YOLOv8n): " + ", ".join(f"{v}× {k}" for k, v in items)
