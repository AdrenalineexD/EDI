import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  MapContainer,
  TileLayer,
  Polygon,
  Circle,
  Marker,
  Popup,
  Polyline,
  useMap,
} from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import L from 'leaflet';
import {
  AreaChart,
  Area,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  Legend,
} from 'recharts';
import GlassCard from '../components/GlassCard';
import {
  Flame,
  Wind,
  Droplets,
  Thermometer,
  Satellite,
  Play,
  Pause,
  RefreshCw,
  ShieldAlert,
  Clock,
  Cpu,
  MapPin,
  Users,
  Sparkles,
} from 'lucide-react';

interface SpreadHorizon {
  horizon_hours: number;
  label: string;
  burnt_area_km2: number;
  burnt_area_ha: number;
  perimeter_km: number;
  max_spread_km: number;
  cells_burned: number;
  head_ros_m_min: number;
  head_ros_kmh: number;
  flank_ros_m_min: number;
  flame_length_m: number;
  spotting_risk: number;
  containment_difficulty: string;
  polygon: [number, number][];
}

interface HabitatedImpact {
  zone_id: string;
  zone_name: string;
  zone_type: string;
  lat: number;
  lon: number;
  radius_m: number;
  population: number;
  distance_km: number;
  eta_hours: number;
  impact_window: string;
  downwind: boolean;
  evacuation_priority: 'CRITICAL' | 'HIGH' | 'ADVISORY';
}

interface FirmsHotspot {
  id: string;
  title: string;
  lat: number;
  lon: number;
  frp_mw: number;
  brightness_k: number;
  confidence: string;
  satellite: string;
  distance_km: number;
  source: string;
}

interface SpreadPredictionResponse {
  algorithm: string;
  ignition: { lat: number; lon: number };
  inputs: {
    temperature_c: number;
    relative_humidity_pct: number;
    wind_speed_kmh: number;
    wind_direction_deg: number;
    spread_bearing_deg: number;
    spread_compass: string;
    fuel_moisture_pct: number;
    soil_moisture_pct: number;
    slope_deg: number;
    ndvi: number;
    canopy_cover_pct: number;
    fuel_type_id: number;
    fuel_type_name: string;
    firms_frp_mw: number;
    vpd_kpa: number;
    fwi: number;
  };
  model_predictions: {
    rothermel_physics_ros_m_min: number;
    random_forest_ros_m_min: number;
    xgboost_ros_m_min: number;
    hybrid_ros_m_min: number;
    flank_ros_m_min: number;
    back_ros_m_min: number;
    flame_length_m: number;
    spotting_probability: number;
    ellipticity_lb_ratio: number;
  };
  horizons: SpreadHorizon[];
  spotting_embers: {
    id: string;
    lat: number;
    lon: number;
    distance_km: number;
    probability: number;
  }[];
  habitated_zone_impacts: HabitatedImpact[];
  benchmark_metrics?: {
    models?: Record<string, { r2: number; rmse: number; mae: number; mape_pct: number }>;
    feature_importances?: { feature: string; importance_pct: number; rf_pct: number; xgb_pct: number }[];
    dataset?: { total_samples: number; train_samples: number; test_samples: number };
  };
  weather_telemetry?: {
    source: string;
    live: boolean;
    temperature_c: number;
    relative_humidity_pct: number;
    wind_speed_kmh: number;
    wind_direction_deg: number;
    soil_moisture_pct: number;
    fuel_moisture_pct: number;
    vpd_kpa: number;
    fwi: number;
  };
}

const HORIZON_COLORS: Record<number, { stroke: string; fill: string; label: string }> = {
  1: { stroke: '#ef4444', fill: '#ef4444', label: '+1 hr' },
  3: { stroke: '#f97316', fill: '#f97316', label: '+3 hrs' },
  6: { stroke: '#eab308', fill: '#eab308', label: '+6 hrs' },
  10: { stroke: '#fde047', fill: '#facc15', label: '+10 hrs' },
};

const FUEL_OPTIONS = [
  { id: 0, name: 'Dry Grassland / Savanna' },
  { id: 1, name: 'Shrubland / Chaparral' },
  { id: 2, name: 'Pine / Conifer Timber' },
  { id: 3, name: 'Mixed Broadleaf Forest' },
  { id: 4, name: 'Dense Dry Litter / Slash' },
];

const PRESET_LOCATIONS = [
  { name: 'Pune / Sinhagad Forest', lat: 18.5204, lon: 73.8567 },
  { name: 'Mumbai / Aarey-SGNP', lat: 19.1570, lon: 72.8800 },
  { name: 'Tadoba Tiger Reserve', lat: 20.2140, lon: 79.3180 },
  { name: 'Nainital Pine Ridge', lat: 29.3803, lon: 79.4636 },
];

const ignitionIcon = L.divIcon({
  className: 'spread-ignition-icon',
  html: `<div class="relative flex items-center justify-center w-6 h-6">
    <span class="animate-ping absolute inline-flex h-full w-full rounded-full bg-red-500 opacity-75"></span>
    <span class="relative inline-flex rounded-full h-3.5 w-3.5 bg-red-600 border-2 border-white"></span>
  </div>`,
  iconSize: [24, 24],
  iconAnchor: [12, 12],
});

const firmsIcon = L.divIcon({
  className: 'spread-firms-icon',
  html: `<div class="w-3.5 h-3.5 rounded-full bg-amber-400 border border-black shadow"></div>`,
  iconSize: [14, 14],
  iconAnchor: [7, 7],
});

const emberIcon = L.divIcon({
  className: 'spread-ember-icon',
  html: `<div class="w-2.5 h-2.5 rounded-full bg-orange-400 border border-white animate-pulse"></div>`,
  iconSize: [10, 10],
  iconAnchor: [5, 5],
});

function MapRecenter({ lat, lon }: { lat: number; lon: number }) {
  const map = useMap();
  useEffect(() => {
    map.setView([lat, lon], map.getZoom());
  }, [lat, lon, map]);
  return null;
}

export const WildfireSpread: React.FC = () => {
  const [lat, setLat] = useState(18.5204);
  const [lon, setLon] = useState(73.8567);

  // Environmental & Fuel Parameters
  const [temperature, setTemperature] = useState(36.0);
  const [humidity, setHumidity] = useState(26.0);
  const [windSpeed, setWindSpeed] = useState(24.0);
  const [windDir, setWindDir] = useState(310.0);
  const [fuelMoisture, setFuelMoisture] = useState(8.2);
  const [soilMoisture, setSoilMoisture] = useState(14.5);
  const [slopeDeg, setSlopeDeg] = useState(14.0);
  const [fuelTypeId, setFuelTypeId] = useState(2);
  const [frpMw, setFrpMw] = useState(60.0);
  const [firmsKey, setFirmsKey] = useState('');

  // State
  const [selectedHorizon, setSelectedHorizon] = useState<number | 'all'>('all');
  const [playing, setPlaying] = useState(false);
  const [loading, setLoading] = useState(false);
  const [weatherLoading, setWeatherLoading] = useState(false);
  const [firmsLoading, setFirmsLoading] = useState(false);
  const [weatherSource, setWeatherSource] = useState<string>('Manual / Default');
  const [firmsSource, setFirmsSource] = useState<string>('Not loaded');
  const [hotspots, setHotspots] = useState<FirmsHotspot[]>([]);
  const [prediction, setPrediction] = useState<SpreadPredictionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const playTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const runSimulation = async (overrideLat?: number, overrideLon?: number, overrideFrp?: number) => {
    setLoading(true);
    setError(null);
    try {
      const resp = await fetch('/api/spread/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          lat: overrideLat ?? lat,
          lon: overrideLon ?? lon,
          temperature_c: temperature,
          relative_humidity_pct: humidity,
          wind_speed_kmh: windSpeed,
          wind_direction_deg: windDir,
          fuel_moisture_pct: fuelMoisture,
          soil_moisture_pct: soilMoisture,
          slope_deg: slopeDeg,
          fuel_type_id: fuelTypeId,
          firms_frp_mw: overrideFrp ?? frpMw,
          use_live_weather: false,
          horizons_hours: [1, 3, 6, 10],
        }),
      });
      if (!resp.ok) throw new Error(`Spread API returned HTTP ${resp.status}`);
      const data: SpreadPredictionResponse = await resp.json();
      setPrediction(data);
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Failed to run spread prediction.');
    } finally {
      setLoading(false);
    }
  };

  const syncLiveWeather = async (targetLat = lat, targetLon = lon) => {
    setWeatherLoading(true);
    try {
      const resp = await fetch(`/api/spread/weather?lat=${targetLat}&lon=${targetLon}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const w = await resp.json();
      setTemperature(w.temperature_c);
      setHumidity(w.relative_humidity_pct);
      setWindSpeed(w.wind_speed_kmh);
      setWindDir(w.wind_direction_deg);
      setFuelMoisture(w.fuel_moisture_pct);
      setSoilMoisture(w.soil_moisture_pct);
      setWeatherSource(`${w.source}${w.live ? ' (Live)' : ''}`);
    } catch {
      setWeatherSource('Offline / Manual');
    } finally {
      setWeatherLoading(false);
    }
  };

  const syncFirmsHotspots = async (targetLat = lat, targetLon = lon) => {
    setFirmsLoading(true);
    try {
      const qs = new URLSearchParams({
        lat: String(targetLat),
        lon: String(targetLon),
        radius_km: '200',
      });
      if (firmsKey.trim()) qs.set('map_key', firmsKey.trim());
      const resp = await fetch(`/api/spread/firms?${qs.toString()}`);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      setHotspots(data.hotspots || []);
      setFirmsSource(data.source || 'NASA FIRMS / EONET');
    } catch {
      setFirmsSource('Unavailable');
    } finally {
      setFirmsLoading(false);
    }
  };

  useEffect(() => {
    syncLiveWeather(lat, lon);
    syncFirmsHotspots(lat, lon);
    runSimulation(lat, lon);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Time-lapse player (cycles 1 -> 3 -> 6 -> 10 -> all)
  useEffect(() => {
    if (!playing) {
      if (playTimerRef.current) clearInterval(playTimerRef.current);
      return;
    }
    const sequence: (number | 'all')[] = [1, 3, 6, 10, 'all'];
    let idx = 0;
    setSelectedHorizon(sequence[0]);
    playTimerRef.current = setInterval(() => {
      idx = (idx + 1) % sequence.length;
      setSelectedHorizon(sequence[idx]);
    }, 1500);
    return () => {
      if (playTimerRef.current) clearInterval(playTimerRef.current);
    };
  }, [playing]);

  const visibleHorizons = useMemo(() => {
    if (!prediction) return [];
    const ordered = [...prediction.horizons].sort((a, b) => b.horizon_hours - a.horizon_hours);
    if (selectedHorizon === 'all') return ordered;
    return ordered.filter((h) => h.horizon_hours <= selectedHorizon);
  }, [prediction, selectedHorizon]);

  const windVectorLine = useMemo<[number, number][] | null>(() => {
    if (!prediction) return null;
    const bearing = prediction.inputs.spread_bearing_deg;
    const theta = ((90 - bearing) * Math.PI) / 180;
    const dKm = Math.max(2.0, (prediction.horizons[prediction.horizons.length - 1]?.max_spread_km || 3) * 0.85);
    const dLat = (dKm * 1000 * Math.sin(theta)) / 111320;
    const dLon = (dKm * 1000 * Math.cos(theta)) / Math.max(20000, 111320 * Math.cos((lat * Math.PI) / 180));
    return [
      [lat, lon],
      [lat + dLat, lon + dLon],
    ];
  }, [prediction, lat, lon]);

  const modelComparisonData = useMemo(() => {
    if (!prediction?.benchmark_metrics?.models) return [];
    const m = prediction.benchmark_metrics.models;
    return [
      { name: 'Rothermel Physics', R2: +(m.rothermel_physics_baseline?.r2 * 100 || 0).toFixed(1), RMSE: m.rothermel_physics_baseline?.rmse || 0 },
      { name: 'Random Forest', R2: +(m.random_forest?.r2 * 100 || 0).toFixed(1), RMSE: m.random_forest?.rmse || 0 },
      { name: 'XGBoost', R2: +(m.xgboost?.r2 * 100 || 0).toFixed(1), RMSE: m.xgboost?.rmse || 0 },
      { name: 'H-AETHER Hybrid', R2: +(m.h_aether_hybrid?.r2 * 100 || 0).toFixed(1), RMSE: m.h_aether_hybrid?.rmse || 0 },
    ];
  }, [prediction]);

  return (
    <div className="space-y-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex items-center space-x-2">
            <h1 className="text-2xl font-bold tracking-tight text-white">Wildfire Spread Propagation</h1>
            <span className="px-2 py-0.5 rounded bg-amber-950/60 border border-amber-800/50 text-amber-400 text-[10px] font-mono font-bold">
              H-AETHER-CA · 1H / 3H / 6H / 10H
            </span>
          </div>
          <p className="text-xs text-charcoal-400 mt-1 font-mono">
            Physics-ML Hybrid Cellular Automata (Rothermel + Random Forest + XGBoost) · Live Open-Meteo & NASA FIRMS
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={() => syncLiveWeather()}
            disabled={weatherLoading}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded border border-blue-800/60 bg-blue-950/40 text-blue-300 text-xs font-mono hover:border-blue-500 transition-all disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${weatherLoading ? 'animate-spin' : ''}`} />
            <span>Sync Live Weather</span>
          </button>

          <button
            onClick={() => syncFirmsHotspots()}
            disabled={firmsLoading}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded border border-amber-800/60 bg-amber-950/40 text-amber-300 text-xs font-mono hover:border-amber-500 transition-all disabled:opacity-50"
          >
            <Satellite className={`w-3.5 h-3.5 ${firmsLoading ? 'animate-spin' : ''}`} />
            <span>Fetch NASA FIRMS</span>
          </button>

          <button
            onClick={() => runSimulation()}
            disabled={loading}
            className="flex items-center space-x-1.5 px-4 py-1.5 rounded border border-red-700 bg-red-950/60 text-red-200 text-xs font-mono font-bold hover:bg-red-900/70 transition-all disabled:opacity-50"
          >
            <Flame className={`w-3.5 h-3.5 ${loading ? 'animate-pulse' : ''}`} />
            <span>{loading ? 'Simulating…' : 'Simulate Spread'}</span>
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded border border-red-800 bg-red-950/40 text-xs font-mono text-red-300">
          {error}
        </div>
      )}

      {/* Top KPI Row */}
      {prediction && (
        <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
          <GlassCard hoverGlow={false} className="p-3.5">
            <p className="text-[10px] text-charcoal-450 font-mono uppercase">Hybrid Head ROS</p>
            <p className="text-xl font-bold text-red-400 font-mono mt-1">
              {prediction.model_predictions.hybrid_ros_m_min} <span className="text-xs text-charcoal-400">m/min</span>
            </p>
            <p className="text-[10px] text-charcoal-500 font-mono mt-0.5">
              {(prediction.model_predictions.hybrid_ros_m_min * 0.06).toFixed(2)} km/h · {prediction.inputs.spread_compass}
            </p>
          </GlassCard>

          <GlassCard hoverGlow={false} className="p-3.5">
            <p className="text-[10px] text-charcoal-450 font-mono uppercase">10-Hr Burnt Area</p>
            <p className="text-xl font-bold text-orange-400 font-mono mt-1">
              {prediction.horizons[prediction.horizons.length - 1]?.burnt_area_km2 ?? 0} <span className="text-xs text-charcoal-400">km²</span>
            </p>
            <p className="text-[10px] text-charcoal-500 font-mono mt-0.5">
              {prediction.horizons[prediction.horizons.length - 1]?.burnt_area_ha ?? 0} ha · Perim {prediction.horizons[prediction.horizons.length - 1]?.perimeter_km ?? 0} km
            </p>
          </GlassCard>

          <GlassCard hoverGlow={false} className="p-3.5">
            <p className="text-[10px] text-charcoal-450 font-mono uppercase">Flame Length</p>
            <p className="text-xl font-bold text-amber-400 font-mono mt-1">
              {prediction.model_predictions.flame_length_m} <span className="text-xs text-charcoal-400">m</span>
            </p>
            <p className="text-[10px] text-charcoal-500 font-mono mt-0.5">
              L/B Ratio: {prediction.model_predictions.ellipticity_lb_ratio}:1
            </p>
          </GlassCard>

          <GlassCard hoverGlow={false} className="p-3.5">
            <p className="text-[10px] text-charcoal-450 font-mono uppercase">Ember Spotting Risk</p>
            <p className="text-xl font-bold text-yellow-400 font-mono mt-1">
              {Math.round(prediction.model_predictions.spotting_probability * 100)}%
            </p>
            <p className="text-[10px] text-charcoal-500 font-mono mt-0.5">
              {prediction.spotting_embers.length} projected downwind embers
            </p>
          </GlassCard>

          <GlassCard hoverGlow={false} className="p-3.5">
            <p className="text-[10px] text-charcoal-450 font-mono uppercase">Fire Weather Index</p>
            <p className="text-xl font-bold text-emerald-400 font-mono mt-1">
              {prediction.inputs.fwi} <span className="text-xs text-charcoal-400">FWI</span>
            </p>
            <p className="text-[10px] text-charcoal-500 font-mono mt-0.5">
              VPD {prediction.inputs.vpd_kpa} kPa · Fuel {fuelMoisture}%
            </p>
          </GlassCard>
        </div>
      )}

      {/* Main Map + Parameter Controls */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        {/* Left 2 cols: Interactive Propagation GIS Map */}
        <div className="lg:col-span-2 space-y-3">
          {/* Horizon Selector & Time-Lapse */}
          <div className="flex flex-wrap items-center justify-between gap-2 bg-charcoal-900/70 p-2.5 rounded border border-charcoal-800 font-mono text-xs">
            <div className="flex items-center space-x-1.5">
              <Clock className="w-3.5 h-3.5 text-amber-400" />
              <span className="text-charcoal-400 mr-1">Horizon:</span>
              {(['all', 1, 3, 6, 10] as const).map((h) => (
                <button
                  key={String(h)}
                  onClick={() => {
                    setPlaying(false);
                    setSelectedHorizon(h);
                  }}
                  className={`px-2.5 py-1 rounded border text-[11px] font-bold transition-all ${
                    selectedHorizon === h
                      ? 'bg-red-950/70 border-red-600 text-white'
                      : 'bg-charcoal-950 border-charcoal-800 text-charcoal-400 hover:text-white'
                  }`}
                >
                  {h === 'all' ? 'All (1–10h)' : `+${h} hr${h > 1 ? 's' : ''}`}
                </button>
              ))}
            </div>

            <button
              onClick={() => setPlaying((p) => !p)}
              className="flex items-center space-x-1.5 px-3 py-1 rounded border border-forest-700 bg-forest-950/50 text-forest-300 hover:text-white text-[11px] font-bold"
            >
              {playing ? <Pause className="w-3 h-3" /> : <Play className="w-3 h-3" />}
              <span>{playing ? 'Pause Time-Lapse' : 'Play Time-Lapse'}</span>
            </button>
          </div>

          {/* Leaflet Map */}
          <div className="relative h-[460px] rounded border border-charcoal-800 overflow-hidden bg-charcoal-950">
            <MapContainer
              center={[lat, lon]}
              zoom={11}
              scrollWheelZoom={true}
              style={{ width: '100%', height: '100%', background: '#0d0d0d' }}
            >
              <MapRecenter lat={lat} lon={lon} />
              <TileLayer
                attribution='&copy; OpenStreetMap &copy; CARTO'
                url="https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png"
              />

              {/* Isochrone Polygons (10h -> 6h -> 3h -> 1h) */}
              {visibleHorizons.map((hz) => {
                const style = HORIZON_COLORS[hz.horizon_hours] || HORIZON_COLORS[10];
                return (
                  <Polygon
                    key={hz.horizon_hours}
                    positions={hz.polygon}
                    pathOptions={{
                      color: style.stroke,
                      fillColor: style.fill,
                      fillOpacity: hz.horizon_hours === 1 ? 0.36 : hz.horizon_hours === 3 ? 0.24 : 0.14,
                      weight: 2,
                    }}
                  >
                    <Popup>
                      <div className="font-mono text-xs text-charcoal-900 space-y-1">
                        <p className="font-bold">{hz.label} Fire Front</p>
                        <p>Burnt Area: {hz.burnt_area_km2} km² ({hz.burnt_area_ha} ha)</p>
                        <p>Perimeter: {hz.perimeter_km} km</p>
                        <p>Max Reach: {hz.max_spread_km} km</p>
                        <p>Head ROS: {hz.head_ros_m_min} m/min</p>
                      </div>
                    </Popup>
                  </Polygon>
                );
              })}

              {/* Wind Spread Vector */}
              {windVectorLine && (
                <Polyline
                  positions={windVectorLine}
                  pathOptions={{ color: '#38bdf8', weight: 2, dashArray: '6 4' }}
                />
              )}

              {/* Ignition Center */}
              <Marker position={[lat, lon]} icon={ignitionIcon}>
                <Popup>
                  <div className="font-mono text-xs text-charcoal-900">
                    <p className="font-bold">Ignition Origin</p>
                    <p>{lat.toFixed(4)}, {lon.toFixed(4)}</p>
                    <p>FRP: {frpMw} MW</p>
                  </div>
                </Popup>
              </Marker>

              {/* Ember Spotting Projections */}
              {prediction?.spotting_embers.map((em) => (
                <Marker key={em.id} position={[em.lat, em.lon]} icon={emberIcon}>
                  <Popup>
                    <div className="font-mono text-xs text-charcoal-900">
                      <p className="font-bold">{em.id} (Projected Spot Fire)</p>
                      <p>Distance: {em.distance_km} km downwind</p>
                      <p>Spotting Prob: {Math.round(em.probability * 100)}%</p>
                    </div>
                  </Popup>
                </Marker>
              ))}

              {/* Habitated Zones */}
              {prediction?.habitated_zone_impacts.map((hz) => (
                <Circle
                  key={hz.zone_id}
                  center={[hz.lat, hz.lon]}
                  radius={hz.radius_m}
                  pathOptions={{
                    color: hz.evacuation_priority === 'CRITICAL' ? '#f43f5e' : '#38bdf8',
                    fillOpacity: 0.12,
                    weight: 1.5,
                    dashArray: '4 4',
                  }}
                >
                  <Popup>
                    <div className="font-mono text-xs text-charcoal-900 space-y-0.5">
                      <p className="font-bold">{hz.zone_name}</p>
                      <p>Pop: ~{hz.population.toLocaleString()}</p>
                      <p>Distance: {hz.distance_km} km | ETA: {hz.eta_hours} hrs</p>
                      <p className="font-bold">Impact: {hz.impact_window}</p>
                    </div>
                  </Popup>
                </Circle>
              ))}

              {/* NASA FIRMS Hotspots */}
              {hotspots.map((hs) => (
                <Marker key={hs.id} position={[hs.lat, hs.lon]} icon={firmsIcon}>
                  <Popup>
                    <div className="font-mono text-xs text-charcoal-900 space-y-1">
                      <p className="font-bold">{hs.title}</p>
                      <p>Source: {hs.source}</p>
                      <p>FRP: {hs.frp_mw} MW | Temp: {hs.brightness_k} K</p>
                      <button
                        onClick={() => {
                          setLat(hs.lat);
                          setLon(hs.lon);
                          setFrpMw(hs.frp_mw);
                          syncLiveWeather(hs.lat, hs.lon);
                          runSimulation(hs.lat, hs.lon, hs.frp_mw);
                        }}
                        className="mt-1 px-2 py-1 bg-red-600 text-white rounded text-[10px] font-bold"
                      >
                        Simulate From This Hotspot
                      </button>
                    </div>
                  </Popup>
                </Marker>
              ))}
            </MapContainer>

            {/* Legend */}
            <div className="absolute bottom-3 left-3 z-[400] bg-charcoal-950/90 border border-charcoal-800 rounded p-2.5 font-mono text-[10px] space-y-1">
              <p className="font-bold text-white uppercase tracking-wider mb-1">Spread Isochrones</p>
              <div className="flex items-center space-x-2"><span className="w-3 h-2 bg-red-500 inline-block rounded-sm" /><span className="text-charcoal-300">+1 hr Front</span></div>
              <div className="flex items-center space-x-2"><span className="w-3 h-2 bg-orange-500 inline-block rounded-sm" /><span className="text-charcoal-300">+3 hrs Front</span></div>
              <div className="flex items-center space-x-2"><span className="w-3 h-2 bg-yellow-500 inline-block rounded-sm" /><span className="text-charcoal-300">+6 hrs Front</span></div>
              <div className="flex items-center space-x-2"><span className="w-3 h-2 bg-yellow-300 inline-block rounded-sm" /><span className="text-charcoal-300">+10 hrs Front</span></div>
              <div className="flex items-center space-x-2"><span className="w-3 h-0.5 bg-sky-400 inline-block" /><span className="text-charcoal-300">Wind Vector</span></div>
            </div>
          </div>

          {/* 1h / 3h / 6h / 10h Horizon Breakdown Cards */}
          {prediction && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              {prediction.horizons.map((hz) => (
                <GlassCard key={hz.horizon_hours} hoverGlow={false} className="p-3 border-charcoal-800">
                  <div className="flex items-center justify-between">
                    <span
                      className="text-xs font-bold font-mono"
                      style={{ color: HORIZON_COLORS[hz.horizon_hours]?.stroke || '#fff' }}
                    >
                      {hz.label}
                    </span>
                    <span className="text-[10px] font-mono text-charcoal-500">{hz.max_spread_km} km</span>
                  </div>
                  <p className="text-lg font-bold text-white font-mono mt-1">{hz.burnt_area_km2} km²</p>
                  <p className="text-[10px] text-charcoal-400 font-mono">
                    {hz.burnt_area_ha} ha · Perim {hz.perimeter_km} km
                  </p>
                  <p className="text-[9px] text-charcoal-500 font-mono mt-1 truncate" title={hz.containment_difficulty}>
                    {hz.containment_difficulty}
                  </p>
                </GlassCard>
              ))}
            </div>
          )}
        </div>

        {/* Right Col: Weather, Moisture, Fuel & NASA FIRMS Controls */}
        <GlassCard hoverGlow={false} className="space-y-4 font-mono text-xs">
          <div className="pb-2 border-b border-charcoal-800 flex items-center justify-between">
            <div className="flex items-center space-x-2">
              <Wind className="w-4 h-4 text-sky-400" />
              <span className="font-bold text-white uppercase">Meteorology & Fuel Inputs</span>
            </div>
            <span className="text-[9px] text-emerald-400">{weatherSource.split(' ')[0]}</span>
          </div>

          {/* Preset Locations */}
          <div>
            <label className="text-[10px] text-charcoal-450 uppercase block mb-1">Region Preset</label>
            <div className="grid grid-cols-2 gap-1.5">
              {PRESET_LOCATIONS.map((p) => (
                <button
                  key={p.name}
                  onClick={() => {
                    setLat(p.lat);
                    setLon(p.lon);
                    syncLiveWeather(p.lat, p.lon);
                    syncFirmsHotspots(p.lat, p.lon);
                    runSimulation(p.lat, p.lon);
                  }}
                  className="px-2 py-1 rounded border border-charcoal-800 bg-charcoal-950 text-[10px] text-charcoal-300 hover:border-forest-600 hover:text-white truncate text-left"
                >
                  <MapPin className="w-2.5 h-2.5 inline mr-1 text-forest-400" />
                  {p.name}
                </button>
              ))}
            </div>
          </div>

          {/* Sliders */}
          <div className="space-y-3">
            <div>
              <div className="flex justify-between text-[10px]">
                <span className="text-charcoal-400 flex items-center gap-1"><Wind className="w-3 h-3 text-sky-400" />Wind Speed</span>
                <span className="text-white font-bold">{windSpeed} km/h</span>
              </div>
              <input type="range" min={1} max={65} step={0.5} value={windSpeed} onChange={(e) => setWindSpeed(Number(e.target.value))} className="w-full accent-sky-400" />
            </div>

            <div>
              <div className="flex justify-between text-[10px]">
                <span className="text-charcoal-400">Wind Direction (FROM)</span>
                <span className="text-white font-bold">{windDir}°</span>
              </div>
              <input type="range" min={0} max={359} step={5} value={windDir} onChange={(e) => setWindDir(Number(e.target.value))} className="w-full accent-sky-400" />
            </div>

            <div>
              <div className="flex justify-between text-[10px]">
                <span className="text-charcoal-400 flex items-center gap-1"><Droplets className="w-3 h-3 text-blue-400" />Fuel Moisture</span>
                <span className="text-white font-bold">{fuelMoisture}%</span>
              </div>
              <input type="range" min={2.5} max={32} step={0.5} value={fuelMoisture} onChange={(e) => setFuelMoisture(Number(e.target.value))} className="w-full accent-blue-400" />
            </div>

            <div>
              <div className="flex justify-between text-[10px]">
                <span className="text-charcoal-400">Soil Moisture</span>
                <span className="text-white font-bold">{soilMoisture}%</span>
              </div>
              <input type="range" min={4} max={50} step={0.5} value={soilMoisture} onChange={(e) => setSoilMoisture(Number(e.target.value))} className="w-full accent-cyan-400" />
            </div>

            <div>
              <div className="flex justify-between text-[10px]">
                <span className="text-charcoal-400 flex items-center gap-1"><Thermometer className="w-3 h-3 text-orange-400" />Temperature / RH</span>
                <span className="text-white font-bold">{temperature}°C / {humidity}%</span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <input type="range" min={14} max={46} step={0.5} value={temperature} onChange={(e) => setTemperature(Number(e.target.value))} className="w-full accent-orange-400" />
                <input type="range" min={8} max={90} step={1} value={humidity} onChange={(e) => setHumidity(Number(e.target.value))} className="w-full accent-blue-400" />
              </div>
            </div>

            <div>
              <div className="flex justify-between text-[10px]">
                <span className="text-charcoal-400">Terrain Slope / FIRMS FRP</span>
                <span className="text-white font-bold">{slopeDeg}° / {frpMw} MW</span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <input type="range" min={0} max={42} step={1} value={slopeDeg} onChange={(e) => setSlopeDeg(Number(e.target.value))} className="w-full accent-amber-400" />
                <input type="range" min={5} max={300} step={5} value={frpMw} onChange={(e) => setFrpMw(Number(e.target.value))} className="w-full accent-red-400" />
              </div>
            </div>

            <div>
              <label className="text-[10px] text-charcoal-400 block mb-1">Fuel Class</label>
              <select
                value={fuelTypeId}
                onChange={(e) => setFuelTypeId(Number(e.target.value))}
                className="w-full bg-charcoal-950 border border-charcoal-800 rounded px-2 py-1.5 text-xs text-white"
              >
                {FUEL_OPTIONS.map((f) => (
                  <option key={f.id} value={f.id}>{f.name}</option>
                ))}
              </select>
            </div>

            <div>
              <label className="text-[10px] text-charcoal-400 block mb-1">NASA FIRMS MAP_KEY (Optional)</label>
              <input
                type="password"
                placeholder="Uses keyless EONET if empty"
                value={firmsKey}
                onChange={(e) => setFirmsKey(e.target.value)}
                className="w-full bg-charcoal-950 border border-charcoal-800 rounded px-2 py-1 text-xs text-white placeholder-charcoal-600"
              />
              <p className="text-[9px] text-charcoal-500 mt-1 truncate">Feed: {firmsSource} ({hotspots.length} hotspots)</p>
            </div>
          </div>

          <button
            onClick={() => runSimulation()}
            disabled={loading}
            className="w-full py-2 rounded bg-forest-950 border border-forest-600 text-white font-bold hover:bg-forest-900 transition-all"
          >
            {loading ? 'Computing Isochrones…' : 'Update Spread Prediction'}
          </button>
        </GlassCard>
      </div>

      {/* Charts: Area Growth + ML Model Benchmark */}
      {prediction && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <GlassCard hoverGlow={false}>
            <div className="pb-2 border-b border-charcoal-800 mb-3 flex justify-between items-center">
              <div>
                <h3 className="text-xs font-bold text-white uppercase font-mono">1h → 10h Burnt Area & Perimeter Growth</h3>
                <p className="text-[10px] text-charcoal-450 font-mono">H-AETHER-CA Cellular Automata Trajectory</p>
              </div>
              <Sparkles className="w-4 h-4 text-amber-400" />
            </div>
            <ResponsiveContainer width="100%" height={240}>
              <AreaChart data={prediction.horizons}>
                <CartesianGrid strokeDasharray="3 3" stroke="#282828" vertical={false} />
                <XAxis dataKey="label" stroke="#777" tick={{ fill: '#aaa', fontSize: 11 }} />
                <YAxis stroke="#777" tick={{ fill: '#aaa', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#141414', border: '1px solid #333', fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Area type="monotone" dataKey="burnt_area_km2" name="Burnt Area (km²)" stroke="#ef4444" fill="#ef4444" fillOpacity={0.25} />
                <Area type="monotone" dataKey="perimeter_km" name="Perimeter (km)" stroke="#f97316" fill="#f97316" fillOpacity={0.15} />
              </AreaChart>
            </ResponsiveContainer>
          </GlassCard>

          <GlassCard hoverGlow={false}>
            <div className="pb-2 border-b border-charcoal-800 mb-3 flex justify-between items-center">
              <div>
                <h3 className="text-xs font-bold text-white uppercase font-mono">ML Benchmark: Physics vs RF vs XGBoost vs H-AETHER</h3>
                <p className="text-[10px] text-charcoal-450 font-mono">
                  Trained on {prediction.benchmark_metrics?.dataset?.total_samples ?? 6000} samples · R² (%) & RMSE (m/min)
                </p>
              </div>
              <Cpu className="w-4 h-4 text-forest-400" />
            </div>
            <ResponsiveContainer width="100%" height={240}>
              <BarChart data={modelComparisonData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#282828" vertical={false} />
                <XAxis dataKey="name" stroke="#777" tick={{ fill: '#aaa', fontSize: 10 }} />
                <YAxis stroke="#777" tick={{ fill: '#aaa', fontSize: 11 }} />
                <Tooltip contentStyle={{ backgroundColor: '#141414', border: '1px solid #333', fontSize: 11 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="R2" name="R² Accuracy (%)" fill="#22c55e" radius={[3, 3, 0, 0]} />
                <Bar dataKey="RMSE" name="RMSE (m/min)" fill="#f97316" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </GlassCard>
        </div>
      )}

      {/* Habitated Zone Time-to-Impact & Feature Importance */}
      {prediction && (
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
          <GlassCard hoverGlow={false} className="lg:col-span-2">
            <div className="pb-2 border-b border-charcoal-800 mb-3 flex items-center justify-between">
              <div className="flex items-center space-x-2">
                <Users className="w-4 h-4 text-rose-400" />
                <h3 className="text-xs font-bold text-white uppercase font-mono">Habitated Zone Time-to-Impact (TTI) Forecast</h3>
              </div>
              <span className="text-[10px] font-mono text-charcoal-500">Auto-prioritized for Security & Evacuation</span>
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full text-left font-mono text-xs divide-y divide-charcoal-850">
                <thead className="text-[10px] text-charcoal-450 uppercase">
                  <tr>
                    <th className="py-2 pr-3">Zone</th>
                    <th className="py-2 pr-3">Population</th>
                    <th className="py-2 pr-3">Distance</th>
                    <th className="py-2 pr-3">ETA</th>
                    <th className="py-2 pr-3">Window</th>
                    <th className="py-2">Priority</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-charcoal-900">
                  {prediction.habitated_zone_impacts.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="py-6 text-center text-charcoal-500">
                        No mapped habitated zones within 120 km of ignition.
                      </td>
                    </tr>
                  ) : (
                    prediction.habitated_zone_impacts.map((z) => (
                      <tr key={z.zone_id}>
                        <td className="py-2 pr-3 text-white font-semibold">{z.zone_name}</td>
                        <td className="py-2 pr-3 text-charcoal-300">~{z.population.toLocaleString()}</td>
                        <td className="py-2 pr-3 text-charcoal-300">{z.distance_km} km</td>
                        <td className="py-2 pr-3 text-amber-300 font-bold">{z.eta_hours} h</td>
                        <td className="py-2 pr-3 text-charcoal-300">{z.impact_window}</td>
                        <td className="py-2">
                          <span className={`px-2 py-0.5 rounded text-[10px] font-bold border ${
                            z.evacuation_priority === 'CRITICAL'
                              ? 'bg-red-950/60 border-red-700 text-red-300'
                              : z.evacuation_priority === 'HIGH'
                                ? 'bg-orange-950/60 border-orange-700 text-orange-300'
                                : 'bg-charcoal-900 border-charcoal-700 text-charcoal-300'
                          }`}>
                            {z.evacuation_priority}
                          </span>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </GlassCard>

          <GlassCard hoverGlow={false}>
            <div className="pb-2 border-b border-charcoal-800 mb-3 flex items-center space-x-2">
              <ShieldAlert className="w-4 h-4 text-emerald-400" />
              <h3 className="text-xs font-bold text-white uppercase font-mono">Top ML Feature Importances</h3>
            </div>
            <div className="space-y-2 font-mono text-[11px]">
              {(prediction.benchmark_metrics?.feature_importances || []).slice(0, 7).map((fi) => (
                <div key={fi.feature}>
                  <div className="flex justify-between text-charcoal-300 mb-0.5">
                    <span>{fi.feature}</span>
                    <span className="text-emerald-400 font-bold">{fi.importance_pct}%</span>
                  </div>
                  <div className="w-full h-1.5 bg-charcoal-950 rounded-full overflow-hidden border border-charcoal-850">
                    <div className="h-full bg-emerald-500 rounded-full" style={{ width: `${Math.min(100, fi.importance_pct * 2.2)}%` }} />
                  </div>
                </div>
              ))}
            </div>
          </GlassCard>
        </div>
      )}
    </div>
  );
};

export default WildfireSpread;
