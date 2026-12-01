"use client";

import React, { useEffect, useRef, useState } from "react";
import maplibregl, { Map as MapLibreMap } from "maplibre-gl";
import { ForecastRecord } from "@/lib/types";

interface ForecastMapProps {
  forecast: ForecastRecord | null;
  revealed: boolean;
  activeHorizon: number; // 0, 6, 12, 18, 24
  animatedHour?: number | null; // Optional continuous visual interpolation 0..24 during playback
  className?: string;
}

// 100% free, open-source, keyless MapLibre GL dark vector style (OpenFreeMap)
const DARK_MAP_STYLE = "https://tiles.openfreemap.org/styles/dark";

function buildAntimeridianSafeLineGeometry(coords: [number, number][]) {
  if (coords.length < 2) {
    return { type: "LineString" as const, coordinates: coords };
  }
  const segments: [number, number][][] = [[coords[0]]];
  for (let i = 1; i < coords.length; i++) {
    const [lon1, lat1] = coords[i - 1];
    const [lon2, lat2] = coords[i];
    if (Math.abs(lon2 - lon1) > 180) {
      if (lon1 > 0 && lon2 < 0) {
        const d1 = 180 - lon1;
        const d2 = lon2 + 180;
        const t = d1 + d2 > 0 ? d1 / (d1 + d2) : 0.5;
        const latMid = Number((lat1 + t * (lat2 - lat1)).toFixed(4));
        segments[segments.length - 1].push([180, latMid]);
        segments.push([[-180, latMid], [lon2, lat2]]);
      } else {
        const d1 = lon1 + 180;
        const d2 = 180 - lon2;
        const t = d1 + d2 > 0 ? d1 / (d1 + d2) : 0.5;
        const latMid = Number((lat1 + t * (lat2 - lat1)).toFixed(4));
        segments[segments.length - 1].push([-180, latMid]);
        segments.push([[180, latMid], [lon2, lat2]]);
      }
    } else {
      segments[segments.length - 1].push([lon2, lat2]);
    }
  }
  if (segments.length === 1) {
    return { type: "LineString" as const, coordinates: segments[0] };
  }
  return { type: "MultiLineString" as const, coordinates: segments };
}

function buildForecastFeatureCollection(forecast: ForecastRecord, revealed: boolean) {
  const features: any[] = [];
  const hasIssue =
    forecast.issue_center.lon !== null && forecast.issue_center.lat !== null;
  const issueCoord: [number, number] | null = hasIssue
    ? [forecast.issue_center.lon as number, forecast.issue_center.lat as number]
    : null;

  // 1. Causal past observation track (<= 72h history)
  const pastCoords: [number, number][] = [];
  forecast.history.forEach((h) => {
    if (h.lon !== null && h.lat !== null) {
      pastCoords.push([h.lon, h.lat]);
      features.push({
        type: "Feature",
        geometry: { type: "Point", coordinates: [h.lon, h.lat] },
        properties: {
          point_type: "past_fix",
          dt_hours: h.dt_hours,
        },
      });
    }
  });
  if (issueCoord) {
    pastCoords.push(issueCoord);
  }
  if (pastCoords.length > 1) {
    features.push({
      type: "Feature",
      geometry: buildAntimeridianSafeLineGeometry(pastCoords),
      properties: { track_type: "past_observed" },
    });
  }

  // 2. Issue center point
  if (issueCoord) {
    features.push({
      type: "Feature",
      geometry: { type: "Point", coordinates: issueCoord },
      properties: { point_type: "issue_center" },
    });
  }

  // 3. Model predicted track (+6h, +12h, +18h, +24h)
  const predCoords: [number, number][] = issueCoord ? [issueCoord] : [];
  forecast.forecast.forecast_centers.forEach((c) => {
    if (c.lon !== null && c.lat !== null) {
      predCoords.push([c.lon, c.lat]);
      features.push({
        type: "Feature",
        geometry: { type: "Point", coordinates: [c.lon, c.lat] },
        properties: {
          point_type: "predicted_fix",
          horizon_hours: c.horizon_hours,
        },
      });
    }
  });
  if (predCoords.length > 1) {
    features.push({
      type: "Feature",
      geometry: buildAntimeridianSafeLineGeometry(predCoords),
      properties: { track_type: "predicted_future" },
    });
  }

  // 4. Observed future track — STRICTLY ONLY WHEN REVEALED BY USER
  if (revealed && forecast.observed_outcomes.observed_centers) {
    const obsCoords: [number, number][] = issueCoord ? [issueCoord] : [];
    forecast.observed_outcomes.observed_centers.forEach((c) => {
      if (c.lon !== null && c.lat !== null) {
        obsCoords.push([c.lon, c.lat]);
        features.push({
          type: "Feature",
          geometry: { type: "Point", coordinates: [c.lon, c.lat] },
          properties: {
            point_type: "observed_fix",
            horizon_hours: c.horizon_hours,
          },
        });
      }
    });
    if (obsCoords.length > 1) {
      features.push({
        type: "Feature",
        geometry: buildAntimeridianSafeLineGeometry(obsCoords),
        properties: { track_type: "future_observed" },
      });
    }
  }

  return {
    type: "FeatureCollection" as const,
    features,
  };
}

export default function ForecastMap({
  forecast,
  revealed,
  activeHorizon,
  animatedHour = null,
  className = "w-full h-[520px]",
}: ForecastMapProps) {
  const mapContainer = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const [mapLoaded, setMapLoaded] = useState(false);

  // Initialize Map
  useEffect(() => {
    if (!mapContainer.current || mapRef.current) return;

    const map = new maplibregl.Map({
      container: mapContainer.current,
      style: DARK_MAP_STYLE,
      center: [140, 20],
      zoom: 4,
    });

    map.addControl(new maplibregl.NavigationControl({ showCompass: true }), "top-right");

    map.on("load", () => {
      setMapLoaded(true);
    });

    mapRef.current = map;

    return () => {
      map.remove();
      mapRef.current = null;
    };
  }, []);

  // Update GeoJSON layers when forecast or revealed state changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded || !forecast) return;

    // Clean up previous layers & sources
    const layerIds = [
      "past-track-line",
      "past-track-points",
      "predicted-track-glow",
      "predicted-track-line",
      "predicted-track-points",
      "observed-track-line",
      "observed-track-points",
      "issue-point-pulse",
      "issue-point",
      "active-horizon-point",
    ];

    layerIds.forEach((id) => {
      if (map.getLayer(id)) map.removeLayer(id);
    });
    if (map.getSource("forecast-geojson")) map.removeSource("forecast-geojson");
    if (map.getSource("active-horizon-source")) map.removeSource("active-horizon-source");

    // Build dynamic antimeridian-safe GeoJSON directly from forecast state
    // (ensures freshly computed forecasts immediately update the map and
    // observed future tracks are never mounted until revealed === true)
    const mapGeoJson = buildForecastFeatureCollection(forecast, revealed);
    map.addSource("forecast-geojson", {
      type: "geojson",
      data: mapGeoJson as any,
    });

    // 1. Past observed track (solid slate-cyan line)
    map.addLayer({
      id: "past-track-line",
      type: "line",
      source: "forecast-geojson",
      filter: ["==", ["get", "track_type"], "past_observed"],
      paint: {
        "line-color": "#0ea5e9",
        "line-width": 3,
        "line-opacity": 0.8,
      },
    });

    // 2. Past track points
    map.addLayer({
      id: "past-track-points",
      type: "circle",
      source: "forecast-geojson",
      filter: ["==", ["get", "point_type"], "past_fix"],
      paint: {
        "circle-radius": 4,
        "circle-color": "#38bdf8",
        "circle-stroke-width": 1,
        "circle-stroke-color": "#082f49",
      },
    });

    // 3. Predicted future track glow (cyan)
    map.addLayer({
      id: "predicted-track-glow",
      type: "line",
      source: "forecast-geojson",
      filter: ["==", ["get", "track_type"], "predicted_future"],
      paint: {
        "line-color": "#06b6d4",
        "line-width": 8,
        "line-opacity": 0.35,
        "line-blur": 4,
      },
    });

    // 4. Predicted future track line (bright dashed cyan line)
    map.addLayer({
      id: "predicted-track-line",
      type: "line",
      source: "forecast-geojson",
      filter: ["==", ["get", "track_type"], "predicted_future"],
      paint: {
        "line-color": "#22d3ee",
        "line-width": 3,
        "line-dasharray": [3, 2],
      },
    });

    // 5. Predicted track points (+6, +12, +18, +24h markers)
    map.addLayer({
      id: "predicted-track-points",
      type: "circle",
      source: "forecast-geojson",
      filter: ["==", ["get", "point_type"], "predicted_fix"],
      paint: {
        "circle-radius": 6,
        "circle-color": "#06b6d4",
        "circle-stroke-width": 2,
        "circle-stroke-color": "#ffffff",
      },
    });

    // 6. Issue point (Current Observation)
    map.addLayer({
      id: "issue-point-pulse",
      type: "circle",
      source: "forecast-geojson",
      filter: ["==", ["get", "point_type"], "issue_center"],
      paint: {
        "circle-radius": 10,
        "circle-color": "#38bdf8",
        "circle-opacity": 0.3,
      },
    });

    map.addLayer({
      id: "issue-point",
      type: "circle",
      source: "forecast-geojson",
      filter: ["==", ["get", "point_type"], "issue_center"],
      paint: {
        "circle-radius": 6,
        "circle-color": "#ffffff",
        "circle-stroke-width": 2,
        "circle-stroke-color": "#0284c7",
      },
    });

    // 7. Ground Truth Observed Track (ONLY REVEALED ON DEMAND!)
    if (revealed) {
      map.addLayer({
        id: "observed-track-line",
        type: "line",
        source: "forecast-geojson",
        filter: ["==", ["get", "track_type"], "future_observed"],
        paint: {
          "line-color": "#f59e0b", // Amber/Gold for actual ground truth
          "line-width": 2.5,
          "line-dasharray": [1, 2],
          "line-opacity": 0.9,
        },
      });

      map.addLayer({
        id: "observed-track-points",
        type: "circle",
        source: "forecast-geojson",
        filter: ["==", ["get", "point_type"], "observed_fix"],
        paint: {
          "circle-radius": 5,
          "circle-color": "#f59e0b",
          "circle-stroke-width": 1.5,
          "circle-stroke-color": "#ffffff",
        },
      });
    }

    // Zoom/Fit to forecast trajectory bounds
    const coords: [number, number][] = [];
    if (forecast.issue_center.lon !== null && forecast.issue_center.lat !== null) {
      coords.push([forecast.issue_center.lon, forecast.issue_center.lat]);
    }
    forecast.history.forEach((h) => {
      if (h.lon !== null && h.lat !== null) coords.push([h.lon, h.lat]);
    });
    forecast.forecast.forecast_centers.forEach((c) => {
      if (c.lon !== null && c.lat !== null) coords.push([c.lon, c.lat]);
    });
    if (revealed && forecast.observed_outcomes.observed_centers) {
      forecast.observed_outcomes.observed_centers.forEach((c) => {
        if (c.lon !== null && c.lat !== null) coords.push([c.lon, c.lat]);
      });
    }

    if (coords.length > 0) {
      const lons = coords.map((c) => c[0]);
      const lats = coords.map((c) => c[1]);
      const minLon = Math.min(...lons);
      const maxLon = Math.max(...lons);
      const minLat = Math.min(...lats);
      const maxLat = Math.max(...lats);

      const pad = 1.5;
      if (maxLon - minLon > 180) {
        const lons360 = lons.map((l) => (l < 0 ? l + 360 : l));
        const minLon360 = Math.min(...lons360);
        const maxLon360 = Math.max(...lons360);
        map.fitBounds(
          [
            [minLon360 - pad, Math.max(-85, minLat - pad)],
            [maxLon360 + pad, Math.min(85, maxLat + pad)],
          ],
          { padding: 60, duration: 800 }
        );
      } else {
        map.fitBounds(
          [
            [minLon - pad, Math.max(-85, minLat - pad)],
            [maxLon + pad, Math.min(85, maxLat + pad)],
          ],
          { padding: 60, duration: 800 }
        );
      }
    }
  }, [forecast, revealed, mapLoaded]);

  // Active Horizon Indicator Marker (supports smooth visual interpolation between 6h horizons)
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded || !forecast) return;

    const getCoordAtDiscreteHour = (h: number): [number, number] | null => {
      if (h === 0) {
        return forecast.issue_center.lon !== null && forecast.issue_center.lat !== null
          ? [forecast.issue_center.lon, forecast.issue_center.lat]
          : null;
      }
      const fc = forecast.forecast.forecast_centers.find((c) => c.horizon_hours === h);
      return fc && fc.lon !== null && fc.lat !== null ? [fc.lon, fc.lat] : null;
    };

    let targetCoord: [number, number] | null = null;
    const hCont = animatedHour !== null ? Math.min(24, Math.max(0, animatedHour)) : activeHorizon;
    const lowerH = Math.floor(hCont / 6) * 6;
    const upperH = Math.min(24, lowerH + 6);
    const frac = upperH > lowerH ? (hCont - lowerH) / (upperH - lowerH) : 0;

    const c0 = getCoordAtDiscreteHour(lowerH);
    const c1 = getCoordAtDiscreteHour(upperH);
    if (c0 && c1 && frac > 0) {
      let lon0 = c0[0];
      let lon1 = c1[0];
      if (Math.abs(lon1 - lon0) > 180) {
        if (lon0 < 0) lon0 += 360;
        if (lon1 < 0) lon1 += 360;
      }
      let interpLon = lon0 + frac * (lon1 - lon0);
      if (interpLon > 180) interpLon -= 360;
      const interpLat = c0[1] + frac * (c1[1] - c0[1]);
      targetCoord = [interpLon, interpLat];
    } else {
      targetCoord = c0 || getCoordAtDiscreteHour(activeHorizon);
    }

    if (!targetCoord) return;

    const featureData = {
      type: "Feature" as const,
      geometry: {
        type: "Point" as const,
        coordinates: targetCoord,
      },
      properties: {},
    };

    const existing = map.getSource("active-horizon-source") as
      | maplibregl.GeoJSONSource
      | undefined;
    if (existing) {
      existing.setData(featureData);
    } else {
      map.addSource("active-horizon-source", {
        type: "geojson",
        data: featureData,
      });

      map.addLayer({
        id: "active-horizon-point",
        type: "circle",
        source: "active-horizon-source",
        paint: {
          "circle-radius": 14,
          "circle-color": "transparent",
          "circle-stroke-width": 3,
          "circle-stroke-color": "#22d3ee",
        },
      });
    }
  }, [activeHorizon, animatedHour, forecast, mapLoaded]);

  return (
    <div className={`relative rounded-xl overflow-hidden border border-slate-800 ${className}`}>
      <div ref={mapContainer} className="w-full h-full" />

      {/* Trajectory Legend Overlay */}
      <div className="absolute top-3 left-3 z-10 bg-slate-950/90 border border-slate-800/90 rounded-lg p-3 text-xs backdrop-blur-sm space-y-2 shadow-lg">
        <div className="font-semibold text-slate-200">Track Trajectory Key</div>
        <div className="space-y-1.5 text-slate-400">
          <div className="flex items-center gap-2">
            <span className="w-5 h-1 rounded bg-sky-500" />
            <span>Observed Past (≤ 72h)</span>
          </div>
          <div className="flex items-center gap-2">
            <span className="w-5 h-1 rounded bg-cyan-400 border-dashed" style={{ borderBottom: "2px dashed #22d3ee" }} />
            <span className="text-cyan-300 font-medium">Model Predicted (+6 to +24h)</span>
          </div>
          {revealed ? (
            <div className="flex items-center gap-2">
              <span className="w-5 h-1 rounded bg-amber-400" style={{ borderBottom: "2px dotted #f59e0b" }} />
              <span className="text-amber-300 font-medium">Observed Ground Truth (Post-Event)</span>
            </div>
          ) : (
            <div className="text-[11px] text-slate-500 italic pt-0.5">
              Ground truth hidden until revealed
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
