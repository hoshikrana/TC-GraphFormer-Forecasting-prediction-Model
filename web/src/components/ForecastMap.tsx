"use client";

import React, { useEffect, useRef, useState } from "react";
import maplibregl, { Map as MapLibreMap } from "maplibre-gl";
import { ForecastRecord } from "@/lib/types";

interface ForecastMapProps {
  forecast: ForecastRecord | null;
  revealed: boolean;
  activeHorizon: number; // 0, 6, 12, 18, 24
  className?: string;
}

const DARK_MAP_STYLE: maplibregl.StyleSpecification = {
  version: 8,
  sources: {
    "carto-dark": {
      type: "raster",
      tiles: [
        "https://a.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}@2x.png",
        "https://b.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}@2x.png",
        "https://c.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}@2x.png",
        "https://d.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}@2x.png",
      ],
      tileSize: 256,
      attribution:
        '&copy; <a href="https://www.openstreetmap.org/copyright" target="_blank">OpenStreetMap</a> contributors &copy; <a href="https://carto.com/attributions" target="_blank">CARTO</a>',
    },
  },
  layers: [
    {
      id: "carto-dark-layer",
      type: "raster",
      source: "carto-dark",
      minzoom: 0,
      maxzoom: 19,
    },
  ],
};

export default function ForecastMap({
  forecast,
  revealed,
  activeHorizon,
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

    // Add forecast geojson source
    map.addSource("forecast-geojson", {
      type: "geojson",
      data: forecast.geojson as any,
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
      map.fitBounds(
        [
          [minLon - pad, minLat - pad],
          [maxLon + pad, maxLat + pad],
        ],
        { padding: 60, duration: 800 }
      );
    }
  }, [forecast, revealed, mapLoaded]);

  // Active Horizon Indicator Marker
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded || !forecast) return;

    if (map.getLayer("active-horizon-point")) map.removeLayer("active-horizon-point");
    if (map.getSource("active-horizon-source")) map.removeSource("active-horizon-source");

    let targetCoord: [number, number] | null = null;
    if (activeHorizon === 0) {
      if (forecast.issue_center.lon !== null && forecast.issue_center.lat !== null) {
        targetCoord = [forecast.issue_center.lon, forecast.issue_center.lat];
      }
    } else {
      const fc = forecast.forecast.forecast_centers.find((c) => c.horizon_hours === activeHorizon);
      if (fc && fc.lon !== null && fc.lat !== null) {
        targetCoord = [fc.lon, fc.lat];
      }
    }

    if (!targetCoord) return;

    map.addSource("active-horizon-source", {
      type: "geojson",
      data: {
        type: "Feature",
        geometry: {
          type: "Point",
          coordinates: targetCoord,
        },
        properties: {},
      },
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
  }, [activeHorizon, forecast, mapLoaded]);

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
