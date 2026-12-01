"use client";

import React, { useEffect, useRef, useState, useCallback } from "react";
import maplibregl, { Map as MapLibreMap } from "maplibre-gl";
import { StormDetail } from "@/lib/types";

interface StormMapProps {
  storm?: StormDetail | null;
  selectedSampleIndex?: number | null;
  onSelectSample?: (index: number) => void;
  autoFollow?: boolean;
  resetSignal?: number;
  className?: string;
  interactive?: boolean;
}

// 100% free, open-source, keyless MapLibre GL dark vector style (OpenFreeMap)
const DARK_MAP_STYLE = "https://tiles.openfreemap.org/styles/dark";

export default function StormMap({
  storm,
  selectedSampleIndex = null,
  onSelectSample,
  autoFollow = false,
  resetSignal = 0,
  className = "w-full h-[520px]",
  interactive = true,
}: StormMapProps) {
  const mapContainer = useRef<HTMLDivElement>(null);
  const mapRef = useRef<MapLibreMap | null>(null);
  const [mapLoaded, setMapLoaded] = useState(false);

  const fitStormBounds = useCallback((map: MapLibreMap, targetStorm: StormDetail) => {
    const validPts = (targetStorm.samples_timeline || []).filter(
      (s) => s.lon !== null && s.lat !== null
    );
    if (validPts.length === 0) return;

    const lons = validPts.map((s) => s.lon as number);
    const lats = validPts.map((s) => s.lat as number);
    const minLat = Math.min(...lats);
    const maxLat = Math.max(...lats);
    const rawMinLon = Math.min(...lons);
    const rawMaxLon = Math.max(...lons);
    const pad = 3;

    if (rawMaxLon - rawMinLon > 180) {
      // Normalize to [0, 360] so MapLibre centers cleanly on the antimeridian
      const lons360 = lons.map((l) => (l < 0 ? l + 360 : l));
      const minLon360 = Math.min(...lons360);
      const maxLon360 = Math.max(...lons360);
      map.fitBounds(
        [
          [minLon360 - pad, Math.max(-85, minLat - pad)],
          [maxLon360 + pad, Math.min(85, maxLat + pad)],
        ],
        { padding: 44, duration: 850 }
      );
    } else {
      map.fitBounds(
        [
          [rawMinLon - pad, Math.max(-85, minLat - pad)],
          [rawMaxLon + pad, Math.min(85, maxLat + pad)],
        ],
        { padding: 44, duration: 850 }
      );
    }
  }, []);

  // Initialize Map
  useEffect(() => {
    if (!mapContainer.current || mapRef.current) return;

    const map = new maplibregl.Map({
      container: mapContainer.current,
      style: DARK_MAP_STYLE,
      center: [140, 20],
      zoom: 3,
      interactive,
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
  }, [interactive]);

  // Update Trajectory layers when storm changes
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded) return;

    const removeIfPresent = (id: string) => {
      if (map.getLayer(id)) map.removeLayer(id);
    };
    removeIfPresent("storm-point-selected-halo");
    removeIfPresent("storm-point-selected-core");
    removeIfPresent("storm-points");
    removeIfPresent("storm-line-glow");
    removeIfPresent("storm-line");
    if (map.getSource("selected-point-source")) map.removeSource("selected-point-source");
    if (map.getSource("storm-trajectory")) map.removeSource("storm-trajectory");

    if (!storm || !storm.trajectory_geojson) return;

    map.addSource("storm-trajectory", {
      type: "geojson",
      data: storm.trajectory_geojson as any,
    });

    // 1. Line Glow
    map.addLayer({
      id: "storm-line-glow",
      type: "line",
      source: "storm-trajectory",
      filter: ["==", "$type", "LineString"],
      paint: {
        "line-color": "#06b6d4",
        "line-width": 6,
        "line-opacity": 0.3,
        "line-blur": 3,
      },
    });

    // 2. Line Core
    map.addLayer({
      id: "storm-line",
      type: "line",
      source: "storm-trajectory",
      filter: ["==", "$type", "LineString"],
      paint: {
        "line-color": "#22d3ee",
        "line-width": 2.4,
        "line-opacity": 0.9,
      },
    });

    // 3. Observation Fix Points colored by Saffir-Simpson intensity
    map.addLayer({
      id: "storm-points",
      type: "circle",
      source: "storm-trajectory",
      filter: ["==", "$type", "Point"],
      paint: {
        "circle-radius": [
          "interpolate",
          ["linear"],
          ["coalesce", ["get", "vmax_kt"], 30],
          20, 4,
          64, 5.5,
          96, 7,
          137, 8.5,
        ],
        "circle-color": [
          "step",
          ["coalesce", ["get", "vmax_kt"], 0],
          "#64748b", // TD (<34kt)
          34, "#0284c7", // TS (34-63kt)
          64, "#f59e0b", // Cat 1-2 (64-95kt)
          96, "#ef4444", // Cat 3-4 (96-136kt)
          137, "#ec4899", // Cat 5 (>=137kt)
        ],
        "circle-stroke-width": 1.2,
        "circle-stroke-color": "#ffffff",
      },
    });

    fitStormBounds(map, storm);

    const handlePointClick = (e: any) => {
      if (!e.features || !e.features[0]) return;
      const sampleId = e.features[0].properties?.sample_id;
      if (sampleId && onSelectSample && storm.samples_timeline) {
        const idx = storm.samples_timeline.findIndex((s) => s.sample_id === sampleId);
        if (idx !== -1) onSelectSample(idx);
      }
    };
    const handleEnter = () => {
      map.getCanvas().style.cursor = "pointer";
    };
    const handleLeave = () => {
      map.getCanvas().style.cursor = "";
    };

    map.on("click", "storm-points", handlePointClick);
    map.on("mouseenter", "storm-points", handleEnter);
    map.on("mouseleave", "storm-points", handleLeave);

    return () => {
      map.off("click", "storm-points", handlePointClick);
      map.off("mouseenter", "storm-points", handleEnter);
      map.off("mouseleave", "storm-points", handleLeave);
    };
  }, [storm, mapLoaded, onSelectSample, fitStormBounds]);

  // Reset Map camera when user clicks Reset Map
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded || !storm || resetSignal === 0) return;
    fitStormBounds(map, storm);
  }, [resetSignal, storm, mapLoaded, fitStormBounds]);

  // Dynamic storm-center marker that follows real selected observation
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded || !storm) return;

    if (selectedSampleIndex === null || !storm.samples_timeline[selectedSampleIndex]) {
      return;
    }

    const cur = storm.samples_timeline[selectedSampleIndex];
    if (cur.lon === null || cur.lat === null) return;

    const pointGeoJson = {
      type: "Feature" as const,
      geometry: {
        type: "Point" as const,
        coordinates: [cur.lon, cur.lat],
      },
      properties: {
        vmax_kt: cur.vmax_kt,
      },
    };

    const existingSource = map.getSource("selected-point-source") as
      | maplibregl.GeoJSONSource
      | undefined;

    if (existingSource) {
      existingSource.setData(pointGeoJson);
    } else {
      map.addSource("selected-point-source", {
        type: "geojson",
        data: pointGeoJson,
      });

      map.addLayer({
        id: "storm-point-selected-halo",
        type: "circle",
        source: "selected-point-source",
        paint: {
          "circle-radius": 16,
          "circle-color": "#22d3ee",
          "circle-opacity": 0.22,
          "circle-stroke-width": 2.5,
          "circle-stroke-color": "#38bdf8",
        },
      });

      map.addLayer({
        id: "storm-point-selected-core",
        type: "circle",
        source: "selected-point-source",
        paint: {
          "circle-radius": 5.5,
          "circle-color": "#ffffff",
          "circle-stroke-width": 2.5,
          "circle-stroke-color": "#0284c7",
        },
      });
    }

    if (autoFollow) {
      map.easeTo({
        center: [cur.lon, cur.lat],
        duration: 380,
        essential: true,
      });
    }
  }, [selectedSampleIndex, storm, mapLoaded, autoFollow]);

  return (
    <div className={`relative rounded-xl overflow-hidden border border-slate-800 ${className}`}>
      <div ref={mapContainer} className="w-full h-full" />
      {/* Legend Overlay */}
      <div className="absolute bottom-3 left-3 z-10 bg-slate-950/90 border border-slate-800/90 rounded-lg p-2.5 text-[11px] backdrop-blur-sm space-y-1.5 shadow-lg">
        <div className="font-semibold text-slate-300">Saffir-Simpson Intensity</div>
        <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-slate-400">
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-slate-500" />
            <span>TD (&lt;34 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-sky-600" />
            <span>TS (34–63 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-amber-500" />
            <span>Cat 1–2 (64–95 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-red-500" />
            <span>Cat 3–4 (96–136 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-pink-500" />
            <span>Cat 5 (&ge;137 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-white border-2 border-cyan-400" />
            <span className="text-cyan-300">Active Fix</span>
          </div>
        </div>
      </div>
    </div>
  );
}
