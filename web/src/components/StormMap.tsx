"use client";

import React, { useEffect, useRef, useState } from "react";
import maplibregl, { Map as MapLibreMap } from "maplibre-gl";
import { StormDetail } from "@/lib/types";

interface StormMapProps {
  storm?: StormDetail | null;
  selectedSampleIndex?: number | null;
  onSelectSample?: (index: number) => void;
  className?: string;
  interactive?: boolean;
}

// 100% free, open-source, keyless MapLibre GL dark vector style (OpenFreeMap)
const DARK_MAP_STYLE = "https://tiles.openfreemap.org/styles/dark";

export default function StormMap({
  storm,
  selectedSampleIndex = null,
  onSelectSample,
  className = "w-full h-[550px]",
  interactive = true,
}: StormMapProps) {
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
      zoom: 3,
      interactive: interactive,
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

    // Remove existing layers & sources if any
    if (map.getLayer("storm-point-selected")) map.removeLayer("storm-point-selected");
    if (map.getLayer("storm-points")) map.removeLayer("storm-points");
    if (map.getLayer("storm-line-glow")) map.removeLayer("storm-line-glow");
    if (map.getLayer("storm-line")) map.removeLayer("storm-line");
    if (map.getSource("storm-trajectory")) map.removeSource("storm-trajectory");

    if (!storm || !storm.trajectory_geojson) return;

    // Add source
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
        "line-opacity": 0.35,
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
        "line-color": "#38bdf8",
        "line-width": 2.5,
      },
    });

    // 3. Points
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
          20, 3,
          64, 5,
          100, 7,
          140, 9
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
        "circle-stroke-width": 1.5,
        "circle-stroke-color": "#ffffff",
      },
    });

    // Fit bounds to storm (antimeridian-safe for Pacific storms crossing +/-180 deg)
    const validPts = (storm.samples_timeline || []).filter(
      (s) => s.lon !== null && s.lat !== null
    );
    if (validPts.length > 0) {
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
          { padding: 40, duration: 1000 }
        );
      } else {
        map.fitBounds(
          [
            [rawMinLon - pad, Math.max(-85, minLat - pad)],
            [rawMaxLon + pad, Math.min(85, maxLat + pad)],
          ],
          { padding: 40, duration: 1000 }
        );
      }
    }

    // Click handler for points
    const handlePointClick = (e: any) => {
      if (!e.features || !e.features[0]) return;
      const feat = e.features[0];
      const sampleId = feat.properties?.sample_id;
      if (sampleId && onSelectSample && storm.samples_timeline) {
        const idx = storm.samples_timeline.findIndex((s) => s.sample_id === sampleId);
        if (idx !== -1) {
          onSelectSample(idx);
        }
      }
    };

    map.on("click", "storm-points", handlePointClick);

    // Cursor pointer on hover
    map.on("mouseenter", "storm-points", () => {
      map.getCanvas().style.cursor = "pointer";
    });
    map.on("mouseleave", "storm-points", () => {
      map.getCanvas().style.cursor = "";
    });

  }, [storm, mapLoaded, onSelectSample]);

  // Highlight selected sample point
  useEffect(() => {
    const map = mapRef.current;
    if (!map || !mapLoaded || !storm) return;

    if (map.getLayer("storm-point-selected")) {
      map.removeLayer("storm-point-selected");
    }
    if (map.getSource("selected-point-source")) {
      map.removeSource("selected-point-source");
    }

    if (selectedSampleIndex === null || !storm.samples_timeline[selectedSampleIndex]) {
      return;
    }

    const cur = storm.samples_timeline[selectedSampleIndex];
    if (cur.lon === null || cur.lat === null) return;

    map.addSource("selected-point-source", {
      type: "geojson",
      data: {
        type: "Feature",
        geometry: {
          type: "Point",
          coordinates: [cur.lon, cur.lat],
        },
        properties: {},
      },
    });

    map.addLayer({
      id: "storm-point-selected",
      type: "circle",
      source: "selected-point-source",
      paint: {
        "circle-radius": 12,
        "circle-color": "transparent",
        "circle-stroke-width": 3,
        "circle-stroke-color": "#38bdf8",
      },
    });
  }, [selectedSampleIndex, storm, mapLoaded]);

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
            <span>TS (34-63 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-amber-500" />
            <span>Cat 1-2 (64-95 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-red-500" />
            <span>Cat 3-4 (96-136 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-pink-500" />
            <span>Cat 5 (≥137 kt)</span>
          </div>
        </div>
      </div>
    </div>
  );
}
