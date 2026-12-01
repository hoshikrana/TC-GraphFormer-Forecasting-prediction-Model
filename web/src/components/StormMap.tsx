"use client";

import React, { useEffect, useRef, useState, useCallback } from "react";
import { Map as MapLibreMap, NavigationControl, GeoJSONSource, setWorkerUrl } from "maplibre-gl";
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

    setWorkerUrl("/maplibre/maplibre-gl-worker.mjs");
    const map = new MapLibreMap({
      container: mapContainer.current,
      style: DARK_MAP_STYLE,
      center: [140, 20],
      zoom: 3,
      interactive,
    });

    map.addControl(new NavigationControl({ showCompass: true }), "top-right");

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

    // 1. Observed Track Line (restrained meteorological blue)
    map.addLayer({
      id: "storm-line",
      type: "line",
      source: "storm-trajectory",
      filter: ["==", "$type", "LineString"],
      paint: {
        "line-color": "#6EA8CE",
        "line-width": 2.4,
        "line-opacity": 0.9,
      },
    });

    // 2. Observation Fix Points colored by Saffir-Simpson intensity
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
          "#7B8C9E", // TD (<34kt)
          34, "#6EA8CE", // TS (34-63kt)
          64, "#D9C359", // Cat 1-2 (64-95kt)
          96, "#E0824F", // Cat 3-4 (96-136kt)
          137, "#C94A6A", // Cat 5 (>=137kt)
        ],
        "circle-stroke-width": 1.2,
        "circle-stroke-color": "#0D141C",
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
      | GeoJSONSource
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
          "circle-radius": 14,
          "circle-color": "#4CA6A2",
          "circle-opacity": 0.2,
          "circle-stroke-width": 2,
          "circle-stroke-color": "#4CA6A2",
        },
      });

      map.addLayer({
        id: "storm-point-selected-core",
        type: "circle",
        source: "selected-point-source",
        paint: {
          "circle-radius": 5,
          "circle-color": "#E7EDF3",
          "circle-stroke-width": 2,
          "circle-stroke-color": "#0D141C",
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
    <div className={`relative rounded-lg overflow-hidden border border-[#263545] ${className}`}>
      <div ref={mapContainer} className="w-full h-full" />
      {/* Legend Overlay */}
      <div className="absolute bottom-3 left-3 z-10 bg-[#0D141C]/92 border border-[#263545] rounded-md p-2.5 text-[11px] space-y-1.5">
        <div className="font-semibold text-[#E7EDF3]">Saffir-Simpson Intensity</div>
        <div className="grid grid-cols-2 gap-x-3 gap-y-1 text-[#8D9BA8]">
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#7B8C9E]" />
            <span>TD (&lt;34 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#6EA8CE]" />
            <span>TS (34–63 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#D9C359]" />
            <span>Cat 1–2 (64–95 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#E0824F]" />
            <span>Cat 3–4 (96–136 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#C94A6A]" />
            <span>Cat 5 (&ge;137 kt)</span>
          </div>
          <div className="flex items-center gap-1.5">
            <span className="w-2.5 h-2.5 rounded-full bg-[#E7EDF3] border-2 border-[#4CA6A2]" />
            <span className="text-[#E7EDF3]">Active Fix</span>
          </div>
        </div>
      </div>
    </div>
  );
}
