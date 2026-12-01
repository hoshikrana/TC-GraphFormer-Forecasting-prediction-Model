"use client";

import React, { useEffect, useState, useMemo } from "react";
import Link from "next/link";
import dynamic from "next/dynamic";
import {
  fetchCatalog,
  fetchStorm,
} from "@/lib/api";
import {
  CatalogData,
  StormSummary,
  StormDetail,
  SampleTimelineItem,
} from "@/lib/types";
import {
  getBasinFullName,
  getSaffirSimpsonCategory,
  formatUtcIso,
  cn,
} from "@/lib/utils";
import {
  Search,
  Filter,
  Compass,
  Radar,
  Activity,
  Calendar,
  Wind,
  Gauge,
  ArrowRight,
  ChevronRight,
  Layers,
  Clock,
  Radio,
  ExternalLink,
} from "lucide-react";

// Dynamically import StormMap with SSR disabled to prevent window/WebGL errors during static build
const StormMap = dynamic(() => import("@/components/StormMap"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-[550px] rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-center text-slate-500">
      <div className="flex flex-col items-center gap-2">
        <Radar className="w-8 h-8 animate-spin text-cyan-500" />
        <span className="text-sm">Initializing MapLibre GL projection...</span>
      </div>
    </div>
  ),
});

export default function StormExplorerPage() {
  const [catalog, setCatalog] = useState<CatalogData | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Filters
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedBasin, setSelectedBasin] = useState<string>("ALL");
  const [selectedSeason, setSelectedSeason] = useState<string>("ALL");

  // Selected storm & detail
  const [selectedStormId, setSelectedStormId] = useState<string | null>(null);
  const [stormDetail, setStormDetail] = useState<StormDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);
  const [selectedSampleIndex, setSelectedSampleIndex] = useState<number>(0);

  // Load catalog on mount
  useEffect(() => {
    fetchCatalog()
      .then((data) => {
        setCatalog(data);
        if (data.storms && data.storms.length > 0) {
          setSelectedStormId(data.storms[0].storm_id);
        }
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message || "Failed to load storm catalog.");
        setLoading(false);
      });
  }, []);

  // Load storm detail when selectedStormId changes
  useEffect(() => {
    if (!selectedStormId) return;
    setLoadingDetail(true);
    fetchStorm(selectedStormId)
      .then((detail) => {
        setStormDetail(detail);
        setSelectedSampleIndex(0);
        setLoadingDetail(false);
      })
      .catch((err) => {
        console.error(err);
        setLoadingDetail(false);
      });
  }, [selectedStormId]);

  // Derived filter options
  const basins = useMemo(() => {
    if (!catalog) return [];
    const set = new Set(catalog.storms.map((s) => s.basin));
    return Array.from(set).sort();
  }, [catalog]);

  const seasons = useMemo(() => {
    if (!catalog) return [];
    const set = new Set(catalog.storms.map((s) => s.season));
    return Array.from(set).sort((a, b) => b - a);
  }, [catalog]);

  // Filtered storm list
  const filteredStorms = useMemo(() => {
    if (!catalog) return [];
    return catalog.storms.filter((s) => {
      const matchBasin = selectedBasin === "ALL" || s.basin === selectedBasin;
      const matchSeason = selectedSeason === "ALL" || s.season.toString() === selectedSeason;
      const query = searchQuery.trim().toLowerCase();
      const matchQuery =
        !query ||
        s.storm_id.toLowerCase().includes(query) ||
        (s.storm_name && s.storm_name.toLowerCase().includes(query));
      return matchBasin && matchSeason && matchQuery;
    });
  }, [catalog, selectedBasin, selectedSeason, searchQuery]);

  const currentSample: SampleTimelineItem | null = useMemo(() => {
    if (!stormDetail || !stormDetail.samples_timeline) return null;
    return stormDetail.samples_timeline[selectedSampleIndex] || null;
  }, [stormDetail, selectedSampleIndex]);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full flex-1 flex flex-col">
      {/* Page Header */}
      <div className="mb-6">
        <div className="flex items-center gap-2 text-xs font-semibold text-cyan-400 uppercase tracking-wider mb-1">
          <Radar className="w-4 h-4" />
          <span>Historical Archive & Observation Explorer</span>
        </div>
        <h1 className="text-3xl font-bold text-white tracking-tight">
          Storm Trajectory & Overpass Explorer
        </h1>
        <p className="text-sm text-slate-400 mt-1">
          Inspect 17 verified validation storms across 5 ocean basins. Select a cyclone to review its multi-sensor trajectory, observation fixes, and individual overpass footprints.
        </p>
      </div>

      {loading ? (
        <div className="flex-1 flex items-center justify-center py-20">
          <div className="flex flex-col items-center gap-3">
            <Radar className="w-10 h-10 animate-spin text-cyan-500" />
            <span className="text-sm text-slate-400">Loading historical validation catalog...</span>
          </div>
        </div>
      ) : error ? (
        <div className="p-6 rounded-xl bg-red-950/40 border border-red-800 text-red-300">
          <p className="font-semibold">Error Loading Data</p>
          <p className="text-sm mt-1">{error}</p>
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
          {/* Left Column: Filter Bar & Storm List (4 cols) */}
          <div className="lg:col-span-4 space-y-4">
            {/* Search and Filters Card */}
            <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-3">
              <div className="relative">
                <Search className="absolute left-3 top-2.5 w-4 h-4 text-slate-400" />
                <input
                  type="text"
                  placeholder="Search storm name or ID..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full pl-9 pr-4 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-cyan-500 transition-colors"
                />
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <div>
                  <label className="block text-slate-400 mb-1 font-medium">Basin</label>
                  <select
                    value={selectedBasin}
                    onChange={(e) => setSelectedBasin(e.target.value)}
                    className="w-full px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-slate-300 focus:outline-none focus:border-cyan-500"
                  >
                    <option value="ALL">All Basins</option>
                    {basins.map((b) => (
                      <option key={b} value={b}>
                        {b} ({getBasinFullName(b)})
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-slate-400 mb-1 font-medium">Season</label>
                  <select
                    value={selectedSeason}
                    onChange={(e) => setSelectedSeason(e.target.value)}
                    className="w-full px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-slate-300 focus:outline-none focus:border-cyan-500"
                  >
                    <option value="ALL">All Years</option>
                    {seasons.map((y) => (
                      <option key={y} value={y}>
                        {y}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="text-[11px] text-slate-400 flex items-center justify-between pt-1">
                <span>Showing {filteredStorms.length} of {catalog?.total_supported_storms || 17} storms</span>
                {selectedBasin !== "ALL" || selectedSeason !== "ALL" || searchQuery ? (
                  <button
                    onClick={() => {
                      setSelectedBasin("ALL");
                      setSelectedSeason("ALL");
                      setSearchQuery("");
                    }}
                    className="text-cyan-400 hover:underline"
                  >
                    Reset filters
                  </button>
                ) : null}
              </div>
            </div>

            {/* Storm List */}
            <div className="space-y-2 max-h-[580px] overflow-y-auto pr-1">
              {filteredStorms.length === 0 ? (
                <div className="p-8 text-center bg-slate-900/40 rounded-xl border border-slate-800 text-slate-500 text-sm">
                  No storms match your filters.
                </div>
              ) : (
                filteredStorms.map((storm) => {
                  const isSelected = storm.storm_id === selectedStormId;
                  const cat = getSaffirSimpsonCategory(storm.peak_vmax_kt);

                  return (
                    <button
                      key={storm.storm_id}
                      onClick={() => setSelectedStormId(storm.storm_id)}
                      className={cn(
                        "w-full text-left p-3.5 rounded-xl border transition-all flex items-center justify-between group",
                        isSelected
                          ? "bg-slate-900 border-cyan-500/80 shadow-md shadow-cyan-500/10"
                          : "bg-slate-950/60 border-slate-800/80 hover:bg-slate-900/70 hover:border-slate-700"
                      )}
                    >
                      <div className="space-y-1">
                        <div className="flex items-center gap-2">
                          <span className="font-bold text-sm text-white group-hover:text-cyan-300 transition-colors">
                            {storm.storm_name || "UNNAMED"}
                          </span>
                          <span className="font-mono text-xs text-slate-400">
                            ({storm.storm_id})
                          </span>
                        </div>
                        <div className="flex items-center gap-2 text-xs text-slate-400">
                          <span>{storm.season}</span>
                          <span>•</span>
                          <span>{storm.basin}</span>
                          <span>•</span>
                          <span>{storm.overpass_count} overpasses</span>
                        </div>
                      </div>

                      <div className="text-right">
                        <div className={cn("text-xs font-semibold px-2 py-0.5 rounded-full inline-block", cat.bgColor, cat.color)}>
                          {cat.label}
                        </div>
                        <div className="text-[11px] text-slate-500 font-mono mt-0.5">
                          {storm.peak_vmax_kt !== null ? `${storm.peak_vmax_kt} kt` : "—"}
                        </div>
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </div>

          {/* Right Column: Storm Details, Map & Overpass Scrubber (8 cols) */}
          <div className="lg:col-span-8 space-y-6">
            {stormDetail ? (
              <>
                {/* Storm Header Info Card */}
                <div className="p-5 rounded-xl bg-slate-900/60 border border-slate-800 flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2">
                      <h2 className="text-2xl font-bold text-white">
                        {stormDetail.storm_name || "UNNAMED"}
                      </h2>
                      <span className="text-sm font-mono text-cyan-400 px-2 py-0.5 rounded bg-slate-950 border border-slate-800">
                        {stormDetail.storm_id}
                      </span>
                    </div>
                    <div className="text-xs text-slate-400 mt-1 flex items-center gap-3">
                      <span>Basin: <strong>{getBasinFullName(stormDetail.basin)} ({stormDetail.basin})</strong></span>
                      <span>•</span>
                      <span>Season: <strong>{stormDetail.season}</strong></span>
                      <span>•</span>
                      <span>Lifespan: <strong>{formatUtcIso(stormDetail.date_start_utc)} → {formatUtcIso(stormDetail.date_end_utc)}</strong></span>
                    </div>
                  </div>

                  <Link
                    href={`/forecast/?storm=${stormDetail.storm_id}&sample=${currentSample?.sample_id || ""}`}
                    className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-semibold text-xs transition-all shadow-md"
                  >
                    <Activity className="w-4 h-4" />
                    <span>Open in Forecast Studio</span>
                    <ArrowRight className="w-3.5 h-3.5" />
                  </Link>
                </div>

                {/* Map Component */}
                <div className="space-y-2">
                  <div className="flex items-center justify-between text-xs text-slate-400 px-1">
                    <span>Geographic Trajectory Map (OpenFreeMap Dark / WGS84)</span>
                    <span>Click any circle marker to select overpass fix</span>
                  </div>

                  <StormMap
                    storm={stormDetail}
                    selectedSampleIndex={selectedSampleIndex}
                    onSelectSample={(idx) => setSelectedSampleIndex(idx)}
                    className="h-[480px]"
                  />
                </div>

                {/* Overpass Timeline Scrubber */}
                <div className="p-5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-4">
                  <div className="flex items-center justify-between border-b border-slate-800/80 pb-3">
                    <div className="flex items-center gap-2">
                      <Clock className="w-4 h-4 text-cyan-400" />
                      <span className="text-sm font-semibold text-white">
                        Chronological Overpass Scrubber ({selectedSampleIndex + 1} / {stormDetail.samples_timeline.length})
                      </span>
                    </div>
                    {currentSample && (
                      <span className="text-xs font-mono text-cyan-300">
                        {currentSample.sample_id}
                      </span>
                    )}
                  </div>

                  {/* Scrubber Range Slider */}
                  <div className="space-y-1">
                    <input
                      type="range"
                      min={0}
                      max={Math.max(0, stormDetail.samples_timeline.length - 1)}
                      value={selectedSampleIndex}
                      onChange={(e) => setSelectedSampleIndex(Number(e.target.value))}
                      className="w-full accent-cyan-400 cursor-pointer"
                    />
                    <div className="flex items-center justify-between text-[11px] text-slate-500 font-mono">
                      <span>Start: {formatUtcIso(stormDetail.date_start_utc)}</span>
                      <span>End: {formatUtcIso(stormDetail.date_end_utc)}</span>
                    </div>
                  </div>

                  {/* Current Sample Status Details */}
                  {currentSample && (
                    <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 pt-2 text-xs">
                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                        <div className="text-slate-500 mb-0.5">Timestamp (UTC)</div>
                        <div className="font-mono font-semibold text-slate-200">
                          {formatUtcIso(currentSample.timestamp_utc)}
                        </div>
                      </div>

                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                        <div className="text-slate-500 mb-0.5">Observed Intensity</div>
                        <div className="font-mono font-semibold text-cyan-400">
                          {currentSample.vmax_kt !== null ? `${currentSample.vmax_kt} kt` : "N/A"}
                          <span className="text-slate-400 font-normal ml-1">
                            ({getSaffirSimpsonCategory(currentSample.vmax_kt).label})
                          </span>
                        </div>
                      </div>

                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                        <div className="text-slate-500 mb-0.5">Vortex Center</div>
                        <div className="font-mono font-semibold text-slate-200">
                          {currentSample.lat?.toFixed(2)}°N, {currentSample.lon?.toFixed(2)}°E
                        </div>
                      </div>

                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                        <div className="text-slate-500 mb-0.5">Sensor Availability</div>
                        <div className="flex flex-wrap gap-1 mt-0.5">
                          {currentSample.available_modalities.map((mod) => (
                            <span
                              key={mod}
                              className="text-[10px] px-1.5 py-0.5 rounded bg-slate-800 text-cyan-300 font-mono"
                            >
                              {mod}
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}
                </div>
              </>
            ) : (
              <div className="p-12 text-center rounded-xl bg-slate-900/40 border border-slate-800 text-slate-400">
                Select a storm from the left to view details and trajectory.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

