"use client";

import React, { useEffect, useState, useMemo, Suspense } from "react";
import Link from "next/link";
import dynamic from "next/dynamic";
import { useSearchParams } from "next/navigation";
import { fetchCatalog, fetchStorm } from "@/lib/api";
import {
  fetchSupportedComputeSamples,
  SupportedSamplesCatalog,
} from "@/lib/inferenceProvider";
import { CatalogData, StormDetail, SampleTimelineItem } from "@/lib/types";
import {
  getBasinFullName,
  getSaffirSimpsonCategory,
  formatUtcIso,
  cn,
} from "@/lib/utils";
import StormLifecycleCharts from "@/components/StormLifecycleCharts";
import {
  Search,
  Activity,
  Clock,
  ArrowRight,
  Radar,
  Play,
  Pause,
  RotateCcw,
  SkipBack,
  SkipForward,
  Crosshair,
  Compass,
  Sparkles,
  Layers,
} from "lucide-react";

const StormMap = dynamic(() => import("@/components/StormMap"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-[500px] rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-center text-slate-500">
      <div className="flex flex-col items-center gap-2">
        <Radar className="w-8 h-8 animate-spin text-cyan-500" />
        <span className="text-sm">Initializing Trajectory Map...</span>
      </div>
    </div>
  ),
});

const PLAYBACK_SPEEDS = [
  { label: "0.5×", ms: 1200 },
  { label: "1×", ms: 650 },
  { label: "2×", ms: 320 },
  { label: "4×", ms: 160 },
] as const;

const ALL_MODALITIES = ["IR", "PMW", "GPROF", "Radar", "ERA5"] as const;

function formatCoord(lat: number | null, lon: number | null): string {
  if (lat === null || lon === null) return "Not available";
  const ns = lat >= 0 ? "°N" : "°S";
  const ew = lon >= 0 ? "°E" : "°W";
  return `${Math.abs(lat).toFixed(2)}${ns}, ${Math.abs(lon).toFixed(2)}${ew}`;
}

function StormExplorerContent() {
  const searchParams = useSearchParams();
  const queryStorm = searchParams.get("storm");
  const querySample = searchParams.get("sample");

  const [catalog, setCatalog] = useState<CatalogData | null>(null);
  const [supportedCompute, setSupportedCompute] =
    useState<SupportedSamplesCatalog | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  // Filter state
  const [searchQuery, setSearchQuery] = useState<string>("");
  const [selectedBasin, setSelectedBasin] = useState<string>("ALL");
  const [selectedSeason, setSelectedSeason] = useState<string>("ALL");

  // Selection & lifecycle playback state
  const [selectedStormId, setSelectedStormId] = useState<string | null>(null);
  const [stormDetail, setStormDetail] = useState<StormDetail | null>(null);
  const [selectedSampleIndex, setSelectedSampleIndex] = useState<number>(0);

  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speedIndex, setSpeedIndex] = useState<number>(1); // default 1x (650ms)
  const [autoFollow, setAutoFollow] = useState<boolean>(false);
  const [resetSignal, setResetSignal] = useState<number>(0);

  const computeSet = useMemo(
    () => new Set(supportedCompute?.sample_ids || []),
    [supportedCompute]
  );

  // Load catalog and supported compute fixtures on mount
  useEffect(() => {
    fetchSupportedComputeSamples().then(setSupportedCompute);
    fetchCatalog()
      .then((data) => {
        setCatalog(data);
        if (data.storms && data.storms.length > 0) {
          const initial =
            queryStorm && data.storms.some((s) => s.storm_id === queryStorm)
              ? queryStorm
              : data.storms[0].storm_id;
          setSelectedStormId(initial);
        }
        setLoading(false);
      })
      .catch((err) => {
        setError(err.message || "Failed to load storm catalog.");
        setLoading(false);
      });
  }, [queryStorm]);

  // Load storm detail when selectedStormId changes
  useEffect(() => {
    if (!selectedStormId) return;
    setIsPlaying(false);
    fetchStorm(selectedStormId)
      .then((detail) => {
        setStormDetail(detail);
        if (querySample && detail.samples_timeline) {
          const matchIdx = detail.samples_timeline.findIndex(
            (s) => s.sample_id === querySample
          );
          setSelectedSampleIndex(matchIdx >= 0 ? matchIdx : 0);
        } else {
          setSelectedSampleIndex(0);
        }
      })
      .catch((err) => {
        console.error(err);
      });
  }, [selectedStormId, querySample]);

  // Deterministic lifecycle playback timer with strict cleanup
  useEffect(() => {
    if (!isPlaying || !stormDetail || stormDetail.samples_timeline.length <= 1) {
      return;
    }
    const maxIdx = stormDetail.samples_timeline.length - 1;
    const intervalMs = PLAYBACK_SPEEDS[speedIndex]?.ms ?? 650;
    const timer = setInterval(() => {
      setSelectedSampleIndex((prev) => {
        if (prev >= maxIdx) {
          setIsPlaying(false);
          return maxIdx;
        }
        return prev + 1;
      });
    }, intervalMs);

    return () => clearInterval(timer);
  }, [isPlaying, speedIndex, stormDetail]);

  const basins = useMemo(() => {
    if (!catalog) return [];
    return Array.from(new Set(catalog.storms.map((s) => s.basin))).sort();
  }, [catalog]);

  const seasons = useMemo(() => {
    if (!catalog) return [];
    return Array.from(new Set(catalog.storms.map((s) => s.season))).sort(
      (a, b) => b - a
    );
  }, [catalog]);

  const filteredStorms = useMemo(() => {
    if (!catalog) return [];
    return catalog.storms.filter((s) => {
      const matchBasin = selectedBasin === "ALL" || s.basin === selectedBasin;
      const matchSeason =
        selectedSeason === "ALL" || s.season.toString() === selectedSeason;
      const query = searchQuery.trim().toLowerCase();
      const matchQuery =
        !query ||
        s.storm_id.toLowerCase().includes(query) ||
        (s.storm_name && s.storm_name.toLowerCase().includes(query));
      return matchBasin && matchSeason && matchQuery;
    });
  }, [catalog, selectedBasin, selectedSeason, searchQuery]);

  const totalObs = stormDetail?.samples_timeline?.length || 0;
  const currentSample: SampleTimelineItem | null = useMemo(() => {
    if (!stormDetail || !stormDetail.samples_timeline) return null;
    return stormDetail.samples_timeline[selectedSampleIndex] || null;
  }, [stormDetail, selectedSampleIndex]);

  const isCurrentComputeReady = Boolean(
    currentSample && computeSet.has(currentSample.sample_id)
  );

  const handleTogglePlay = () => {
    if (!stormDetail || totalObs <= 1) return;
    if (!isPlaying && selectedSampleIndex >= totalObs - 1) {
      setSelectedSampleIndex(0);
    }
    setIsPlaying((p) => !p);
  };

  const handleStep = (delta: number) => {
    setIsPlaying(false);
    setSelectedSampleIndex((prev) =>
      Math.min(Math.max(0, prev + delta), Math.max(0, totalObs - 1))
    );
  };

  const handleRestart = () => {
    setIsPlaying(false);
    setSelectedSampleIndex(0);
  };

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full flex-1 flex flex-col">
      {/* Page Header */}
      <div className="mb-6">
        <div className="flex items-center gap-2 text-xs font-semibold text-cyan-400 uppercase tracking-wider mb-1">
          <Radar className="w-4 h-4" />
          <span>Full-Lifecycle Historical Archive & Observation Explorer</span>
        </div>
        <h1 className="text-3xl font-bold text-white tracking-tight">
          Storm Lifecycle &amp; Overpass Explorer
        </h1>
        <p className="text-sm text-slate-400 mt-1 max-w-3xl">
          Watch the complete observed evolution of all 17 verified validation tropical cyclones across 5 basins. Pause at any satellite overpass to launch a 24-hour multi-task forecast from that exact issue time.
        </p>
      </div>

      {loading ? (
        <div className="flex-1 flex items-center justify-center py-20 text-slate-400">
          <div className="flex flex-col items-center gap-3">
            <Radar className="w-8 h-8 animate-spin text-cyan-400" />
            <span className="text-sm">Loading verified storm catalog...</span>
          </div>
        </div>
      ) : error ? (
        <div className="p-6 rounded-xl bg-red-950/30 border border-red-900/50 text-red-400 text-sm">
          {error}
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left Column: Search, Filters & Storm List (4 cols) */}
          <div className="lg:col-span-4 space-y-4">
            <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-3">
              <div className="relative">
                <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  aria-label="Search storm name or ID"
                  placeholder="Search storm name or ID..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full pl-9 pr-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-slate-200 placeholder-slate-500 focus:outline-none focus:border-cyan-500 transition-colors"
                />
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <div>
                  <label htmlFor="storm-basin-filter" className="block text-slate-400 mb-1">
                    Basin
                  </label>
                  <select
                    id="storm-basin-filter"
                    value={selectedBasin}
                    onChange={(e) => setSelectedBasin(e.target.value)}
                    className="w-full px-2.5 py-1.5 bg-slate-950 border border-slate-800 rounded-lg text-slate-300 focus:outline-none focus:border-cyan-500"
                  >
                    <option value="ALL">All Basins</option>
                    {basins.map((b) => (
                      <option key={b} value={b}>
                        {b} — {getBasinFullName(b)}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label htmlFor="storm-season-filter" className="block text-slate-400 mb-1">
                    Season
                  </label>
                  <select
                    id="storm-season-filter"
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
                <span>
                  Showing {filteredStorms.length} of{" "}
                  {catalog?.total_supported_storms || 17} storms
                </span>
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
            <div className="space-y-2 max-h-[680px] overflow-y-auto pr-1">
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

                      <div className="text-right shrink-0">
                        <div
                          className={cn(
                            "text-xs font-semibold px-2 py-0.5 rounded-full inline-block",
                            cat.bgColor,
                            cat.color
                          )}
                        >
                          {cat.label}
                        </div>
                        <div className="text-[11px] text-slate-500 font-mono mt-0.5">
                          {storm.peak_vmax_kt !== null
                            ? `${storm.peak_vmax_kt} kt`
                            : "Not available"}
                        </div>
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </div>

          {/* Right Column: Lifecycle Header, Map, Playback Controls & Charts (8 cols) */}
          <div className="lg:col-span-8 space-y-5">
            {stormDetail ? (
              <>
                {/* Storm Header Info Card */}
                <div className="p-5 rounded-xl bg-slate-900/60 border border-slate-800 flex flex-wrap items-center justify-between gap-4">
                  <div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <h2 className="text-2xl font-bold text-white">
                        {stormDetail.storm_name || "UNNAMED"}
                      </h2>
                      <span className="text-sm font-mono text-cyan-400 px-2 py-0.5 rounded bg-slate-950 border border-slate-800">
                        {stormDetail.storm_id}
                      </span>
                      <span className="text-xs font-mono text-slate-400 px-2 py-0.5 rounded bg-slate-950 border border-slate-800">
                        {totalObs} overpasses
                      </span>
                    </div>
                    <div className="text-xs text-slate-400 mt-1.5 flex flex-wrap items-center gap-x-3 gap-y-1">
                      <span>
                        Basin:{" "}
                        <strong className="text-slate-200">
                          {getBasinFullName(stormDetail.basin)} ({stormDetail.basin})
                        </strong>
                      </span>
                      <span>•</span>
                      <span>
                        Season: <strong className="text-slate-200">{stormDetail.season}</strong>
                      </span>
                      <span>•</span>
                      <span>
                        Observed Span:{" "}
                        <strong className="text-slate-200 font-mono">
                          {formatUtcIso(stormDetail.date_start_utc)} →{" "}
                          {formatUtcIso(stormDetail.date_end_utc)}
                        </strong>
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <Link
                      href={`/forecast/?storm=${stormDetail.storm_id}&sample=${currentSample?.sample_id || ""}`}
                      className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-semibold text-xs transition-all shadow-md"
                    >
                      <Activity className="w-4 h-4" />
                      <span>Forecast from This Observation</span>
                      <ArrowRight className="w-3.5 h-3.5" />
                    </Link>

                    <Link
                      href={`/sensors/?storm=${stormDetail.storm_id}`}
                      className="inline-flex items-center gap-1.5 px-3 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 text-xs font-medium transition-colors"
                    >
                      <Layers className="w-3.5 h-3.5 text-cyan-400" />
                      <span>Sensor Swaths</span>
                    </Link>
                  </div>
                </div>

                {/* Map Controls & Geographic Trajectory Map */}
                <div className="space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400 px-1">
                    <span>
                      Geographic Trajectory Map (OpenFreeMap Dark / WGS84 • Observed Track Only)
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => setAutoFollow((v) => !v)}
                        aria-pressed={autoFollow}
                        className={cn(
                          "px-2.5 py-1 rounded-lg border text-[11px] font-medium flex items-center gap-1.5 transition-colors",
                          autoFollow
                            ? "bg-cyan-950/70 border-cyan-600 text-cyan-300"
                            : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
                        )}
                      >
                        <Crosshair className="w-3 h-3" />
                        <span>Auto-Follow: {autoFollow ? "ON" : "OFF"}</span>
                      </button>

                      <button
                        onClick={() => {
                          setAutoFollow(false);
                          setResetSignal((n) => n + 1);
                        }}
                        className="px-2.5 py-1 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-800 text-slate-300 text-[11px] font-medium flex items-center gap-1.5 transition-colors"
                      >
                        <Compass className="w-3 h-3 text-cyan-400" />
                        <span>Reset Map</span>
                      </button>
                    </div>
                  </div>

                  <StormMap
                    storm={stormDetail}
                    selectedSampleIndex={selectedSampleIndex}
                    onSelectSample={(idx) => {
                      setIsPlaying(false);
                      setSelectedSampleIndex(idx);
                    }}
                    autoFollow={autoFollow}
                    resetSignal={resetSignal}
                    className="h-[460px]"
                  />
                </div>

                {/* Interactive Full-History Lifecycle Playback Controller */}
                <div className="p-5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-4">
                  <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 pb-3">
                    <div className="flex items-center gap-2">
                      <Clock className="w-4 h-4 text-cyan-400" />
                      <span className="text-sm font-semibold text-white">
                        Historical Lifecycle Timeline ({selectedSampleIndex + 1} / {totalObs})
                      </span>
                      {isCurrentComputeReady && (
                        <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-emerald-950/60 border border-emerald-700/50 text-emerald-300 text-[10px] font-mono">
                          <Sparkles className="w-3 h-3" />
                          <span>Compute Fixture</span>
                        </span>
                      )}
                    </div>

                    {/* Transport & Speed Controls */}
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        onClick={handleRestart}
                        aria-label="Restart storm lifecycle playback"
                        className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700"
                        title="Restart (Fix #1)"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={() => handleStep(-1)}
                        disabled={selectedSampleIndex <= 0}
                        aria-label="Previous observation"
                        className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-slate-300 border border-slate-700"
                        title="Previous Observation"
                      >
                        <SkipBack className="w-3.5 h-3.5" />
                      </button>
                      <button
                        onClick={handleTogglePlay}
                        aria-label={isPlaying ? "Pause storm lifecycle playback" : "Play storm lifecycle playback"}
                        className="px-3 py-1.5 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 text-xs font-semibold flex items-center gap-1.5"
                      >
                        {isPlaying ? (
                          <>
                            <Pause className="w-3.5 h-3.5" />
                            <span>Pause</span>
                          </>
                        ) : (
                          <>
                            <Play className="w-3.5 h-3.5" />
                            <span>Play Lifecycle</span>
                          </>
                        )}
                      </button>
                      <button
                        onClick={() => handleStep(1)}
                        disabled={selectedSampleIndex >= totalObs - 1}
                        aria-label="Next observation"
                        className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-40 text-slate-300 border border-slate-700"
                        title="Next Observation"
                      >
                        <SkipForward className="w-3.5 h-3.5" />
                      </button>

                      {/* Speed Pills */}
                      <div className="flex items-center rounded-lg bg-slate-950 border border-slate-800 p-0.5 ml-1">
                        {PLAYBACK_SPEEDS.map((sp, i) => (
                          <button
                            key={sp.label}
                            onClick={() => setSpeedIndex(i)}
                            className={cn(
                              "px-2 py-1 rounded text-[11px] font-mono transition-colors",
                              speedIndex === i
                                ? "bg-slate-800 text-cyan-300 font-semibold"
                                : "text-slate-500 hover:text-slate-300"
                            )}
                          >
                            {sp.label}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>

                  {/* Range Scrubber */}
                  <div className="space-y-1">
                    <input
                      type="range"
                      aria-label="Storm observation timeline scrubber"
                      min={0}
                      max={Math.max(0, totalObs - 1)}
                      value={selectedSampleIndex}
                      onChange={(e) => {
                        setIsPlaying(false);
                        setSelectedSampleIndex(Number(e.target.value));
                      }}
                      className="w-full accent-cyan-400 cursor-pointer"
                    />
                    <div className="flex items-center justify-between text-[11px] text-slate-500 font-mono">
                      <span>Start: {formatUtcIso(stormDetail.date_start_utc)}</span>
                      <span>
                        {currentSample ? currentSample.sample_id : ""}
                      </span>
                      <span>End: {formatUtcIso(stormDetail.date_end_utc)}</span>
                    </div>
                  </div>

                  {/* Current Observation Diagnostic Cards */}
                  {currentSample && (
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 pt-1 text-xs">
                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                        <div className="text-slate-500 mb-0.5">Timestamp (UTC)</div>
                        <div className="font-mono font-semibold text-slate-200">
                          {formatUtcIso(currentSample.timestamp_utc)}
                        </div>
                      </div>

                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                        <div className="text-slate-500 mb-0.5">Observed Max Wind (Vmax)</div>
                        <div className="font-mono font-semibold text-cyan-400">
                          {currentSample.vmax_kt !== null
                            ? `${currentSample.vmax_kt} kt`
                            : "Not available"}
                          {currentSample.vmax_kt !== null && (
                            <span className="text-slate-400 font-normal ml-1.5">
                              ({getSaffirSimpsonCategory(currentSample.vmax_kt).label})
                            </span>
                          )}
                        </div>
                      </div>

                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                        <div className="text-slate-500 mb-0.5">Observed Min Pressure (Pmin)</div>
                        <div className="font-mono font-semibold text-blue-300">
                          {currentSample.pmin_hpa !== null
                            ? `${currentSample.pmin_hpa} hPa`
                            : "Not available"}
                        </div>
                      </div>

                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                        <div className="text-slate-500 mb-0.5">Cyclone Stage</div>
                        <div className="font-mono font-semibold text-slate-200">
                          {currentSample.stage_raw || "Not available"}
                        </div>
                      </div>

                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                        <div className="text-slate-500 mb-0.5">Observed Vortex Center</div>
                        <div className="font-mono font-semibold text-slate-200">
                          {formatCoord(currentSample.lat, currentSample.lon)}
                        </div>
                      </div>

                      <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                        <div className="text-slate-500 mb-1">Sensor Availability</div>
                        <div className="flex flex-wrap gap-1">
                          {ALL_MODALITIES.map((mod) => {
                            const present =
                              currentSample.available_modalities.includes(mod);
                            return (
                              <span
                                key={mod}
                                title={
                                  present
                                    ? `${mod}: Observed`
                                    : `${mod}: Not observed for this overpass`
                                }
                                className={cn(
                                  "text-[10px] px-1.5 py-0.5 rounded font-mono border",
                                  present
                                    ? "bg-cyan-950/60 border-cyan-800/60 text-cyan-300"
                                    : "bg-slate-900 border-slate-800 text-slate-600 line-through"
                                )}
                              >
                                {mod}
                              </span>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Note distinguishing historical replay vs 24h forecast */}
                  <div className="pt-2 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400">
                    <span>
                      Historical lifecycle playback displays verified past observations only (not a multi-day prediction).
                    </span>
                    <Link
                      href={`/forecast/?storm=${stormDetail.storm_id}&sample=${currentSample?.sample_id || ""}`}
                      className="text-cyan-400 hover:text-cyan-300 font-semibold inline-flex items-center gap-1"
                    >
                      <span>Forecast +6 to +24h from this fix</span>
                      <ArrowRight className="w-3 h-3" />
                    </Link>
                  </div>
                </div>

                {/* Synchronized Observed Wind & Pressure Evolution Charts + Intensity Change Events */}
                <StormLifecycleCharts
                  samples={stormDetail.samples_timeline}
                  selectedIndex={selectedSampleIndex}
                  onSelectIndex={(idx) => {
                    setIsPlaying(false);
                    setSelectedSampleIndex(idx);
                  }}
                />
              </>
            ) : (
              <div className="p-12 text-center rounded-xl bg-slate-900/40 border border-slate-800 text-slate-400">
                Select a storm from the left to view its complete historical lifecycle.
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default function StormsPage() {
  return (
    <Suspense
      fallback={
        <div className="min-h-screen flex items-center justify-center bg-slate-950 text-slate-400">
          Loading Storm Lifecycle Explorer...
        </div>
      }
    >
      <StormExplorerContent />
    </Suspense>
  );
}
