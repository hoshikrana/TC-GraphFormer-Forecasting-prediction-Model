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
  ArrowRight,
  Play,
  Pause,
  RotateCcw,
  SkipBack,
  SkipForward,
  Crosshair,
  Compass,
} from "lucide-react";

const StormMap = dynamic(() => import("@/components/StormMap"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-[460px] rounded-lg bg-[#17212C] border border-[#263545] flex items-center justify-center text-[#8D9BA8] text-sm">
      Initializing Trajectory Map...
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

  const [searchQuery, setSearchQuery] = useState<string>("");
  const [selectedBasin, setSelectedBasin] = useState<string>("ALL");
  const [selectedSeason, setSelectedSeason] = useState<string>("ALL");

  const [selectedStormId, setSelectedStormId] = useState<string | null>(null);
  const [stormDetail, setStormDetail] = useState<StormDetail | null>(null);
  const [selectedSampleIndex, setSelectedSampleIndex] = useState<number>(0);

  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [speedIndex, setSpeedIndex] = useState<number>(1);
  const [autoFollow, setAutoFollow] = useState<boolean>(false);
  const [resetSignal, setResetSignal] = useState<number>(0);

  const computeSet = useMemo(
    () => new Set(supportedCompute?.sample_ids || []),
    [supportedCompute]
  );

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

  useEffect(() => {
    if (!selectedStormId) return;
    let cancelled = false;
    fetchStorm(selectedStormId)
      .then((detail) => {
        if (cancelled) return;
        setIsPlaying(false);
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
    return () => {
      cancelled = true;
    };
  }, [selectedStormId, querySample]);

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
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-5 w-full flex-1 flex flex-col space-y-4">
      {/* Compact Header (Map-First) */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-2 border-b border-[#263545] pb-3">
        <div>
          <div className="text-[11px] font-mono text-[#4CA6A2] uppercase tracking-wider">
            Historical Archive · 17 Validation Cyclones (1998–2021)
          </div>
          <h1 className="text-2xl font-semibold text-[#E7EDF3] tracking-tight">
            Storm Lifecycle &amp; Overpass Explorer
          </h1>
        </div>
        <p className="text-xs text-[#8D9BA8] max-w-xl">
          Inspect observed storm evolution across 5 basins and pause at any satellite overpass to
          open a 24-hour forecast from that exact issue time.
        </p>
      </div>

      {loading ? (
        <div className="flex-1 flex items-center justify-center py-20 text-[#8D9BA8] text-sm">
          Loading verified storm catalog...
        </div>
      ) : error ? (
        <div className="p-5 rounded-lg bg-[#17212C] border border-[#D96B6B]/60 text-[#D96B6B] text-sm">
          {error}
        </div>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left Column: Search, Filters & Storm List (4 cols) */}
          <div className="lg:col-span-4 space-y-3">
            <div className="p-3.5 rounded-lg bg-[#17212C] border border-[#263545] space-y-2.5">
              <div className="relative">
                <Search className="w-3.5 h-3.5 text-[#8D9BA8] absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  aria-label="Search storm name or ID"
                  placeholder="Search storm name or ID..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full pl-8 pr-3 py-1.5 bg-[#0D141C] border border-[#263545] rounded-md text-xs text-[#E7EDF3] placeholder-[#8D9BA8] focus:outline-none focus:border-[#4CA6A2]"
                />
              </div>

              <div className="grid grid-cols-2 gap-2 text-xs">
                <div>
                  <label htmlFor="storm-basin-filter" className="block text-[11px] text-[#8D9BA8] mb-1">
                    Basin
                  </label>
                  <select
                    id="storm-basin-filter"
                    value={selectedBasin}
                    onChange={(e) => setSelectedBasin(e.target.value)}
                    className="w-full px-2 py-1.5 bg-[#0D141C] border border-[#263545] rounded-md text-[#E7EDF3] text-xs focus:outline-none focus:border-[#4CA6A2]"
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
                  <label htmlFor="storm-season-filter" className="block text-[11px] text-[#8D9BA8] mb-1">
                    Season
                  </label>
                  <select
                    id="storm-season-filter"
                    value={selectedSeason}
                    onChange={(e) => setSelectedSeason(e.target.value)}
                    className="w-full px-2 py-1.5 bg-[#0D141C] border border-[#263545] rounded-md text-[#E7EDF3] text-xs focus:outline-none focus:border-[#4CA6A2]"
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

              <div className="text-[11px] text-[#8D9BA8] flex items-center justify-between pt-0.5 font-mono">
                <span>
                  {filteredStorms.length} of {catalog?.total_supported_storms || 17} storms
                </span>
                {selectedBasin !== "ALL" || selectedSeason !== "ALL" || searchQuery ? (
                  <button
                    type="button"
                    onClick={() => {
                      setSelectedBasin("ALL");
                      setSelectedSeason("ALL");
                      setSearchQuery("");
                    }}
                    className="text-[#4CA6A2] hover:underline"
                  >
                    Reset
                  </button>
                ) : null}
              </div>
            </div>

            {/* Storm List */}
            <div className="space-y-1.5 max-h-[640px] overflow-y-auto pr-1">
              {filteredStorms.length === 0 ? (
                <div className="p-6 text-center bg-[#17212C] rounded-lg border border-[#263545] text-[#8D9BA8] text-xs">
                  No storms match your filters.
                </div>
              ) : (
                filteredStorms.map((storm) => {
                  const isSelected = storm.storm_id === selectedStormId;
                  const cat = getSaffirSimpsonCategory(storm.peak_vmax_kt);

                  return (
                    <button
                      type="button"
                      key={storm.storm_id}
                      onClick={() => setSelectedStormId(storm.storm_id)}
                      className={cn(
                        "w-full text-left px-3.5 py-2.5 rounded-lg border transition-colors flex items-center justify-between gap-2",
                        isSelected
                          ? "bg-[#17212C] border-[#4CA6A2]"
                          : "bg-[#131D27] border-[#263545] hover:bg-[#17212C] hover:border-[#364B61]"
                      )}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span className="font-semibold text-sm text-[#E7EDF3] truncate">
                            {storm.storm_name || "UNNAMED"}
                          </span>
                          <span className="font-mono text-[11px] text-[#8D9BA8]">
                            ({storm.storm_id})
                          </span>
                        </div>
                        <div className="flex items-center gap-1.5 text-[11px] text-[#8D9BA8] font-mono tabular-nums mt-0.5">
                          <span>{storm.season}</span>
                          <span>·</span>
                          <span>{storm.basin}</span>
                          <span>·</span>
                          <span>{storm.overpass_count} fixes</span>
                        </div>
                      </div>

                      <div className="text-right shrink-0">
                        <div
                          className={cn(
                            "text-[11px] font-medium px-2 py-0.5 rounded inline-block",
                            cat.bgColor,
                            cat.color
                          )}
                        >
                          {cat.label}
                        </div>
                        <div className="text-[11px] text-[#8D9BA8] font-mono tabular-nums mt-0.5">
                          {storm.peak_vmax_kt !== null
                            ? `${storm.peak_vmax_kt} kt`
                            : "N/A"}
                        </div>
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </div>

          {/* Right Column: Compact Metadata Bar, Map, Lifecycle Timeline & Charts (8 cols) */}
          <div className="lg:col-span-8 space-y-4">
            {stormDetail ? (
              <>
                {/* Compact Storm Header & Actions */}
                <div className="px-4 py-3.5 rounded-lg bg-[#17212C] border border-[#263545] flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <div className="flex items-center gap-2 flex-wrap">
                      <h2 className="text-xl font-semibold text-[#E7EDF3]">
                        {stormDetail.storm_name || "UNNAMED"}
                      </h2>
                      <span className="text-xs font-mono text-[#4CA6A2] px-2 py-0.5 rounded bg-[#0D141C] border border-[#263545]">
                        {stormDetail.storm_id}
                      </span>
                      <span className="text-xs font-mono text-[#8D9BA8] px-2 py-0.5 rounded bg-[#0D141C] border border-[#263545] tabular-nums">
                        {totalObs} overpasses
                      </span>
                    </div>
                    <div className="text-[11px] text-[#8D9BA8] mt-1 flex flex-wrap items-center gap-x-2.5 gap-y-0.5 font-mono tabular-nums">
                      <span className="text-[#B8C5D1]">
                        {getBasinFullName(stormDetail.basin)} ({stormDetail.basin}) · {stormDetail.season}
                      </span>
                      <span>·</span>
                      <span>
                        {formatUtcIso(stormDetail.date_start_utc)} →{" "}
                        {formatUtcIso(stormDetail.date_end_utc)}
                      </span>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    <Link
                      href={`/forecast/?storm=${stormDetail.storm_id}&sample=${currentSample?.sample_id || ""}`}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-[#4CA6A2] hover:bg-[#5CB8B4] text-[#0D141C] font-semibold text-xs transition-colors"
                    >
                      <span>Forecast from This Observation</span>
                      <ArrowRight className="w-3.5 h-3.5" />
                    </Link>

                    <Link
                      href={`/sensors/?storm=${stormDetail.storm_id}`}
                      className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md bg-[#0D141C] hover:bg-[#1D2936] text-[#E7EDF3] border border-[#263545] text-xs font-medium transition-colors"
                    >
                      <span>Sensor Swaths</span>
                    </Link>
                  </div>
                </div>

                {/* Geographic Trajectory Map */}
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#8D9BA8] px-0.5">
                    <span className="font-mono">
                      Observed Track · OpenFreeMap Dark (WGS84) · Click any fix marker
                    </span>
                    <div className="flex items-center gap-2">
                      <button
                        type="button"
                        onClick={() => setAutoFollow((v) => !v)}
                        aria-pressed={autoFollow}
                        className={cn(
                          "px-2.5 py-1 rounded-md border text-[11px] font-medium inline-flex items-center gap-1.5 transition-colors",
                          autoFollow
                            ? "bg-[#4CA6A2]/15 border-[#4CA6A2] text-[#4CA6A2]"
                            : "bg-[#17212C] border-[#263545] text-[#8D9BA8] hover:text-[#E7EDF3]"
                        )}
                      >
                        <Crosshair className="w-3 h-3" />
                        <span>Auto-Follow: {autoFollow ? "ON" : "OFF"}</span>
                      </button>

                      <button
                        type="button"
                        onClick={() => {
                          setAutoFollow(false);
                          setResetSignal((n) => n + 1);
                        }}
                        className="px-2.5 py-1 rounded-md bg-[#17212C] hover:bg-[#1D2936] border border-[#263545] text-[#E7EDF3] text-[11px] font-medium inline-flex items-center gap-1.5 transition-colors"
                      >
                        <Compass className="w-3 h-3 text-[#4CA6A2]" />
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

                {/* Lifecycle Playback Controller */}
                <div className="p-4 rounded-lg bg-[#17212C] border border-[#263545] space-y-3.5">
                  <div className="flex flex-wrap items-center justify-between gap-2.5 border-b border-[#263545] pb-3">
                    <div className="flex items-center gap-2 flex-wrap">
                      <span className="text-xs font-semibold text-[#E7EDF3] font-mono tabular-nums">
                        Historical Lifecycle Timeline ({selectedSampleIndex + 1} / {totalObs})
                      </span>
                      {isCurrentComputeReady && (
                        <span className="px-2 py-0.5 rounded bg-[#4CA6A2]/15 border border-[#4CA6A2]/40 text-[#4CA6A2] text-[10px] font-mono">
                          Compute Fixture
                        </span>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        onClick={handleRestart}
                        aria-label="Restart storm lifecycle playback"
                        className="p-1.5 rounded-md bg-[#0D141C] hover:bg-[#1D2936] text-[#B8C5D1] border border-[#263545]"
                        title="Restart (Fix #1)"
                      >
                        <RotateCcw className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={() => handleStep(-1)}
                        disabled={selectedSampleIndex <= 0}
                        aria-label="Previous observation"
                        className="p-1.5 rounded-md bg-[#0D141C] hover:bg-[#1D2936] disabled:opacity-40 text-[#B8C5D1] border border-[#263545]"
                        title="Previous Observation"
                      >
                        <SkipBack className="w-3.5 h-3.5" />
                      </button>
                      <button
                        type="button"
                        onClick={handleTogglePlay}
                        aria-label={
                          isPlaying
                            ? "Pause storm lifecycle playback"
                            : "Play storm lifecycle playback"
                        }
                        className="px-3 py-1.5 rounded-md bg-[#4CA6A2] hover:bg-[#5CB8B4] text-[#0D141C] text-xs font-semibold inline-flex items-center gap-1.5"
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
                        type="button"
                        onClick={() => handleStep(1)}
                        disabled={selectedSampleIndex >= totalObs - 1}
                        aria-label="Next observation"
                        className="p-1.5 rounded-md bg-[#0D141C] hover:bg-[#1D2936] disabled:opacity-40 text-[#B8C5D1] border border-[#263545]"
                        title="Next Observation"
                      >
                        <SkipForward className="w-3.5 h-3.5" />
                      </button>

                      <div className="flex items-center rounded-md bg-[#0D141C] border border-[#263545] p-0.5 ml-1">
                        {PLAYBACK_SPEEDS.map((sp, i) => (
                          <button
                            type="button"
                            key={sp.label}
                            onClick={() => setSpeedIndex(i)}
                            className={cn(
                              "px-2 py-0.5 rounded text-[11px] font-mono transition-colors",
                              speedIndex === i
                                ? "bg-[#1D2936] text-[#4CA6A2] font-semibold"
                                : "text-[#8D9BA8] hover:text-[#E7EDF3]"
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
                      className="w-full accent-[#4CA6A2] cursor-pointer"
                    />
                    <div className="flex items-center justify-between gap-2 text-[11px] text-[#8D9BA8] font-mono tabular-nums">
                      <span>{formatUtcIso(stormDetail.date_start_utc)}</span>
                      <span className="truncate">{currentSample ? currentSample.sample_id : ""}</span>
                      <span>{formatUtcIso(stormDetail.date_end_utc)}</span>
                    </div>
                  </div>

                  {/* Current Observation Telemetry Grid */}
                  {currentSample && (
                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5 text-xs">
                      <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                        <div className="text-[11px] text-[#8D9BA8]">Timestamp (UTC)</div>
                        <div className="font-mono font-medium text-[#E7EDF3] tabular-nums mt-0.5">
                          {formatUtcIso(currentSample.timestamp_utc)}
                        </div>
                      </div>

                      <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                        <div className="text-[11px] text-[#8D9BA8]">Observed Max Wind (Vmax)</div>
                        <div className="font-mono font-semibold text-[#4CA6A2] tabular-nums mt-0.5">
                          {currentSample.vmax_kt !== null
                            ? `${currentSample.vmax_kt} kt`
                            : "Not available"}
                          {currentSample.vmax_kt !== null && (
                            <span className="text-[#8D9BA8] font-normal ml-1.5">
                              ({getSaffirSimpsonCategory(currentSample.vmax_kt).label})
                            </span>
                          )}
                        </div>
                      </div>

                      <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                        <div className="text-[11px] text-[#8D9BA8]">Observed Min Pressure (Pmin)</div>
                        <div className="font-mono font-semibold text-[#6EA8CE] tabular-nums mt-0.5">
                          {currentSample.pmin_hpa !== null
                            ? `${currentSample.pmin_hpa} hPa`
                            : "Not available"}
                        </div>
                      </div>

                      <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                        <div className="text-[11px] text-[#8D9BA8]">Cyclone Stage</div>
                        <div className="font-mono font-medium text-[#E7EDF3] mt-0.5">
                          {currentSample.stage_raw || "Not available"}
                        </div>
                      </div>

                      <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                        <div className="text-[11px] text-[#8D9BA8]">Observed Vortex Center</div>
                        <div className="font-mono font-medium text-[#E7EDF3] tabular-nums mt-0.5">
                          {formatCoord(currentSample.lat, currentSample.lon)}
                        </div>
                      </div>

                      <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                        <div className="text-[11px] text-[#8D9BA8] mb-1">Sensor Availability</div>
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
                                    ? "bg-[#4CA6A2]/15 border-[#4CA6A2]/40 text-[#E7EDF3]"
                                    : "bg-[#131D27] border-[#263545] text-[#54667A] line-through"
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

                  <div className="pt-2 border-t border-[#263545] flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#8D9BA8]">
                    <span>
                      Historical lifecycle playback displays verified past observations only (not a
                      multi-day prediction).
                    </span>
                    <Link
                      href={`/forecast/?storm=${stormDetail.storm_id}&sample=${currentSample?.sample_id || ""}`}
                      className="text-[#4CA6A2] hover:text-[#5CB8B4] font-medium inline-flex items-center gap-1"
                    >
                      <span>Forecast +6 to +24h from this fix</span>
                      <ArrowRight className="w-3 h-3" />
                    </Link>
                  </div>
                </div>

                {/* Synchronized Observed Wind & Pressure Evolution Charts */}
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
              <div className="p-10 text-center rounded-lg bg-[#17212C] border border-[#263545] text-[#8D9BA8] text-sm">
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
        <div className="min-h-screen flex items-center justify-center bg-[#0D141C] text-[#8D9BA8]">
          Loading Storm Lifecycle Explorer...
        </div>
      }
    >
      <StormExplorerContent />
    </Suspense>
  );
}
