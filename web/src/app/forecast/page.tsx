"use client";

import React, { useEffect, useState, useMemo, Suspense } from "react";
import dynamic from "next/dynamic";
import { useSearchParams } from "next/navigation";
import {
  fetchCatalog,
  fetchStorm,
  fetchForecast,
} from "@/lib/api";
import {
  checkBackendHealth,
  requestLiveInference,
  InferenceBackendHealth,
} from "@/lib/inferenceProvider";
import {
  CatalogData,
  StormDetail,
  ForecastRecord,
  SampleTimelineItem,
} from "@/lib/types";
import {
  getBasinFullName,
  getSaffirSimpsonCategory,
  formatUtcIso,
  cn,
} from "@/lib/utils";
import {
  Activity,
  Play,
  Pause,
  RotateCcw,
  Eye,
  EyeOff,
  Wind,
  Gauge,
  Compass,
  Zap,
  TrendingUp,
  Layers,
  Clock,
  CheckCircle2,
  AlertTriangle,
  Info,
  ShieldAlert,
  Server,
  Database,
  ArrowRight,
} from "lucide-react";

// Dynamically import ForecastMap
const ForecastMap = dynamic(() => import("@/components/ForecastMap"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-[520px] rounded-xl bg-slate-900 border border-slate-800 flex items-center justify-center text-slate-500">
      <div className="flex flex-col items-center gap-2">
        <Activity className="w-8 h-8 animate-spin text-cyan-500" />
        <span className="text-sm">Loading Forecast Map...</span>
      </div>
    </div>
  ),
});

type StudioState = "selecting" | "loading_saved" | "predicted" | "revealed" | "error";

function ForecastStudioContent() {
  const searchParams = useSearchParams();
  const queryStorm = searchParams.get("storm");
  const querySample = searchParams.get("sample");

  const [catalog, setCatalog] = useState<CatalogData | null>(null);
  const [selectedStormId, setSelectedStormId] = useState<string>("");
  const [stormDetail, setStormDetail] = useState<StormDetail | null>(null);
  const [selectedSampleId, setSelectedSampleId] = useState<string>("");

  const [forecast, setForecast] = useState<ForecastRecord | null>(null);
  const [studioState, setStudioState] = useState<StudioState>("selecting");
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  // Live inference state
  const [backendHealth, setBackendHealth] = useState<InferenceBackendHealth | null>(null);
  const [isLivePrediction, setIsLivePrediction] = useState<boolean>(false);
  const [liveExecutionMs, setLiveExecutionMs] = useState<number | null>(null);
  const [liveErrorNotice, setLiveErrorNotice] = useState<string | null>(null);
  const [requestingLive, setRequestingLive] = useState<boolean>(false);

  // Horizon step playback
  const HORIZONS = [0, 6, 12, 18, 24];
  const [activeHorizon, setActiveHorizon] = useState<number>(0);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);

  // Check backend health on mount
  useEffect(() => {
    checkBackendHealth().then((health) => {
      setBackendHealth(health);
    });
  }, []);

  // Load catalog on mount
  useEffect(() => {
    fetchCatalog().then((data) => {
      setCatalog(data);
      if (data.storms && data.storms.length > 0) {
        const initialStorm = queryStorm || data.storms[0].storm_id;
        setSelectedStormId(initialStorm);
      }
    });
  }, [queryStorm]);

  // Load storm detail when selectedStormId changes
  useEffect(() => {
    if (!selectedStormId) return;
    fetchStorm(selectedStormId).then((detail) => {
      setStormDetail(detail);
      if (detail.samples_timeline && detail.samples_timeline.length > 0) {
        // Find query sample or pick middle sample
        const targetSample =
          querySample && detail.samples_timeline.some((s) => s.sample_id === querySample)
            ? querySample
            : detail.samples_timeline[Math.floor(detail.samples_timeline.length / 2)].sample_id;
        setSelectedSampleId(targetSample);
      }
    });
  }, [selectedStormId, querySample]);

  // Load saved forecast
  const handleLoadSavedForecast = async (stormId = selectedStormId, sampleId = selectedSampleId) => {
    if (!stormId || !sampleId) return;
    setStudioState("loading_saved");
    setErrorMessage(null);
    setLiveErrorNotice(null);
    setIsLivePrediction(false);
    setLiveExecutionMs(null);
    setIsPlaying(false);
    setActiveHorizon(0);

    try {
      const data = await fetchForecast(stormId, sampleId);
      setForecast(data);
      setStudioState("predicted");
    } catch (err: any) {
      setErrorMessage(err.message || "Failed to load forecast fixture.");
      setStudioState("error");
    }
  };

  // Run live inference request
  const handleRunLiveInference = async () => {
    if (!selectedSampleId) return;
    setRequestingLive(true);
    setLiveErrorNotice(null);

    try {
      const liveRes = await requestLiveInference(selectedSampleId, "S24_Ep10");
      setIsLivePrediction(true);
      setLiveExecutionMs(liveRes.model_metadata.execution_time_ms);

      // If we have existing saved forecast, overlay live predictions
      if (forecast) {
        setForecast({
          ...forecast,
          prediction_source: `live_model_server (${liveRes.model_metadata.device}, ${liveRes.model_metadata.execution_time_ms} ms)`,
          current_estimates: {
            ...forecast.current_estimates,
            wind_kt: liveRes.current_estimates.wind_kt,
            pressure_hpa: liveRes.current_estimates.pressure_hpa,
            stage_class: liveRes.current_estimates.stage_class,
            stage_label: liveRes.current_estimates.stage_label,
            stage_name: liveRes.current_estimates.stage_name,
            stage_probabilities: liveRes.current_estimates.stage_probabilities,
          },
          forecast: {
            ...forecast.forecast,
            intensity_change_kt: liveRes.forecast.intensity_change_kt,
            forecast_intensity_kt: liveRes.forecast.forecast_intensity_kt,
            ri_probability_next_24h: liveRes.forecast.ri_probability_next_24h,
            track_displacement_east_north_km: liveRes.forecast.track_displacement_east_north_km,
          },
        });
      }
      setStudioState("predicted");
    } catch (err: any) {
      setLiveErrorNotice(
        `Live Inference Unavailable: ${err.message || "Model server offline"}. Using verified saved historical replay.`
      );
    } finally {
      setRequestingLive(false);
    }
  };

  // Auto-load forecast when sample changes
  useEffect(() => {
    if (selectedStormId && selectedSampleId) {
      handleLoadSavedForecast(selectedStormId, selectedSampleId);
    }
  }, [selectedStormId, selectedSampleId]);

  // Horizon animation loop
  useEffect(() => {
    if (!isPlaying) return;
    const interval = setInterval(() => {
      setActiveHorizon((prev) => {
        const currentIndex = HORIZONS.indexOf(prev);
        const nextIndex = (currentIndex + 1) % HORIZONS.length;
        return HORIZONS[nextIndex];
      });
    }, 1800);
    return () => clearInterval(interval);
  }, [isPlaying, HORIZONS]);

  // Reveal observed toggle
  const toggleReveal = () => {
    if (studioState === "predicted") {
      setStudioState("revealed");
    } else if (studioState === "revealed") {
      setStudioState("predicted");
    }
  };

  // Current Horizon Data
  const horizonIndex = activeHorizon === 0 ? null : (activeHorizon / 6) - 1;

  const currentHorizonData = useMemo(() => {
    if (!forecast) return null;

    if (activeHorizon === 0) {
      return {
        label: "+0h Current Issue",
        predictedWind: forecast.current_estimates.wind_kt,
        observedWind: forecast.observed_outcomes.current_wind_kt,
        deltaV: 0,
        center: forecast.issue_center,
        observedCenter: forecast.issue_center,
        trackError: 0,
      };
    }

    if (horizonIndex === null) return null;

    const fc = forecast.forecast.forecast_centers.find((c) => c.horizon_hours === activeHorizon);
    const oc = forecast.observed_outcomes.observed_centers?.find((c) => c.horizon_hours === activeHorizon);
    const predWind = forecast.forecast.forecast_intensity_kt?.[horizonIndex] ?? null;
    const obsWind = forecast.observed_outcomes.future_intensity_kt?.[horizonIndex] ?? null;
    const dV = forecast.forecast.intensity_change_kt?.[horizonIndex] ?? null;
    const err = forecast.observed_outcomes.track_error_model_km?.[horizonIndex] ?? null;

    return {
      label: `+${activeHorizon}h Horizon`,
      predictedWind: predWind,
      observedWind: obsWind,
      deltaV: dV,
      center: fc || null,
      observedCenter: oc || null,
      trackError: err,
    };
  }, [forecast, activeHorizon, horizonIndex]);

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full flex-1 flex flex-col space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-6">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold text-cyan-400 uppercase tracking-wider mb-1">
            <Activity className="w-4 h-4" />
            <span>Interactive Forecast Studio & Verification Engine</span>
          </div>
          <h1 className="text-3xl font-bold text-white tracking-tight">
            Six-Head Multi-Task Forecast Analysis
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Inspect spatiotemporal predictions generated by TC-GraphFormer (S24 Seed 42 Epoch 10). Replay saved validation overpasses and reveal post-event ground truth verification.
          </p>
        </div>

        {/* State Label Pill */}
        <div className="flex items-center gap-2 self-start md:self-auto">
          <div
            className={cn(
              "px-3 py-1.5 rounded-full border text-xs font-mono flex items-center gap-2",
              isLivePrediction
                ? "bg-emerald-950/60 border-emerald-700/60 text-emerald-300"
                : studioState === "predicted"
                ? "bg-cyan-950/60 border-cyan-700/60 text-cyan-300"
                : studioState === "revealed"
                ? "bg-amber-950/60 border-amber-700/60 text-amber-300"
                : studioState === "loading_saved"
                ? "bg-slate-900 border-slate-700 text-slate-400"
                : "bg-slate-900 border-slate-800 text-slate-400"
            )}
          >
            <span
              className={cn(
                "w-2 h-2 rounded-full",
                isLivePrediction
                  ? "bg-emerald-400 animate-pulse"
                  : studioState === "predicted"
                  ? "bg-cyan-400 animate-pulse"
                  : studioState === "revealed"
                  ? "bg-amber-400"
                  : "bg-slate-500"
              )}
            />
            <span>
              {isLivePrediction
                ? `Generated by Live Model Server (${liveExecutionMs ?? "—"} ms)`
                : studioState === "predicted"
                ? "Saved Historical Model Forecast (S24_Ep10)"
                : studioState === "revealed"
                ? "Ground Truth Revealed"
                : studioState === "loading_saved"
                ? "Loading fixture..."
                : "Awaiting Selection"}
            </span>
          </div>
        </div>
      </div>

      {/* Live Inference Error Notice (if any) */}
      {liveErrorNotice && (
        <div className="p-3.5 rounded-xl bg-slate-900 border border-amber-900/50 flex items-center justify-between gap-3 text-xs text-amber-300">
          <div className="flex items-center gap-2">
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0" />
            <span>{liveErrorNotice}</span>
          </div>
          <button
            onClick={() => setLiveErrorNotice(null)}
            className="text-slate-400 hover:text-white font-mono text-[11px]"
          >
            Dismiss
          </button>
        </div>
      )}

      {/* Control Strip: Storm selector, overpass scrubber, & Action buttons */}
      <div className="p-5 rounded-xl bg-slate-900/70 border border-slate-800 grid grid-cols-1 md:grid-cols-12 gap-4 items-center">
        {/* Storm Dropdown (3 cols) */}
        <div className="md:col-span-3">
          <label className="block text-xs font-medium text-slate-400 mb-1">Select Storm</label>
          <select
            value={selectedStormId}
            onChange={(e) => setSelectedStormId(e.target.value)}
            className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-slate-200 focus:outline-none focus:border-cyan-500 font-medium"
          >
            {catalog?.storms.map((s) => (
              <option key={s.storm_id} value={s.storm_id}>
                {s.storm_name || "UNNAMED"} ({s.storm_id}) - {s.season} {s.basin}
              </option>
            ))}
          </select>
        </div>

        {/* Observation Fix Dropdown (4 cols) */}
        <div className="md:col-span-4">
          <label className="block text-xs font-medium text-slate-400 mb-1">
            Observation Issue Fix ({stormDetail?.samples_timeline?.length || 0} available)
          </label>
          <select
            value={selectedSampleId}
            onChange={(e) => setSelectedSampleId(e.target.value)}
            disabled={!stormDetail || stormDetail.samples_timeline.length === 0}
            className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-slate-200 focus:outline-none focus:border-cyan-500 font-mono text-xs"
          >
            {stormDetail?.samples_timeline.map((s, idx) => (
              <option key={s.sample_id} value={s.sample_id}>
                [{idx + 1}] {formatUtcIso(s.timestamp_utc)} | Vmax: {s.vmax_kt ?? "—"} kt | {s.stage_raw || "TC"}
              </option>
            ))}
          </select>
        </div>

        {/* Actions (5 cols) */}
        <div className="md:col-span-5 flex flex-wrap items-center justify-end gap-2 pt-4 md:pt-0">
          <button
            onClick={() => handleLoadSavedForecast()}
            disabled={studioState === "loading_saved" || requestingLive}
            className="px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700 flex items-center gap-1.5 transition-colors"
            title="Replay verified historical model forecast from disk archive"
          >
            <Database className="w-3.5 h-3.5 text-cyan-400" />
            <span>Replay Saved</span>
          </button>

          <button
            onClick={handleRunLiveInference}
            disabled={requestingLive || studioState === "loading_saved"}
            className="px-3 py-2 rounded-lg bg-gradient-to-r from-emerald-600 to-cyan-600 hover:from-emerald-500 hover:to-cyan-500 text-slate-950 text-xs font-semibold flex items-center gap-1.5 transition-all shadow-sm"
            title="Execute real-time forward pass on local FastAPI server or Hugging Face Space"
          >
            <Server className="w-3.5 h-3.5 text-slate-950" />
            <span>{requestingLive ? "Computing..." : "Run Live Inference"}</span>
          </button>

          <button
            onClick={toggleReveal}
            disabled={!forecast || studioState === "loading_saved"}
            className={cn(
              "px-3 py-2 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition-all shadow-sm",
              studioState === "revealed"
                ? "bg-amber-600 hover:bg-amber-500 text-slate-950"
                : "bg-slate-800 hover:bg-slate-700 text-amber-400 border border-amber-900/60"
            )}
          >
            {studioState === "revealed" ? (
              <>
                <EyeOff className="w-3.5 h-3.5" />
                <span>Hide Ground Truth</span>
              </>
            ) : (
              <>
                <Eye className="w-3.5 h-3.5" />
                <span>Reveal Ground Truth</span>
              </>
            )}
          </button>
        </div>
      </div>

      {/* Main Studio Grid */}
      {forecast && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left: Map & Horizon Controller (7 cols) */}
          <div className="lg:col-span-7 space-y-4">
            {/* Map */}
            <ForecastMap
              forecast={forecast}
              revealed={studioState === "revealed"}
              activeHorizon={activeHorizon}
              className="h-[520px]"
            />

            {/* Horizon Scrubber Strip */}
            <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-3">
              <div className="flex items-center justify-between text-xs">
                <div className="flex items-center gap-2">
                  <span className="font-semibold text-slate-200">Forecast Horizon Stepper</span>
                  <span className="text-[11px] text-slate-500 font-mono">(Display Interpolation)</span>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    onClick={() => setIsPlaying(!isPlaying)}
                    className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-cyan-400 border border-slate-700 transition-colors"
                    title={isPlaying ? "Pause Animation" : "Play Animation"}
                  >
                    {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  </button>
                  <button
                    onClick={() => {
                      setIsPlaying(false);
                      setActiveHorizon(0);
                    }}
                    className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-400 border border-slate-700 transition-colors"
                    title="Reset to 0h"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {/* Horizon Step Buttons */}
              <div className="grid grid-cols-5 gap-2">
                {HORIZONS.map((h) => (
                  <button
                    key={h}
                    onClick={() => {
                      setIsPlaying(false);
                      setActiveHorizon(h);
                    }}
                    className={cn(
                      "py-2 px-1 rounded-lg text-xs font-mono font-medium border transition-all text-center",
                      activeHorizon === h
                        ? "bg-cyan-500/20 border-cyan-400 text-cyan-300 shadow-sm shadow-cyan-500/20"
                        : "bg-slate-950/70 border-slate-800 text-slate-400 hover:bg-slate-900"
                    )}
                  >
                    +{h}h
                  </button>
                ))}
              </div>

              {/* Horizon Details Bar */}
              {currentHorizonData && (
                <div className="pt-2 border-t border-slate-800/80 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-mono font-semibold text-cyan-300 bg-cyan-950/60 border border-cyan-700/50 px-2 py-0.5 rounded">
                      {currentHorizonData.label}
                    </span>
                    <span className="text-[10px] text-slate-500 font-mono">
                      {activeHorizon === 0 ? "Initial Overpass Fix" : `Forecast Horizon +${activeHorizon}h`}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-3 text-xs">
                  <div>
                    <span className="text-slate-500 block text-[11px]">Est. Intensity:</span>
                    <span className="font-mono font-semibold text-cyan-400">
                      {currentHorizonData.predictedWind !== null
                        ? `${Math.round(currentHorizonData.predictedWind)} kt`
                        : "N/A"}
                    </span>
                    {studioState === "revealed" && currentHorizonData.observedWind !== null && (
                      <span className="text-[11px] text-amber-400 ml-1.5 font-mono">
                        (Obs: {Math.round(currentHorizonData.observedWind)} kt)
                      </span>
                    )}
                  </div>

                  <div>
                    <span className="text-slate-500 block text-[11px]">Position:</span>
                    <span className="font-mono text-slate-300">
                      {currentHorizonData.center?.lat?.toFixed(1)}°N, {currentHorizonData.center?.lon?.toFixed(1)}°E
                    </span>
                  </div>

                    <div>
                      <span className="text-slate-500 block text-[11px]">Track Error:</span>
                      {studioState === "revealed" ? (
                        <span className="font-mono font-semibold text-amber-400">
                          {currentHorizonData.trackError !== null
                            ? `${Math.round(currentHorizonData.trackError)} km`
                            : "N/A"}
                        </span>
                      ) : (
                        <span className="text-slate-500 font-mono">Hidden</span>
                      )}
                    </div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Right: Meteorological Diagnostic Cards (5 cols) */}
          <div className="lg:col-span-5 space-y-4">
            {/* Card 1: Multi-Task Diagnostic Summary */}
            <div className="p-5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-4">
              <div className="flex items-center justify-between pb-3 border-b border-slate-800">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Current State Diagnostics (+0h)
                </span>
                <span className="text-[11px] font-mono text-cyan-400">
                  {formatUtcIso(forecast.issue_time_utc)}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-3">
                {/* Wind */}
                <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="flex items-center justify-between text-slate-500 text-xs mb-1">
                    <span className="flex items-center gap-1">
                      <Wind className="w-3.5 h-3.5 text-cyan-400" />
                      <span>Vmax Est.</span>
                    </span>
                    <span className="font-mono text-[10px]">kt</span>
                  </div>
                  <div className="text-2xl font-bold font-mono text-white">
                    {forecast.current_estimates.wind_kt !== null
                      ? forecast.current_estimates.wind_kt.toFixed(1)
                      : "N/A"}
                  </div>
                  {studioState === "revealed" && forecast.observed_outcomes.current_wind_kt !== null && (
                    <div className="text-[11px] text-amber-400 font-mono mt-1">
                      Obs: {forecast.observed_outcomes.current_wind_kt.toFixed(1)} kt (Δ: {(forecast.current_estimates.wind_kt! - forecast.observed_outcomes.current_wind_kt).toFixed(1)})
                    </div>
                  )}
                </div>

                {/* Pressure */}
                <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="flex items-center justify-between text-slate-500 text-xs mb-1">
                    <span className="flex items-center gap-1">
                      <Gauge className="w-3.5 h-3.5 text-blue-400" />
                      <span>Pmin Est.</span>
                    </span>
                    <span className="font-mono text-[10px]">hPa</span>
                  </div>
                  <div className="text-2xl font-bold font-mono text-white">
                    {forecast.current_estimates.pressure_hpa !== null
                      ? forecast.current_estimates.pressure_hpa.toFixed(1)
                      : "N/A"}
                  </div>
                  {studioState === "revealed" && forecast.observed_outcomes.current_pressure_hpa !== null && (
                    <div className="text-[11px] text-amber-400 font-mono mt-1">
                      Obs: {forecast.observed_outcomes.current_pressure_hpa.toFixed(1)} hPa
                    </div>
                  )}
                </div>
              </div>

              {/* Stage Classification */}
              <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 flex items-center justify-between">
                <div>
                  <div className="text-slate-500 text-xs">Development Stage</div>
                  <div className="text-sm font-bold text-white mt-0.5">
                    {forecast.current_estimates.stage_name}
                  </div>
                </div>
                <div className="px-2.5 py-1 rounded bg-slate-800 border border-slate-700 text-xs font-mono text-cyan-300">
                  {forecast.current_estimates.stage_label}
                </div>
              </div>
            </div>

            {/* Card 2: Rapid Intensification (RI) Probability Bar */}
            <div className="p-5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-3">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-1.5">
                  <Zap className="w-4 h-4 text-amber-400" />
                  <span className="text-xs font-semibold text-slate-200">
                    24h Rapid Intensification (RI ≥ 30 kt)
                  </span>
                </div>
                <span className="text-xs font-mono font-bold text-amber-400">
                  {forecast.forecast.ri_probability_next_24h !== null
                    ? `${(forecast.forecast.ri_probability_next_24h * 100).toFixed(1)}%`
                    : "N/A"}
                </span>
              </div>

              {/* Progress Bar */}
              <div className="w-full h-2.5 rounded-full bg-slate-950 border border-slate-800 overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-cyan-500 via-amber-400 to-red-500 transition-all duration-500"
                  style={{
                    width: `${Math.min(100, Math.max(0, (forecast.forecast.ri_probability_next_24h || 0) * 100))}%`,
                  }}
                />
              </div>

              <div className="flex items-start gap-1.5 text-[11px] text-slate-500 leading-tight">
                <Info className="w-3.5 h-3.5 text-slate-400 shrink-0 mt-0.5" />
                <span>
                  <strong>Scientific Notice:</strong> Uncalibrated model output; not an operational probability.
                </span>
              </div>

              {studioState === "revealed" && (
                <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800 text-xs flex items-center justify-between">
                  <span className="text-slate-400">Observed RI Outcome:</span>
                  <span className="font-mono font-bold text-amber-400">
                    {forecast.observed_outcomes.ri_observed_next_24h === 1
                      ? "TRUE (Rapid Intensification Occurred)"
                      : forecast.observed_outcomes.ri_observed_next_24h === 0
                      ? "FALSE (No Rapid Intensification)"
                      : "Indeterminate / Incomplete Record"}
                  </span>
                </div>
              )}
            </div>

            {/* Card 3: Multi-Horizon Intensity Trend (ΔV) Table */}
            <div className="p-5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-3">
              <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                <span className="text-xs font-semibold text-slate-300">
                  Multi-Horizon Intensity Trajectory
                </span>
                <span className="text-[11px] text-slate-500 font-mono">kt (1-min sustained)</span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-slate-500 border-b border-slate-800/60 font-mono">
                      <th className="py-1 text-left">Horizon</th>
                      <th className="py-1 text-right">ΔV (kt)</th>
                      <th className="py-1 text-right">Pred Vmax</th>
                      {studioState === "revealed" && <th className="py-1 text-right text-amber-400">Obs Vmax</th>}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/40 font-mono">
                    {[6, 12, 18, 24].map((h, i) => {
                      const dv = forecast.forecast.intensity_change_kt[i];
                      const pv = forecast.forecast.forecast_intensity_kt[i];
                      const ov = forecast.observed_outcomes.future_intensity_kt[i];

                      return (
                        <tr key={h} className={activeHorizon === h ? "bg-cyan-950/30 text-cyan-300" : ""}>
                          <td className="py-2 text-slate-300 font-sans">+{h} hours</td>
                          <td className="py-2 text-right">
                            {dv !== null ? `${dv >= 0 ? "+" : ""}${dv.toFixed(1)}` : "—"}
                          </td>
                          <td className="py-2 text-right font-semibold text-white">
                            {pv !== null ? `${pv.toFixed(1)} kt` : "—"}
                          </td>
                          {studioState === "revealed" && (
                            <td className="py-2 text-right text-amber-400">
                              {ov !== null ? `${ov.toFixed(1)} kt` : "—"}
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Card 4: Sensor Modality Coverage for this Overpass */}
            <div className="p-4 rounded-xl bg-slate-900/50 border border-slate-800 text-xs space-y-2">
              <span className="text-slate-400 font-medium block">
                Sensor Swath Presence for Overpass:
              </span>
              <div className="flex flex-wrap gap-1.5">
                {forecast.sensor_availability.modalities.map((mod) => (
                  <span
                    key={mod}
                    className="px-2 py-0.5 rounded bg-slate-950 border border-slate-800 font-mono text-cyan-300 text-[11px]"
                  >
                    {mod}
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}

export default function ForecastStudioPage() {
  return (
    <Suspense
      fallback={
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-20 flex items-center justify-center">
          <div className="flex flex-col items-center gap-3">
            <Activity className="w-10 h-10 animate-spin text-cyan-500" />
            <span className="text-sm text-slate-400">Loading Forecast Studio...</span>
          </div>
        </div>
      }
    >
      <ForecastStudioContent />
    </Suspense>
  );
}

