"use client";

import React, { useEffect, useState, useMemo, useRef, useCallback, Suspense } from "react";
import Link from "next/link";
import dynamic from "next/dynamic";
import { useSearchParams } from "next/navigation";
import ForecastIntensityChart from "@/components/ForecastIntensityChart";
import { fetchCatalog, fetchStorm, fetchForecast } from "@/lib/api";
import {
  checkBackendHealth,
  fetchSupportedComputeSamples,
  requestModelComputation,
  displacementToGeodetic,
  getInferenceConfig,
  InferenceBackendHealth,
  InferenceClientError,
  SupportedSamplesCatalog,
} from "@/lib/inferenceProvider";
import { CatalogData, StormDetail, ForecastRecord } from "@/lib/types";
import { formatUtcIso, cn } from "@/lib/utils";
import {
  Activity,
  Play,
  Pause,
  RotateCcw,
  Eye,
  EyeOff,
  Wind,
  Gauge,
  Zap,
  AlertTriangle,
  Info,
  Server,
  Database,
  XCircle,
  Sparkles,
  SkipBack,
  SkipForward,
  ArrowLeft,
} from "lucide-react";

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

const HORIZONS = [0, 6, 12, 18, 24] as const;

type StudioState = "selecting" | "loading_saved" | "predicted" | "revealed" | "error";

interface ComputeNotice {
  level: "warning" | "error" | "info";
  title: string;
  detail: string;
  canRetry?: boolean;
}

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

  // Supported 25-fixture index & compute backend state
  const [supportedCatalog, setSupportedCatalog] = useState<SupportedSamplesCatalog | null>(null);
  const [backendHealth, setBackendHealth] = useState<InferenceBackendHealth | null>(null);
  const [isComputedResult, setIsComputedResult] = useState<boolean>(false);
  const [computedMeta, setComputedMeta] = useState<{
    device: string;
    executionMs: number;
    sha256: string;
    modelId: string;
    provenance: string;
  } | null>(null);
  const [computeNotice, setComputeNotice] = useState<ComputeNotice | null>(null);
  const [requestingCompute, setRequestingCompute] = useState<boolean>(false);
  const [computeStage, setComputeStage] = useState<string>("");
  const [elapsedSeconds, setElapsedSeconds] = useState<number>(0);

  const abortControllerRef = useRef<AbortController | null>(null);

  // Horizon step playback (with smooth visual interpolation between discrete 6h horizons)
  const [activeHorizon, setActiveHorizon] = useState<number>(0);
  const [animatedHour, setAnimatedHour] = useState<number | null>(null);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);

  const supportedSampleSet = useMemo(() => {
    return new Set(supportedCatalog?.sample_ids || []);
  }, [supportedCatalog]);

  const isSelectedSampleComputable = useMemo(() => {
    return Boolean(selectedSampleId && supportedSampleSet.has(selectedSampleId));
  }, [selectedSampleId, supportedSampleSet]);

  const computableSamplesForStorm = useMemo(() => {
    if (!supportedCatalog || !selectedStormId) return [];
    return supportedCatalog.samples.filter((s) => s.storm_id === selectedStormId);
  }, [supportedCatalog, selectedStormId]);

  const inferenceCfg = useMemo(() => getInferenceConfig(), []);
  const timeoutSeconds = Math.round(inferenceCfg.timeoutMs / 1000);

  // Load supported compute sample manifest & probe backend health on mount
  useEffect(() => {
    fetchSupportedComputeSamples().then(setSupportedCatalog);
    checkBackendHealth().then(setBackendHealth);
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
        const targetSample =
          querySample && detail.samples_timeline.some((s) => s.sample_id === querySample)
            ? querySample
            : detail.samples_timeline[Math.floor(detail.samples_timeline.length / 2)].sample_id;
        setSelectedSampleId(targetSample);
      }
    });
  }, [selectedStormId, querySample]);

  // Elapsed timer during active compute request
  useEffect(() => {
    if (!requestingCompute) {
      setElapsedSeconds(0);
      return;
    }
    const start = Date.now();
    const timer = setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - start) / 1000));
    }, 250);
    return () => clearInterval(timer);
  }, [requestingCompute]);

  // Cancel any in-flight computation on unmount
  useEffect(() => {
    return () => {
      abortControllerRef.current?.abort();
    };
  }, []);

  // Load saved historical forecast from static archive (never reveals ground truth automatically)
  const handleLoadSavedForecast = useCallback(
    async (stormId: string, sampleId: string) => {
      if (!stormId || !sampleId) return;
      // Cancel any previous in-flight compute job when changing sample
      if (abortControllerRef.current) {
        abortControllerRef.current.abort();
        abortControllerRef.current = null;
        setRequestingCompute(false);
      }

      setStudioState("loading_saved");
      setErrorMessage(null);
      setComputeNotice(null);
      setIsComputedResult(false);
      setComputedMeta(null);
      setIsPlaying(false);
      setActiveHorizon(0);

      try {
        const data = await fetchForecast(stormId, sampleId);
        setForecast(data);
        setStudioState("predicted");
      } catch (err: any) {
        setErrorMessage(err.message || "Failed to load saved historical forecast record.");
        setStudioState("error");
      }
    },
    []
  );

  // Auto-load saved historical replay when storm/sample selection changes
  useEffect(() => {
    if (selectedStormId && selectedSampleId) {
      handleLoadSavedForecast(selectedStormId, selectedSampleId);
    }
  }, [selectedStormId, selectedSampleId, handleLoadSavedForecast]);

  // Cancel active model computation
  const handleCancelComputation = () => {
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
  };

  // Run real PyTorch model computation on a supported input fixture
  const handleComputeForecast = async () => {
    if (!selectedSampleId || requestingCompute) return;

    if (!isSelectedSampleComputable) {
      setComputeNotice({
        level: "info",
        title: "Saved Historical Replay Only for This Overpass",
        detail:
          "Only 25 representative validation samples (covering all 17 storms) include bundled PyTorch input tensor fixtures. Select a ⚡ Compute Fixture sample to execute a fresh forward pass.",
      });
      return;
    }

    const controller = new AbortController();
    abortControllerRef.current = controller;
    setRequestingCompute(true);
    setComputeNotice(null);
    setComputeStage("Preparing input-only validation fixture...");

    try {
      const liveRes = await requestModelComputation(selectedSampleId, {
        modelId: "S24_Ep10",
        signal: controller.signal,
        onStageChange: setComputeStage,
      });

      // Keep ground truth strictly hidden after fresh forecast generation
      setIsComputedResult(true);
      setComputedMeta({
        device: liveRes.model_metadata.device,
        executionMs: liveRes.model_metadata.execution_time_ms,
        sha256: liveRes.model_metadata.checkpoint_sha256,
        modelId: liveRes.model_metadata.model_id,
        provenance: liveRes.model_metadata.provenance,
      });

      setForecast((prev) => {
        if (!prev) return prev;
        const issueLat = prev.issue_center.lat;
        const issueLon = prev.issue_center.lon;
        const updatedCenters =
          issueLat !== null && issueLon !== null
            ? liveRes.forecast.horizons_hours.map((h, idx) => {
                const disp = liveRes.forecast.track_displacement_east_north_km[idx];
                const geo = displacementToGeodetic(issueLat, issueLon, disp[0], disp[1]);
                return {
                  horizon_hours: h,
                  lat: geo.lat,
                  lon: geo.lon,
                  dx_east_km: disp[0],
                  dy_north_km: disp[1],
                };
              })
            : prev.forecast.forecast_centers;

        return {
          ...prev,
          prediction_source: `computed_pytorch_${liveRes.model_metadata.model_id}`,
          current_estimates: {
            ...prev.current_estimates,
            wind_kt: liveRes.current_estimates.wind_kt,
            pressure_hpa: liveRes.current_estimates.pressure_hpa,
            stage_class: liveRes.current_estimates.stage_class,
            stage_label: liveRes.current_estimates.stage_label,
            stage_name: liveRes.current_estimates.stage_name,
            stage_probabilities: liveRes.current_estimates.stage_probabilities,
          },
          forecast: {
            ...prev.forecast,
            intensity_change_kt: liveRes.forecast.intensity_change_kt,
            forecast_intensity_kt: liveRes.forecast.forecast_intensity_kt,
            ri_probability_next_24h: liveRes.forecast.ri_probability_next_24h,
            track_displacement_east_north_km:
              liveRes.forecast.track_displacement_east_north_km,
            forecast_centers: updatedCenters,
          },
        };
      });
      setStudioState("predicted");
    } catch (err: any) {
      // NEVER silently substitute a saved historical result as newly computed
      const code = err instanceof InferenceClientError ? err.code : "service_unavailable";
      if (code === "cancelled") {
        setComputeNotice({
          level: "info",
          title: "Computation Cancelled",
          detail:
            "The model computation request was cancelled. The display remains on the archived historical forecast.",
          canRetry: true,
        });
      } else if (code === "timeout") {
        setComputeNotice({
          level: "warning",
          title: `Inference Timed Out (${timeoutSeconds}s limit)`,
          detail:
            "The remote inference queue or cold start exceeded the configured timeout. You can retry manually, or continue inspecting the verified historical replay below.",
          canRetry: true,
        });
      } else {
        setComputeNotice({
          level: "warning",
          title: "Model Compute Service Unavailable",
          detail: `${
            err?.message || "Backend unreachable."
          } Displaying the saved historical forecast archive — not a newly computed run.`,
          canRetry: inferenceCfg.mode !== "disabled",
        });
      }
    } finally {
      abortControllerRef.current = null;
      setRequestingCompute(false);
      setComputeStage("");
    }
  };

  // Horizon animation loop using smooth visual interpolation between discrete 6h model horizons
  useEffect(() => {
    if (!isPlaying) {
      setAnimatedHour(null);
      return;
    }
    let rafId = 0;
    const durationMs = 6400; // 24h cycle in 6.4 seconds
    const startTs = performance.now();

    const tick = (now: number) => {
      const elapsed = (now - startTs) % durationMs;
      const frac = elapsed / durationMs;
      const hCont = frac * 24;
      setAnimatedHour(hCont);
      const nearestDiscrete = HORIZONS[Math.min(4, Math.floor((hCont + 3) / 6))];
      setActiveHorizon(nearestDiscrete);
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(rafId);
      setAnimatedHour(null);
    };
  }, [isPlaying]);

  // Rolling historical forecast stepping (Prev / Next overpass issue fix)
  const selectedSampleIdx = useMemo(() => {
    if (!stormDetail || !selectedSampleId) return -1;
    return stormDetail.samples_timeline.findIndex((s) => s.sample_id === selectedSampleId);
  }, [stormDetail, selectedSampleId]);

  const handleRollIssueFix = (delta: number) => {
    if (!stormDetail || selectedSampleIdx < 0) return;
    const nextIdx = selectedSampleIdx + delta;
    if (nextIdx >= 0 && nextIdx < stormDetail.samples_timeline.length) {
      setSelectedSampleId(stormDetail.samples_timeline[nextIdx].sample_id);
    }
  };

  // Reveal observed outcome toggle (kept strictly separate from forecast generation)
  const toggleReveal = () => {
    if (studioState === "predicted") {
      setStudioState("revealed");
    } else if (studioState === "revealed") {
      setStudioState("predicted");
    }
  };

  // Current Horizon Data
  const horizonIndex = activeHorizon === 0 ? null : activeHorizon / 6 - 1;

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

    const fc = forecast.forecast.forecast_centers.find(
      (c) => c.horizon_hours === activeHorizon
    );
    const oc = forecast.observed_outcomes.observed_centers?.find(
      (c) => c.horizon_hours === activeHorizon
    );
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

  const canComputeNow =
    isSelectedSampleComputable &&
    inferenceCfg.mode !== "disabled" &&
    !requestingCompute &&
    studioState !== "loading_saved";

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full flex-1 flex flex-col space-y-6">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-6">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold text-cyan-400 uppercase tracking-wider mb-1">
            <Activity className="w-4 h-4" />
            <span>Retrospective Validation Forecast Studio & Verification Engine</span>
          </div>
          <h1 className="text-3xl font-bold text-white tracking-tight">
            Six-Head Multi-Task Forecast Analysis
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Replay all{" "}
            <strong className="text-slate-200">
              {supportedCatalog?.total_saved_forecasts?.toLocaleString() || "1,815"}
            </strong>{" "}
            archived TC-PRIMED validation forecasts or execute fresh PyTorch forward passes on{" "}
            <strong className="text-emerald-300">
              {supportedCatalog?.supported_compute_count ?? 25}
            </strong>{" "}
            prepared input-only fixtures (checkpoint{" "}
            <code className="text-cyan-300">S24_Ep10</code>).
          </p>
        </div>

        {/* Provenance State Pill */}
        <div className="flex flex-col items-start md:items-end gap-1.5">
          <div
            className={cn(
              "px-3 py-1.5 rounded-full border text-xs font-mono flex items-center gap-2",
              isComputedResult
                ? "bg-emerald-950/60 border-emerald-700/60 text-emerald-300"
                : studioState === "revealed"
                ? "bg-amber-950/60 border-amber-700/60 text-amber-300"
                : studioState === "predicted"
                ? "bg-cyan-950/60 border-cyan-700/60 text-cyan-300"
                : "bg-slate-900 border-slate-800 text-slate-400"
            )}
          >
            <span
              className={cn(
                "w-2 h-2 rounded-full",
                isComputedResult
                  ? "bg-emerald-400 animate-pulse"
                  : studioState === "revealed"
                  ? "bg-amber-400"
                  : studioState === "predicted"
                  ? "bg-cyan-400 animate-pulse"
                  : "bg-slate-500"
              )}
            />
            <span>
              {studioState === "revealed"
                ? isComputedResult
                  ? `Computed Forecast + Ground Truth Revealed (${computedMeta?.executionMs ?? "—"} ms)`
                  : "Ground Truth Revealed"
                : isComputedResult
                ? `Computed via PyTorch Model (S24_Ep10, ${computedMeta?.executionMs ?? "—"} ms)`
                : studioState === "predicted"
                ? "Saved Historical Model Forecast (S24_Ep10)"
                : studioState === "loading_saved"
                ? "Loading historical archive..."
                : "Awaiting Selection"}
            </span>
          </div>
          {forecast && (
            <div className="text-[11px] font-mono text-slate-500">
              Checkpoint: {computedMeta?.modelId || "S24_Ep10"} • SHA-256{" "}
              {(computedMeta?.sha256 || forecast.checkpoint_sha256 || "").slice(0, 12)}... • Issue{" "}
              {formatUtcIso(forecast.issue_time_utc)}
            </div>
          )}
        </div>
      </div>

      {/* Explicit Compute Progress Banner (Cancellable, Bounded Timeout) */}
      {requestingCompute && (
        <div
          role="status"
          aria-live="polite"
          className="p-4 rounded-xl bg-emerald-950/30 border border-emerald-700/50 flex flex-wrap items-center justify-between gap-3 text-xs text-emerald-200"
        >
          <div className="flex items-center gap-3">
            <Activity className="w-4 h-4 text-emerald-400 animate-spin shrink-0" />
            <div>
              <div className="font-semibold">
                {computeStage || "Executing PyTorch forward pass..."}
              </div>
              <div className="text-[11px] text-emerald-300/80 font-mono">
                Backend: {inferenceCfg.endpointLabel} • Elapsed: {elapsedSeconds}s /{" "}
                {timeoutSeconds}s limit
              </div>
            </div>
          </div>
          <button
            onClick={handleCancelComputation}
            className="px-3 py-1.5 rounded-lg bg-slate-900 hover:bg-slate-800 border border-slate-700 text-slate-200 font-medium flex items-center gap-1.5"
          >
            <XCircle className="w-3.5 h-3.5 text-rose-400" />
            <span>Cancel Request</span>
          </button>
        </div>
      )}

      {/* Explicit Error / Unavailable Notice */}
      {computeNotice && (
        <div
          role="alert"
          className={cn(
            "p-3.5 rounded-xl border flex flex-wrap items-center justify-between gap-3 text-xs",
            computeNotice.level === "info"
              ? "bg-slate-900 border-cyan-900/60 text-cyan-200"
              : "bg-slate-900 border-amber-900/60 text-amber-200"
          )}
        >
          <div className="flex items-start gap-2.5 max-w-3xl">
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <div>
              <span className="font-semibold block">{computeNotice.title}</span>
              <span className="text-slate-300">{computeNotice.detail}</span>
            </div>
          </div>
          <div className="flex items-center gap-2">
            {computeNotice.canRetry && isSelectedSampleComputable && (
              <button
                onClick={handleComputeForecast}
                className="px-2.5 py-1 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-cyan-300 font-medium"
              >
                Retry Compute
              </button>
            )}
            <button
              onClick={() => setComputeNotice(null)}
              className="text-slate-400 hover:text-white font-mono text-[11px] px-2 py-1"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* Control Strip: Storm selector, overpass scrubber, & Action buttons */}
      <div className="p-5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
          {/* Storm Dropdown (3 cols) */}
          <div className="md:col-span-3">
            <label
              htmlFor="forecast-storm-select"
              className="block text-xs font-medium text-slate-400 mb-1"
            >
              Select Historical Storm (17 VAL)
            </label>
            <select
              id="forecast-storm-select"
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
            <label
              htmlFor="forecast-sample-select"
              className="block text-xs font-medium text-slate-400 mb-1"
            >
              Observation Issue Fix ({stormDetail?.samples_timeline?.length || 0} saved •{" "}
              {computableSamplesForStorm.length} compute-ready)
            </label>
            <select
              id="forecast-sample-select"
              value={selectedSampleId}
              onChange={(e) => setSelectedSampleId(e.target.value)}
              disabled={!stormDetail || stormDetail.samples_timeline.length === 0}
              className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-slate-200 focus:outline-none focus:border-cyan-500 font-mono text-xs"
            >
              {stormDetail?.samples_timeline.map((s, idx) => {
                const isComp = supportedSampleSet.has(s.sample_id);
                return (
                  <option key={s.sample_id} value={s.sample_id}>
                    {isComp ? "⚡ " : ""}[{idx + 1}] {formatUtcIso(s.timestamp_utc)} | Vmax:{" "}
                    {s.vmax_kt ?? "—"} kt | {s.stage_raw || "TC"}
                    {isComp ? " [Compute Fixture]" : ""}
                  </option>
                );
              })}
            </select>
          </div>

          {/* Actions (5 cols) */}
          <div className="md:col-span-5 flex flex-wrap items-center justify-end gap-2">
            <button
              onClick={() => handleLoadSavedForecast(selectedStormId, selectedSampleId)}
              disabled={studioState === "loading_saved" || requestingCompute}
              className="px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 disabled:opacity-50 text-slate-200 text-xs font-medium border border-slate-700 flex items-center gap-1.5 transition-colors"
              title="Replay verified historical model forecast from archived validation predictions"
            >
              <Database className="w-3.5 h-3.5 text-cyan-400" />
              <span>Replay Historical Forecast</span>
            </button>

            <button
              onClick={handleComputeForecast}
              disabled={!canComputeNow}
              className={cn(
                "px-3 py-2 rounded-lg text-xs font-semibold flex items-center gap-1.5 transition-all shadow-sm",
                canComputeNow
                  ? "bg-gradient-to-r from-emerald-500 to-cyan-500 hover:from-emerald-400 hover:to-cyan-400 text-slate-950"
                  : "bg-slate-900 border border-slate-800 text-slate-500 cursor-not-allowed"
              )}
              title={
                !isSelectedSampleComputable
                  ? "Compute Forecast is only enabled for the 25 samples with bundled PyTorch input fixtures"
                  : inferenceCfg.mode === "disabled"
                  ? "Server-side compute is currently disabled in this static deployment"
                  : "Execute a real PyTorch forward pass on this prepared input-only fixture"
              }
            >
              <Server className="w-3.5 h-3.5" />
              <span>{requestingCompute ? "Computing..." : "Compute Forecast"}</span>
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

        {/* Explicit Replay vs Compute Capability & Rolling Navigation Bar */}
        <div className="pt-3 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-2 text-slate-400">
            <Link
              href={`/storms/?storm=${selectedStormId}&sample=${selectedSampleId}`}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-800 text-cyan-300 font-medium transition-colors"
            >
              <ArrowLeft className="w-3 h-3" />
              <span>Back to Storm Lifecycle</span>
            </Link>

            <div className="inline-flex items-center rounded-lg bg-slate-950 border border-slate-800 overflow-hidden">
              <button
                onClick={() => handleRollIssueFix(-1)}
                disabled={selectedSampleIdx <= 0 || studioState === "loading_saved"}
                className="px-2 py-1 hover:bg-slate-800 disabled:opacity-40 text-slate-300 flex items-center gap-1 border-r border-slate-800"
                title="Step to previous verified overpass issue time"
              >
                <SkipBack className="w-3 h-3" />
                <span>Prev Fix</span>
              </button>
              <button
                onClick={() => handleRollIssueFix(1)}
                disabled={
                  !stormDetail ||
                  selectedSampleIdx < 0 ||
                  selectedSampleIdx >= stormDetail.samples_timeline.length - 1 ||
                  studioState === "loading_saved"
                }
                className="px-2 py-1 hover:bg-slate-800 disabled:opacity-40 text-slate-300 flex items-center gap-1"
                title="Step to next verified overpass issue time (rolling 24h forecast)"
              >
                <span>Next Fix</span>
                <SkipForward className="w-3 h-3" />
              </button>
            </div>

            {isSelectedSampleComputable ? (
              <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-emerald-950/60 border border-emerald-800/50 text-emerald-300 font-medium">
                <Sparkles className="w-3 h-3" />
                <span>Compute-Ready Validation Fixture (1 of 25 bundled)</span>
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded bg-slate-950 border border-slate-800 text-slate-400">
                <Database className="w-3 h-3 text-cyan-400" />
                <span>
                  Historical Replay Only — input tensor fixtures are prepared for 25 representative samples
                </span>
              </span>
            )}
            {!isSelectedSampleComputable && computableSamplesForStorm.length > 0 && (
              <button
                onClick={() => setSelectedSampleId(computableSamplesForStorm[0].sample_id)}
                className="text-emerald-400 hover:text-emerald-300 underline font-medium"
              >
                Jump to compute-ready fix for {stormDetail?.storm_name || selectedStormId}
              </button>
            )}
          </div>

          <div className="font-mono text-slate-500">
            Backend:{" "}
            <span
              className={cn(
                backendHealth?.status === "healthy" ||
                  backendHealth?.status === "ready_on_demand"
                  ? "text-emerald-400"
                  : "text-slate-400"
              )}
            >
              {backendHealth
                ? `${backendHealth.status.replace(/_/g, " ")} (${backendHealth.endpointLabel})`
                : "checking..."}
            </span>
          </div>
        </div>
      </div>

      {/* Main Studio Grid */}
      {errorMessage && (
        <div className="p-4 rounded-xl bg-rose-950/40 border border-rose-800 text-rose-200 text-sm">
          {errorMessage}
        </div>
      )}

      {forecast && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Left: Map, Horizon Controller & Dynamic Wind Chart (7 cols) */}
          <div className="lg:col-span-7 space-y-4">
            <ForecastMap
              forecast={forecast}
              revealed={studioState === "revealed"}
              activeHorizon={activeHorizon}
              animatedHour={animatedHour}
              className="h-[500px]"
            />

            {/* Horizon Scrubber Strip */}
            <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-slate-200">Forecast Horizon Stepper</span>
                  <span className="text-[11px] text-slate-500 font-mono">
                    {isPlaying
                      ? "Visual interpolation between discrete 6h forecast horizons"
                      : "(Discrete +0h to +24h Model Horizons)"}
                  </span>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    onClick={() => setIsPlaying(!isPlaying)}
                    aria-label={isPlaying ? "Pause horizon playback" : "Play horizon playback"}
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
                    aria-label="Reset horizon to +0h"
                    className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-400 border border-slate-700 transition-colors"
                    title="Reset to +0h"
                  >
                    <RotateCcw className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {/* Horizon Buttons */}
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
                      {activeHorizon === 0
                        ? "Initial Overpass Fix"
                        : `Forecast Horizon +${activeHorizon}h`}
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
                      {studioState === "revealed" &&
                        currentHorizonData.observedWind !== null && (
                          <span className="text-[11px] text-amber-400 ml-1.5 font-mono">
                            (Obs: {Math.round(currentHorizonData.observedWind)} kt)
                          </span>
                        )}
                    </div>

                    <div>
                      <span className="text-slate-500 block text-[11px]">Position:</span>
                      <span className="font-mono text-slate-300">
                        {currentHorizonData.center?.lat !== null &&
                        currentHorizonData.center?.lat !== undefined &&
                        currentHorizonData.center?.lon !== null &&
                        currentHorizonData.center?.lon !== undefined
                          ? `${Math.abs(currentHorizonData.center.lat).toFixed(1)}°${currentHorizonData.center.lat >= 0 ? "N" : "S"}, ${Math.abs(currentHorizonData.center.lon).toFixed(1)}°${currentHorizonData.center.lon >= 0 ? "E" : "W"}`
                          : "Not available"}
                      </span>
                    </div>

                    <div>
                      <span className="text-slate-500 block text-[11px]">Track Error:</span>
                      {studioState === "revealed" ? (
                        <span className="font-mono font-semibold text-amber-400">
                          {currentHorizonData.trackError !== null
                            ? `${Math.round(currentHorizonData.trackError)} km`
                            : "Not available"}
                        </span>
                      ) : (
                        <span className="text-slate-500 font-mono">Hidden</span>
                      )}
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Dynamic Wind Intensity Forecast Chart */}
            <ForecastIntensityChart
              forecast={forecast}
              revealed={studioState === "revealed"}
              activeHorizon={activeHorizon}
              onSelectHorizon={(h) => {
                setIsPlaying(false);
                setActiveHorizon(h);
              }}
            />
          </div>

          {/* Right: Meteorological Diagnostic Cards (5 cols) */}
          <div className="lg:col-span-5 space-y-4">
            {/* Card 1: Current State Diagnostics (+0h) */}
            <div className="p-5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-4">
              <div className="flex items-center justify-between pb-3 border-b border-slate-800">
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
                  Current State Diagnosis (+0h)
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
                  {studioState === "revealed" &&
                    forecast.observed_outcomes.current_wind_kt !== null && (
                      <div className="text-[11px] text-amber-400 font-mono mt-1">
                        Obs: {forecast.observed_outcomes.current_wind_kt.toFixed(1)} kt (Δ:{" "}
                        {(
                          forecast.current_estimates.wind_kt! -
                          forecast.observed_outcomes.current_wind_kt
                        ).toFixed(1)}
                        )
                      </div>
                    )}
                </div>

                {/* Pressure */}
                <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                  <div className="flex items-center justify-between text-slate-500 text-xs mb-1">
                    <span className="flex items-center gap-1">
                      <Gauge className="w-3.5 h-3.5 text-blue-400" />
                      <span>Pmin Est. (+0h)</span>
                    </span>
                    <span className="font-mono text-[10px]">hPa</span>
                  </div>
                  <div className="text-2xl font-bold font-mono text-white">
                    {forecast.current_estimates.pressure_hpa !== null
                      ? forecast.current_estimates.pressure_hpa.toFixed(1)
                      : "N/A"}
                  </div>
                  {studioState === "revealed" &&
                    forecast.observed_outcomes.current_pressure_hpa !== null && (
                      <div className="text-[11px] text-amber-400 font-mono mt-1">
                        Obs: {forecast.observed_outcomes.current_pressure_hpa.toFixed(1)} hPa
                      </div>
                    )}
                </div>
              </div>

              {/* Stage Classification */}
              <div className="p-3 rounded-lg bg-slate-950 border border-slate-800 flex items-center justify-between">
                <div>
                  <div className="text-slate-500 text-xs">Development Stage (Current +0h)</div>
                  <div className="text-sm font-bold text-white mt-0.5">
                    {forecast.current_estimates.stage_name}
                  </div>
                </div>
                <div className="px-2.5 py-1 rounded bg-slate-800 border border-slate-700 text-xs font-mono text-cyan-300">
                  {forecast.current_estimates.stage_label}
                </div>
              </div>
            </div>

            {/* Card 2: Rapid Intensification (RI) Diagnostic Bar */}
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

              <div className="w-full h-2.5 rounded-full bg-slate-950 border border-slate-800 overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-cyan-500 via-amber-400 to-red-500 transition-all duration-500"
                  style={{
                    width: `${Math.min(
                      100,
                      Math.max(0, (forecast.forecast.ri_probability_next_24h || 0) * 100)
                    )}%`,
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
                      : "Indeterminate / Missing Future Target"}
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
                <span className="text-[11px] text-slate-500 font-mono">
                  kt (1-min sustained)
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-slate-500 border-b border-slate-800/60 font-mono">
                      <th className="py-1 text-left">Horizon</th>
                      <th className="py-1 text-right">ΔV (kt)</th>
                      <th className="py-1 text-right">Pred Vmax</th>
                      {studioState === "revealed" && (
                        <th className="py-1 text-right text-amber-400">Obs Vmax</th>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/40 font-mono">
                    {[6, 12, 18, 24].map((h, i) => {
                      const dv = forecast.forecast.intensity_change_kt[i];
                      const pv = forecast.forecast.forecast_intensity_kt[i];
                      const ov = forecast.observed_outcomes.future_intensity_kt[i];

                      return (
                        <tr
                          key={h}
                          className={
                            activeHorizon === h ? "bg-cyan-950/30 text-cyan-300" : ""
                          }
                        >
                          <td className="py-2 text-slate-300 font-sans">+{h} hours</td>
                          <td className="py-2 text-right">
                            {dv !== null ? `${dv >= 0 ? "+" : ""}${dv.toFixed(1)}` : "—"}
                          </td>
                          <td className="py-2 text-right font-semibold text-white">
                            {pv !== null ? `${pv.toFixed(1)} kt` : "—"}
                          </td>
                          {studioState === "revealed" && (
                            <td className="py-2 text-right text-amber-400">
                              {ov !== null ? `${ov.toFixed(1)} kt` : "N/A (masked)"}
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Card 4: Sensor Modality Coverage */}
            <div className="p-4 rounded-xl bg-slate-900/50 border border-slate-800 text-xs space-y-2">
              <span className="text-slate-400 font-medium block">
                Sensor Swath Presence for Overpass:
              </span>
              <div className="flex flex-wrap gap-1.5">
                {["IR", "PMW", "GPROF", "Radar", "ERA5"].map((mod) => {
                  const present =
                    forecast.sensor_availability.modalities.includes(mod);
                  return (
                    <span
                      key={mod}
                      className={cn(
                        "px-2 py-0.5 rounded font-mono text-[11px] border",
                        present
                          ? "bg-cyan-950/60 border-cyan-800/60 text-cyan-300"
                          : "bg-slate-950 border-slate-800 text-slate-600 line-through"
                      )}
                    >
                      {mod}
                    </span>
                  );
                })}
              </div>
              <div className="text-[11px] text-slate-500 pt-1">
                Causal Temporal Context: {forecast.history.length} prior overpasses within ≤ 72h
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
        <div className="min-h-screen flex items-center justify-center bg-slate-950 text-slate-400">
          Loading Forecast Studio...
        </div>
      }
    >
      <ForecastStudioContent />
    </Suspense>
  );
}
