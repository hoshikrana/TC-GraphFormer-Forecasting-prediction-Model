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
  Play,
  Pause,
  RotateCcw,
  Eye,
  EyeOff,
  Server,
  Database,
  XCircle,
  SkipBack,
  SkipForward,
  ArrowLeft,
} from "lucide-react";

const ForecastMap = dynamic(() => import("@/components/ForecastMap"), {
  ssr: false,
  loading: () => (
    <div className="w-full h-[480px] rounded-lg bg-[#17212C] border border-[#263545] flex items-center justify-center text-[#8D9BA8] text-sm">
      Loading Forecast Map...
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
    if (!requestingCompute) return;
    const start = Date.now();
    const timer = setInterval(() => {
      setElapsedSeconds(Math.floor((Date.now() - start) / 1000));
    }, 250);
    return () => {
      clearInterval(timer);
      setElapsedSeconds(0);
    };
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
    if (!selectedStormId || !selectedSampleId) return;
    let cancelled = false;
    if (abortControllerRef.current) {
      abortControllerRef.current.abort();
      abortControllerRef.current = null;
    }
    fetchForecast(selectedStormId, selectedSampleId)
      .then((data) => {
        if (cancelled) return;
        setRequestingCompute(false);
        setErrorMessage(null);
        setComputeNotice(null);
        setIsComputedResult(false);
        setComputedMeta(null);
        setIsPlaying(false);
        setActiveHorizon(0);
        setForecast(data);
        setStudioState("predicted");
      })
      .catch((err: any) => {
        if (cancelled) return;
        setErrorMessage(err?.message || "Failed to load saved historical forecast record.");
        setStudioState("error");
      });
    return () => {
      cancelled = true;
    };
  }, [selectedStormId, selectedSampleId]);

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
          "Only 25 representative validation samples (covering all 17 storms) include bundled PyTorch input tensor fixtures. Select a [Compute Fixture] sample to execute a fresh forward pass.",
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
    if (!isPlaying) return;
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
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-5 w-full flex-1 flex flex-col space-y-4">
      {/* Compact Header (Map-First) */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-3 border-b border-[#263545] pb-3.5">
        <div>
          <div className="text-[11px] font-mono text-[#4CA6A2] uppercase tracking-wider">
            Retrospective Validation Forecast Studio · Checkpoint S24_Ep10
          </div>
          <h1 className="text-2xl font-semibold text-[#E7EDF3] tracking-tight">
            Six-Head Multi-Task Forecast Analysis
          </h1>
          <p className="text-xs text-[#8D9BA8] mt-0.5">
            Replay all{" "}
            <strong className="text-[#E7EDF3] font-medium">
              {supportedCatalog?.total_saved_forecasts?.toLocaleString() || "1,815"}
            </strong>{" "}
            archived validation forecasts or run live CPU PyTorch forward passes on{" "}
            <strong className="text-[#4CA6A2] font-medium">
              {supportedCatalog?.supported_compute_count ?? 25}
            </strong>{" "}
            bundled input-only fixtures.
          </p>
        </div>

        {/* Provenance Status Tag */}
        <div className="flex flex-col items-start md:items-end gap-1">
          <div
            className={cn(
              "px-3 py-1 rounded-md border text-xs font-mono",
              isComputedResult
                ? "bg-[#4CA6A2]/15 border-[#4CA6A2]/50 text-[#4CA6A2]"
                : studioState === "revealed"
                ? "bg-[#D99B4E]/15 border-[#D99B4E]/50 text-[#D99B4E]"
                : studioState === "predicted"
                ? "bg-[#17212C] border-[#263545] text-[#E7EDF3]"
                : "bg-[#131D27] border-[#263545] text-[#8D9BA8]"
            )}
          >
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
          </div>
          {forecast && (
            <div className="text-[11px] font-mono text-[#8D9BA8] tabular-nums">
              {computedMeta?.modelId || "S24_Ep10"} · SHA-256{" "}
              {(computedMeta?.sha256 || forecast.checkpoint_sha256 || "").slice(0, 12)} · Issue{" "}
              {formatUtcIso(forecast.issue_time_utc)}
            </div>
          )}
        </div>
      </div>

      {/* Explicit Compute Progress Banner */}
      {requestingCompute && (
        <div
          role="status"
          aria-live="polite"
          className="px-4 py-3 rounded-lg bg-[#17212C] border border-[#4CA6A2]/60 flex flex-wrap items-center justify-between gap-3 text-xs text-[#E7EDF3]"
        >
          <div>
            <div className="font-semibold text-[#4CA6A2]">
              {computeStage || "Executing PyTorch forward pass..."}
            </div>
            <div className="text-[11px] text-[#8D9BA8] font-mono tabular-nums">
              Backend: {inferenceCfg.endpointLabel} · Elapsed: {elapsedSeconds}s / {timeoutSeconds}s limit
            </div>
          </div>
          <button
            type="button"
            onClick={handleCancelComputation}
            className="px-3 py-1.5 rounded-md bg-[#0D141C] hover:bg-[#1D2936] border border-[#263545] text-[#E7EDF3] font-medium inline-flex items-center gap-1.5"
          >
            <XCircle className="w-3.5 h-3.5 text-[#D96B6B]" />
            <span>Cancel Request</span>
          </button>
        </div>
      )}

      {/* Explicit Error / Unavailable Notice */}
      {computeNotice && (
        <div
          role="alert"
          className={cn(
            "px-4 py-3 rounded-lg border flex flex-wrap items-center justify-between gap-3 text-xs bg-[#17212C]",
            computeNotice.level === "info"
              ? "border-[#4CA6A2]/50 text-[#E7EDF3]"
              : "border-[#D99B4E]/60 text-[#E7EDF3]"
          )}
        >
          <div className="max-w-3xl">
            <span
              className={cn(
                "font-semibold block",
                computeNotice.level === "info" ? "text-[#4CA6A2]" : "text-[#D99B4E]"
              )}
            >
              {computeNotice.title}
            </span>
            <span className="text-[#B8C5D1]">{computeNotice.detail}</span>
          </div>
          <div className="flex items-center gap-2">
            {computeNotice.canRetry && isSelectedSampleComputable && (
              <button
                type="button"
                onClick={handleComputeForecast}
                className="px-2.5 py-1 rounded-md bg-[#0D141C] hover:bg-[#1D2936] border border-[#263545] text-[#4CA6A2] font-medium"
              >
                Retry Compute
              </button>
            )}
            <button
              type="button"
              onClick={() => setComputeNotice(null)}
              className="text-[#8D9BA8] hover:text-[#E7EDF3] font-mono text-[11px] px-2 py-1"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* Compact Control Strip */}
      <div className="p-4 rounded-lg bg-[#17212C] border border-[#263545] space-y-3">
        <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
          <div className="md:col-span-3">
            <label
              htmlFor="forecast-storm-select"
              className="block text-[11px] font-mono text-[#8D9BA8] mb-1"
            >
              Historical Storm (17 VAL)
            </label>
            <select
              id="forecast-storm-select"
              value={selectedStormId}
              onChange={(e) => setSelectedStormId(e.target.value)}
              className="w-full px-2.5 py-2 bg-[#0D141C] border border-[#263545] rounded-md text-xs text-[#E7EDF3] focus:outline-none focus:border-[#4CA6A2] font-medium"
            >
              {catalog?.storms.map((s) => (
                <option key={s.storm_id} value={s.storm_id}>
                  {s.storm_name || "UNNAMED"} ({s.storm_id}) — {s.season} {s.basin}
                </option>
              ))}
            </select>
          </div>

          <div className="md:col-span-4">
            <label
              htmlFor="forecast-sample-select"
              className="block text-[11px] font-mono text-[#8D9BA8] mb-1"
            >
              Issue Fix ({stormDetail?.samples_timeline?.length || 0} saved ·{" "}
              {computableSamplesForStorm.length} compute-ready)
            </label>
            <select
              id="forecast-sample-select"
              value={selectedSampleId}
              onChange={(e) => setSelectedSampleId(e.target.value)}
              disabled={!stormDetail || stormDetail.samples_timeline.length === 0}
              className="w-full px-2.5 py-2 bg-[#0D141C] border border-[#263545] rounded-md text-[#E7EDF3] focus:outline-none focus:border-[#4CA6A2] font-mono text-xs"
            >
              {stormDetail?.samples_timeline.map((s, idx) => {
                const isComp = supportedSampleSet.has(s.sample_id);
                return (
                  <option key={s.sample_id} value={s.sample_id}>
                    [{idx + 1}] {formatUtcIso(s.timestamp_utc)} | Vmax:{" "}
                    {s.vmax_kt ?? "—"} kt | {s.stage_raw || "TC"}
                    {isComp ? " [Compute Fixture]" : ""}
                  </option>
                );
              })}
            </select>
          </div>

          <div className="md:col-span-5 flex flex-wrap items-center md:justify-end gap-2">
            <button
              type="button"
              onClick={() => handleLoadSavedForecast(selectedStormId, selectedSampleId)}
              disabled={studioState === "loading_saved" || requestingCompute}
              className="px-3 py-2 rounded-md bg-[#0D141C] hover:bg-[#1D2936] disabled:opacity-50 text-[#E7EDF3] text-xs font-medium border border-[#263545] inline-flex items-center gap-1.5 transition-colors"
              title="Replay verified historical model forecast from archived validation predictions"
            >
              <Database className="w-3.5 h-3.5 text-[#6EA8CE]" />
              <span>Replay Historical Forecast</span>
            </button>

            <button
              type="button"
              onClick={handleComputeForecast}
              disabled={!canComputeNow}
              className={cn(
                "px-3 py-2 rounded-md text-xs font-semibold inline-flex items-center gap-1.5 transition-colors",
                canComputeNow
                  ? "bg-[#4CA6A2] hover:bg-[#5CB8B4] text-[#0D141C]"
                  : "bg-[#131D27] border border-[#263545] text-[#54667A] cursor-not-allowed"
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
              type="button"
              onClick={toggleReveal}
              disabled={!forecast || studioState === "loading_saved"}
              className={cn(
                "px-3 py-2 rounded-md text-xs font-semibold inline-flex items-center gap-1.5 transition-colors border",
                studioState === "revealed"
                  ? "bg-[#D99B4E] hover:bg-[#E2AA63] text-[#0D141C] border-[#D99B4E]"
                  : "bg-[#0D141C] hover:bg-[#1D2936] text-[#D99B4E] border-[#D99B4E]/50"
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

        {/* Rolling Navigation & Capability Status Row */}
        <div className="pt-2.5 border-t border-[#263545] flex flex-wrap items-center justify-between gap-2 text-[11px]">
          <div className="flex flex-wrap items-center gap-2 text-[#8D9BA8]">
            <Link
              href={`/storms/?storm=${selectedStormId}&sample=${selectedSampleId}`}
              className="inline-flex items-center gap-1 px-2.5 py-1 rounded-md bg-[#0D141C] hover:bg-[#1D2936] border border-[#263545] text-[#E7EDF3] font-medium transition-colors"
            >
              <ArrowLeft className="w-3 h-3 text-[#4CA6A2]" />
              <span>Back to Storm Lifecycle</span>
            </Link>

            <div className="inline-flex items-center rounded-md bg-[#0D141C] border border-[#263545] overflow-hidden">
              <button
                type="button"
                onClick={() => handleRollIssueFix(-1)}
                disabled={selectedSampleIdx <= 0 || studioState === "loading_saved"}
                className="px-2 py-1 hover:bg-[#1D2936] disabled:opacity-40 text-[#E7EDF3] inline-flex items-center gap-1 border-r border-[#263545]"
                title="Step to previous verified overpass issue time"
              >
                <SkipBack className="w-3 h-3" />
                <span>Prev Fix</span>
              </button>
              <button
                type="button"
                onClick={() => handleRollIssueFix(1)}
                disabled={
                  !stormDetail ||
                  selectedSampleIdx < 0 ||
                  selectedSampleIdx >= stormDetail.samples_timeline.length - 1 ||
                  studioState === "loading_saved"
                }
                className="px-2 py-1 hover:bg-[#1D2936] disabled:opacity-40 text-[#E7EDF3] inline-flex items-center gap-1"
                title="Step to next verified overpass issue time (rolling 24h forecast)"
              >
                <span>Next Fix</span>
                <SkipForward className="w-3 h-3" />
              </button>
            </div>

            {isSelectedSampleComputable ? (
              <span className="px-2 py-0.5 rounded bg-[#4CA6A2]/15 border border-[#4CA6A2]/40 text-[#4CA6A2] font-mono">
                Compute-Ready Validation Fixture (1 of 25 bundled)
              </span>
            ) : (
              <span className="px-2 py-0.5 rounded bg-[#0D141C] border border-[#263545] text-[#8D9BA8]">
                Historical Replay Only — compute fixtures bundled for 25 samples
              </span>
            )}
            {!isSelectedSampleComputable && computableSamplesForStorm.length > 0 && (
              <button
                type="button"
                onClick={() => setSelectedSampleId(computableSamplesForStorm[0].sample_id)}
                className="text-[#4CA6A2] hover:underline font-medium"
              >
                Jump to compute-ready fix for {stormDetail?.storm_name || selectedStormId}
              </button>
            )}
          </div>

          <div className="font-mono text-[#8D9BA8]">
            Backend:{" "}
            <span
              className={cn(
                backendHealth?.status === "healthy" ||
                  backendHealth?.status === "ready_on_demand"
                  ? "text-[#4CA6A2]"
                  : "text-[#8D9BA8]"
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
        <div className="p-4 rounded-lg bg-[#17212C] border border-[#D96B6B]/60 text-[#D96B6B] text-sm">
          {errorMessage}
        </div>
      )}

      {forecast && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
          {/* Left: Map, Horizon Controller & Dynamic Wind Chart (7 cols) */}
          <div className="lg:col-span-7 space-y-4">
            <ForecastMap
              forecast={forecast}
              revealed={studioState === "revealed"}
              activeHorizon={activeHorizon}
              animatedHour={animatedHour}
              className="h-[480px]"
            />

            {/* Horizon Scrubber Strip */}
            <div className="p-4 rounded-lg bg-[#17212C] border border-[#263545] space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-semibold text-[#E7EDF3]">Forecast Horizon Stepper</span>
                  <span className="text-[11px] text-[#8D9BA8] font-mono">
                    {isPlaying
                      ? "Visual interpolation between discrete 6h forecast horizons"
                      : "(Discrete +0h to +24h Model Horizons)"}
                  </span>
                </div>

                <div className="flex items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => setIsPlaying(!isPlaying)}
                    aria-label={isPlaying ? "Pause horizon playback" : "Play horizon playback"}
                    className="p-1.5 rounded-md bg-[#0D141C] hover:bg-[#1D2936] text-[#4CA6A2] border border-[#263545] transition-colors"
                    title={isPlaying ? "Pause Animation" : "Play Animation"}
                  >
                    {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setIsPlaying(false);
                      setActiveHorizon(0);
                    }}
                    aria-label="Reset horizon to +0h"
                    className="p-1.5 rounded-md bg-[#0D141C] hover:bg-[#1D2936] text-[#8D9BA8] hover:text-[#E7EDF3] border border-[#263545] transition-colors"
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
                    type="button"
                    key={h}
                    onClick={() => {
                      setIsPlaying(false);
                      setActiveHorizon(h);
                    }}
                    className={cn(
                      "py-1.5 px-1 rounded-md text-xs font-mono font-medium border transition-colors text-center",
                      activeHorizon === h
                        ? "bg-[#4CA6A2]/20 border-[#4CA6A2] text-[#E7EDF3]"
                        : "bg-[#0D141C] border-[#263545] text-[#8D9BA8] hover:bg-[#1D2936] hover:text-[#E7EDF3]"
                    )}
                  >
                    +{h}h
                  </button>
                ))}
              </div>

              {/* Horizon Details Bar */}
              {currentHorizonData && (
                <div className="pt-2.5 border-t border-[#263545] space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="text-[11px] font-mono font-semibold text-[#4CA6A2] bg-[#0D141C] border border-[#263545] px-2 py-0.5 rounded">
                      {currentHorizonData.label}
                    </span>
                    <span className="text-[11px] text-[#8D9BA8] font-mono">
                      {activeHorizon === 0
                        ? "Initial Overpass Fix"
                        : `Forecast Horizon +${activeHorizon}h`}
                    </span>
                  </div>
                  <div className="grid grid-cols-3 gap-3 text-xs tabular-nums">
                    <div>
                      <span className="text-[#8D9BA8] block text-[11px]">Est. Intensity</span>
                      <span className="font-mono font-semibold text-[#4CA6A2]">
                        {currentHorizonData.predictedWind !== null
                          ? `${Math.round(currentHorizonData.predictedWind)} kt`
                          : "N/A"}
                      </span>
                      {studioState === "revealed" &&
                        currentHorizonData.observedWind !== null && (
                          <span className="text-[11px] text-[#D99B4E] ml-1.5 font-mono">
                            (Obs: {Math.round(currentHorizonData.observedWind)} kt)
                          </span>
                        )}
                    </div>

                    <div>
                      <span className="text-[#8D9BA8] block text-[11px]">Position</span>
                      <span className="font-mono text-[#E7EDF3]">
                        {currentHorizonData.center?.lat !== null &&
                        currentHorizonData.center?.lat !== undefined &&
                        currentHorizonData.center?.lon !== null &&
                        currentHorizonData.center?.lon !== undefined
                          ? `${Math.abs(currentHorizonData.center.lat).toFixed(1)}°${currentHorizonData.center.lat >= 0 ? "N" : "S"}, ${Math.abs(currentHorizonData.center.lon).toFixed(1)}°${currentHorizonData.center.lon >= 0 ? "E" : "W"}`
                          : "Not available"}
                      </span>
                    </div>

                    <div>
                      <span className="text-[#8D9BA8] block text-[11px]">Track Error</span>
                      {studioState === "revealed" ? (
                        <span className="font-mono font-semibold text-[#D99B4E]">
                          {currentHorizonData.trackError !== null
                            ? `${Math.round(currentHorizonData.trackError)} km`
                            : "Not available"}
                        </span>
                      ) : (
                        <span className="text-[#8D9BA8] font-mono">Hidden</span>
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

          {/* Right: Meteorological Diagnostic Panels (5 cols) */}
          <div className="lg:col-span-5 space-y-4">
            {/* Panel 1: Current State Diagnosis (+0h) */}
            <div className="p-4 rounded-lg bg-[#17212C] border border-[#263545] space-y-3">
              <div className="flex items-center justify-between pb-2.5 border-b border-[#263545]">
                <span className="text-xs font-semibold uppercase tracking-wider text-[#E7EDF3]">
                  Current State Diagnosis (+0h)
                </span>
                <span className="text-[11px] font-mono text-[#8D9BA8] tabular-nums">
                  {formatUtcIso(forecast.issue_time_utc)}
                </span>
              </div>

              <div className="grid grid-cols-2 gap-3">
                <div className="p-3 rounded bg-[#0D141C] border border-[#263545]">
                  <div className="flex items-center justify-between text-[#8D9BA8] text-xs mb-1">
                    <span>Vmax Est.</span>
                    <span className="font-mono text-[10px]">kt</span>
                  </div>
                  <div className="text-2xl font-semibold font-mono text-[#E7EDF3] tabular-nums">
                    {forecast.current_estimates.wind_kt !== null
                      ? forecast.current_estimates.wind_kt.toFixed(1)
                      : "N/A"}
                  </div>
                  {studioState === "revealed" &&
                    forecast.observed_outcomes.current_wind_kt !== null && (
                      <div className="text-[11px] text-[#D99B4E] font-mono tabular-nums mt-1">
                        Obs: {forecast.observed_outcomes.current_wind_kt.toFixed(1)} kt (Δ:{" "}
                        {(
                          forecast.current_estimates.wind_kt! -
                          forecast.observed_outcomes.current_wind_kt
                        ).toFixed(1)}
                        )
                      </div>
                    )}
                </div>

                <div className="p-3 rounded bg-[#0D141C] border border-[#263545]">
                  <div className="flex items-center justify-between text-[#8D9BA8] text-xs mb-1">
                    <span>Pmin Est. (+0h)</span>
                    <span className="font-mono text-[10px]">hPa</span>
                  </div>
                  <div className="text-2xl font-semibold font-mono text-[#6EA8CE] tabular-nums">
                    {forecast.current_estimates.pressure_hpa !== null
                      ? forecast.current_estimates.pressure_hpa.toFixed(1)
                      : "N/A"}
                  </div>
                  {studioState === "revealed" &&
                    forecast.observed_outcomes.current_pressure_hpa !== null && (
                      <div className="text-[11px] text-[#D99B4E] font-mono tabular-nums mt-1">
                        Obs: {forecast.observed_outcomes.current_pressure_hpa.toFixed(1)} hPa
                      </div>
                    )}
                </div>
              </div>

              <div className="p-3 rounded bg-[#0D141C] border border-[#263545] flex items-center justify-between">
                <div>
                  <div className="text-[#8D9BA8] text-[11px]">Development Stage (Current +0h)</div>
                  <div className="text-sm font-semibold text-[#E7EDF3] mt-0.5">
                    {forecast.current_estimates.stage_name}
                  </div>
                </div>
                <div className="px-2 py-0.5 rounded bg-[#17212C] border border-[#263545] text-xs font-mono text-[#4CA6A2]">
                  {forecast.current_estimates.stage_label}
                </div>
              </div>
            </div>

            {/* Panel 2: Rapid Intensification (RI) Diagnostic Bar */}
            <div className="p-4 rounded-lg bg-[#17212C] border border-[#263545] space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs font-semibold text-[#E7EDF3]">
                  24h Rapid Intensification (RI ≥ 30 kt)
                </span>
                <span className="text-xs font-mono font-semibold text-[#D99B4E] tabular-nums">
                  {forecast.forecast.ri_probability_next_24h !== null
                    ? `${(forecast.forecast.ri_probability_next_24h * 100).toFixed(1)}%`
                    : "N/A"}
                </span>
              </div>

              <div className="w-full h-2 rounded-full bg-[#0D141C] border border-[#263545] overflow-hidden">
                <div
                  className="h-full bg-[#D99B4E] transition-all duration-500"
                  style={{
                    width: `${Math.min(
                      100,
                      Math.max(0, (forecast.forecast.ri_probability_next_24h || 0) * 100)
                    )}%`,
                  }}
                />
              </div>

              <p className="text-[11px] text-[#8D9BA8] leading-snug">
                <strong className="text-[#E7EDF3] font-medium">Scientific Notice:</strong>{" "}
                Uncalibrated model score; not an operational probability.
              </p>

              {studioState === "revealed" && (
                <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545] text-xs flex items-center justify-between gap-2">
                  <span className="text-[#8D9BA8]">Observed RI Outcome:</span>
                  <span className="font-mono font-semibold text-[#D99B4E]">
                    {forecast.observed_outcomes.ri_observed_next_24h === 1
                      ? "TRUE (RI Occurred)"
                      : forecast.observed_outcomes.ri_observed_next_24h === 0
                      ? "FALSE (No RI)"
                      : "Indeterminate / Missing"}
                  </span>
                </div>
              )}
            </div>

            {/* Panel 3: Multi-Horizon Intensity Trend (ΔV) Table */}
            <div className="p-4 rounded-lg bg-[#17212C] border border-[#263545] space-y-2.5">
              <div className="flex items-center justify-between pb-2 border-b border-[#263545]">
                <span className="text-xs font-semibold text-[#E7EDF3]">
                  Multi-Horizon Intensity Trajectory
                </span>
                <span className="text-[11px] text-[#8D9BA8] font-mono">kt (1-min)</span>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="text-[#8D9BA8] border-b border-[#263545] font-mono">
                      <th className="py-1.5 text-left">Horizon</th>
                      <th className="py-1.5 text-right">ΔV (kt)</th>
                      <th className="py-1.5 text-right">Pred Vmax</th>
                      {studioState === "revealed" && (
                        <th className="py-1.5 text-right text-[#D99B4E]">Obs Vmax</th>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#263545]/60 font-mono tabular-nums">
                    {[6, 12, 18, 24].map((h, i) => {
                      const dv = forecast.forecast.intensity_change_kt[i];
                      const pv = forecast.forecast.forecast_intensity_kt[i];
                      const ov = forecast.observed_outcomes.future_intensity_kt[i];

                      return (
                        <tr
                          key={h}
                          className={
                            activeHorizon === h ? "bg-[#4CA6A2]/15 text-[#E7EDF3]" : "text-[#B8C5D1]"
                          }
                        >
                          <td className="py-2 font-sans">+{h} hours</td>
                          <td className="py-2 text-right">
                            {dv !== null ? `${dv >= 0 ? "+" : ""}${dv.toFixed(1)}` : "—"}
                          </td>
                          <td className="py-2 text-right font-semibold text-[#E7EDF3]">
                            {pv !== null ? `${pv.toFixed(1)} kt` : "—"}
                          </td>
                          {studioState === "revealed" && (
                            <td className="py-2 text-right text-[#D99B4E]">
                              {ov !== null ? `${ov.toFixed(1)} kt` : "N/A (masked)"}
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <p className="text-[10px] text-[#8D9BA8]">
                Note: Pmin is diagnosed at +0h only; future +6h to +24h predictions cover Vmax (ΔV),
                RI score, and track displacement.
              </p>
            </div>

            {/* Panel 4: Sensor Modality Coverage */}
            <div className="p-4 rounded-lg bg-[#17212C] border border-[#263545] text-xs space-y-2">
              <span className="text-[#B8C5D1] font-medium block">
                Sensor Swath Presence for Overpass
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
                          ? "bg-[#4CA6A2]/15 border-[#4CA6A2]/40 text-[#E7EDF3]"
                          : "bg-[#0D141C] border-[#263545] text-[#54667A] line-through"
                      )}
                    >
                      {mod}
                    </span>
                  );
                })}
              </div>
              <div className="text-[11px] text-[#8D9BA8] font-mono">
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
        <div className="min-h-screen flex items-center justify-center bg-[#0D141C] text-[#8D9BA8]">
          Loading Forecast Studio...
        </div>
      }
    >
      <ForecastStudioContent />
    </Suspense>
  );
}
