/**
 * Client-Side Inference Provider for TC-GraphFormer (Phase 4B).
 * Supports:
 *   1. Official @gradio/client protocol against a public Hugging Face Space (zero secrets in browser).
 *   2. Local or self-hosted FastAPI inference server (for local verification & Docker serving).
 *   3. Explicit static-only / service-unavailable state with bounded, cancellable timeouts.
 *
 * Scientific Guardrails:
 *   - Never silently returns a saved historical forecast as a newly computed forecast.
 *   - Enforces the 25-sample supported input-fixture allowlist before dispatching requests.
 *   - Never exposes Hugging Face write tokens in NEXT_PUBLIC_* variables.
 */

export type InferenceBackendMode = "gradio" | "fastapi" | "disabled";

export interface InferenceConfig {
  mode: InferenceBackendMode;
  endpointLabel: string;
  fastapiUrl?: string;
  hfSpace?: string;
  hfApiName: string;
  timeoutMs: number;
}

export interface SupportedInferenceSample {
  sample_id: string;
  storm_id: string;
  storm_name: string;
  timestamp_epoch: number | null;
  history_length: number | null;
  has_radar: boolean | null;
}

export interface SupportedSamplesCatalog {
  schema_version: string;
  model_id: string;
  checkpoint_sha256: string;
  total_saved_forecasts: number;
  supported_compute_count: number;
  sample_ids: string[];
  samples: SupportedInferenceSample[];
}

export interface InferenceBackendHealth {
  status: "healthy" | "ready_on_demand" | "initializing" | "offline" | "disabled";
  mode: InferenceBackendMode;
  service?: string;
  model_id?: string;
  version?: string;
  device?: string;
  supported_samples_count?: number;
  endpointLabel: string;
  note?: string;
}

export interface ComputedForecastResponse {
  schema_version: string;
  sample_id: string;
  storm_id: string;
  timestamp_epoch: number;
  model_metadata: {
    model_id: string;
    model_type: string;
    checkpoint_sha256: string;
    device: string;
    execution_time_ms: number;
    provenance: string;
  };
  sensor_availability: {
    history_length: number;
    has_ir: boolean;
    has_pmw: boolean;
    has_gprof: boolean;
    has_radar: boolean;
    has_env: boolean;
  };
  current_estimates: {
    wind_kt: number;
    pressure_hpa: number;
    stage_class: number;
    stage_label: string;
    stage_name: string;
    stage_probabilities: number[];
  };
  forecast: {
    horizons_hours: number[];
    intensity_change_kt: number[];
    forecast_intensity_kt: number[];
    ri_probability_next_24h: number;
    track_displacement_east_north_km: [number, number][];
  };
  disclaimer: string;
}

export type InferenceErrorCode =
  | "cancelled"
  | "timeout"
  | "unsupported_sample"
  | "service_unavailable"
  | "invalid_response";

export class InferenceClientError extends Error {
  public readonly code: InferenceErrorCode;
  constructor(code: InferenceErrorCode, message: string) {
    super(message);
    this.name = "InferenceClientError";
    this.code = code;
  }
}

const DEFAULT_LOCAL_URL = "http://localhost:8000";
const DEFAULT_GRADIO_TIMEOUT_MS = 60000;
const DEFAULT_FASTAPI_TIMEOUT_MS = 15000;

function isLocalHostname(): boolean {
  if (typeof window === "undefined") return false;
  const host = window.location.hostname;
  return host === "localhost" || host === "127.0.0.1";
}

/**
 * Resolves public, non-secret inference backend configuration.
 */
export function getInferenceConfig(): InferenceConfig {
  const explicitMode = process.env.NEXT_PUBLIC_INFERENCE_MODE as
    | InferenceBackendMode
    | undefined;
  const hfSpace =
    (typeof window !== "undefined" && (window as any).__TC_HF_SPACE) ||
    process.env.NEXT_PUBLIC_HF_SPACE ||
    "";
  const hfApiName = process.env.NEXT_PUBLIC_HF_API_NAME || "/predict_sample";
  const fastapiEnv =
    (typeof window !== "undefined" && (window as any).__TC_INFERENCE_URL) ||
    process.env.NEXT_PUBLIC_INFERENCE_ENDPOINT ||
    "";
  const envTimeout = Number(process.env.NEXT_PUBLIC_INFERENCE_TIMEOUT_MS || "0");

  if (explicitMode === "disabled") {
    return {
      mode: "disabled",
      endpointLabel: "Static Archive Only (Serverless)",
      hfApiName,
      timeoutMs: DEFAULT_FASTAPI_TIMEOUT_MS,
    };
  }

  if (explicitMode === "gradio" || (!explicitMode && hfSpace)) {
    return {
      mode: "gradio",
      endpointLabel: `Hugging Face Space (${hfSpace})`,
      hfSpace,
      hfApiName,
      timeoutMs: envTimeout > 0 ? envTimeout : DEFAULT_GRADIO_TIMEOUT_MS,
    };
  }

  if (explicitMode === "fastapi" || fastapiEnv || isLocalHostname()) {
    const url = (fastapiEnv || DEFAULT_LOCAL_URL).replace(/\/$/, "");
    return {
      mode: "fastapi",
      endpointLabel: url,
      fastapiUrl: url,
      hfApiName,
      timeoutMs: envTimeout > 0 ? envTimeout : DEFAULT_FASTAPI_TIMEOUT_MS,
    };
  }

  return {
    mode: "disabled",
    endpointLabel: "Remote Inference Not Configured",
    hfApiName,
    timeoutMs: DEFAULT_GRADIO_TIMEOUT_MS,
  };
}

/**
 * Loads the static manifest of the 25 prepared compute-ready validation fixtures.
 */
export async function fetchSupportedComputeSamples(): Promise<SupportedSamplesCatalog | null> {
  try {
    const res = await fetch("/data/v1/inference_supported_samples.json", {
      cache: "force-cache",
    });
    if (!res.ok) return null;
    return (await res.json()) as SupportedSamplesCatalog;
  } catch {
    return null;
  }
}

/**
 * Checks backend availability without blocking page render.
 */
export async function checkBackendHealth(
  overrideConfig?: InferenceConfig
): Promise<InferenceBackendHealth> {
  const cfg = overrideConfig || getInferenceConfig();

  if (cfg.mode === "disabled") {
    return {
      status: "disabled",
      mode: "disabled",
      endpointLabel: cfg.endpointLabel,
      note: "Server-side compute is currently disabled; all 1,815 verified historical forecasts remain replayable.",
    };
  }

  if (cfg.mode === "gradio") {
    if (!cfg.hfSpace) {
      return {
        status: "disabled",
        mode: "disabled",
        endpointLabel: "Hugging Face Space not configured",
      };
    }
    return {
      status: "ready_on_demand",
      mode: "gradio",
      service: "huggingface-gradio-space",
      model_id: "S24_Ep10",
      endpointLabel: cfg.endpointLabel,
      note: "Public Hugging Face Space (cold starts or ZeroGPU queues may take 15–60s).",
    };
  }

  // FastAPI health probe
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 2500);
  try {
    const res = await fetch(`${cfg.fastapiUrl}/health`, {
      method: "GET",
      signal: controller.signal,
      headers: { Accept: "application/json" },
    });
    clearTimeout(timeoutId);

    if (res.ok) {
      const data = await res.json();
      return {
        status: data.status === "healthy" ? "healthy" : "initializing",
        mode: "fastapi",
        service: data.service,
        model_id: data.model_id,
        version: data.version,
        device: data.device,
        supported_samples_count: data.supported_samples_count,
        endpointLabel: cfg.endpointLabel,
      };
    }
    return {
      status: "offline",
      mode: "fastapi",
      endpointLabel: cfg.endpointLabel,
      note: "Local inference server returned non-200 status.",
    };
  } catch {
    clearTimeout(timeoutId);
    return {
      status: "offline",
      mode: "fastapi",
      endpointLabel: cfg.endpointLabel,
      note: "Inference server unreachable. Start local FastAPI service or configure a Hugging Face Space.",
    };
  }
}

/**
 * Pure tangent-plane inverse matching src/data/dataset.py::displacement_to_geodetic
 * so freshly computed displacements update map forecast centers accurately.
 */
export function displacementToGeodetic(
  lat0: number,
  lon0: number,
  dxKm: number,
  dyKm: number
): { lat: number; lon: number } {
  const R_EARTH = 6371.0;
  const dLatDeg = (dyKm / R_EARTH) * (180.0 / Math.PI);
  const lat1 = lat0 + dLatDeg;
  const cosLat = Math.max(1e-4, Math.cos((lat0 * Math.PI) / 180.0));
  const dLonDeg = (dxKm / (R_EARTH * cosLat)) * (180.0 / Math.PI);
  const lonRaw = (((lon0 + dLonDeg) % 360.0) + 360.0) % 360.0;
  const lonStd = lonRaw > 180.0 ? lonRaw - 360.0 : lonRaw;
  return {
    lat: Number(lat1.toFixed(4)),
    lon: Number(lonStd.toFixed(4)),
  };
}

function validatePredictionPayload(payload: any): ComputedForecastResponse {
  if (
    !payload ||
    typeof payload !== "object" ||
    !payload.current_estimates ||
    !payload.forecast ||
    !payload.model_metadata ||
    typeof payload.current_estimates.wind_kt !== "number"
  ) {
    throw new InferenceClientError(
      "invalid_response",
      "Inference backend returned a malformed prediction payload."
    );
  }
  return payload as ComputedForecastResponse;
}

/**
 * Executes a real PyTorch forward pass on a supported validation fixture.
 * Supports caller cancellation via AbortSignal and bounded timeouts.
 */
export async function requestModelComputation(
  sampleId: string,
  options: {
    modelId?: string;
    signal?: AbortSignal;
    timeoutMs?: number;
    config?: InferenceConfig;
    onStageChange?: (stage: string) => void;
  } = {}
): Promise<ComputedForecastResponse> {
  const cfg = options.config || getInferenceConfig();
  const modelId = options.modelId || "S24_Ep10";
  const timeoutMs = options.timeoutMs || cfg.timeoutMs;

  if (cfg.mode === "disabled") {
    throw new InferenceClientError(
      "service_unavailable",
      "Server-side model computation is not enabled in this static environment. Use Replay Historical Forecast."
    );
  }

  if (options.signal?.aborted) {
    throw new InferenceClientError("cancelled", "Forecast computation was cancelled.");
  }

  // Combine external abort signal with bounded timeout
  const controller = new AbortController();
  let timedOut = false;
  const onExternalAbort = () => controller.abort();
  options.signal?.addEventListener("abort", onExternalAbort, { once: true });
  const timeoutHandle = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);

  const cleanup = () => {
    clearTimeout(timeoutHandle);
    options.signal?.removeEventListener("abort", onExternalAbort);
  };

  try {
    if (cfg.mode === "gradio") {
      if (!cfg.hfSpace) {
        throw new InferenceClientError(
          "service_unavailable",
          "Hugging Face Space identifier is not configured."
        );
      }

      options.onStageChange?.("Connecting to Hugging Face Space (handling cold start/queue)...");
      const { Client } = await import("@gradio/client");

      const raceWithAbort = <T,>(promise: Promise<T>): Promise<T> =>
        new Promise<T>((resolve, reject) => {
          if (controller.signal.aborted) {
            reject(
              new InferenceClientError(
                timedOut ? "timeout" : "cancelled",
                timedOut
                  ? `Request timed out after ${Math.round(timeoutMs / 1000)}s while waiting for Hugging Face Space.`
                  : "Forecast computation cancelled by user."
              )
            );
            return;
          }
          const abortHandler = () => {
            reject(
              new InferenceClientError(
                timedOut ? "timeout" : "cancelled",
                timedOut
                  ? `Request timed out after ${Math.round(timeoutMs / 1000)}s while waiting for Hugging Face Space.`
                  : "Forecast computation cancelled by user."
              )
            );
          };
          controller.signal.addEventListener("abort", abortHandler, { once: true });
          promise.then(
            (val) => {
              controller.signal.removeEventListener("abort", abortHandler);
              resolve(val);
            },
            (err) => {
              controller.signal.removeEventListener("abort", abortHandler);
              reject(err);
            }
          );
        });

      const app = await raceWithAbort(Client.connect(cfg.hfSpace));
      options.onStageChange?.("Queued on Hugging Face Space — executing PyTorch forward pass...");
      const result: any = await raceWithAbort(
        app.predict(cfg.hfApiName, {
          sample_id: sampleId,
          model_id: modelId,
        })
      );
      cleanup();

      const data = Array.isArray(result?.data) ? result.data[0] : result?.data;
      return validatePredictionPayload(data);
    }

    // FastAPI mode
    options.onStageChange?.("Dispatching PyTorch forward pass to inference server...");
    const res = await fetch(`${cfg.fastapiUrl}/predict`, {
      method: "POST",
      signal: controller.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_id: sampleId, model_id: modelId }),
    });
    cleanup();

    if (res.status === 404) {
      throw new InferenceClientError(
        "unsupported_sample",
        `Sample '${sampleId}' does not have a prepared server-side input fixture.`
      );
    }
    if (!res.ok) {
      const errorText = await res.text().catch(() => "");
      throw new InferenceClientError(
        "service_unavailable",
        `Inference server returned HTTP ${res.status}${errorText ? `: ${errorText}` : ""}`
      );
    }

    const json = await res.json();
    return validatePredictionPayload(json);
  } catch (err: any) {
    cleanup();
    if (err instanceof InferenceClientError) {
      throw err;
    }
    if (err?.name === "AbortError" || controller.signal.aborted) {
      if (timedOut) {
        throw new InferenceClientError(
          "timeout",
          `Inference request timed out after ${Math.round(timeoutMs / 1000)}s. You may retry or use Replay Historical Forecast.`
        );
      }
      throw new InferenceClientError("cancelled", "Forecast computation cancelled.");
    }
    throw new InferenceClientError(
      "service_unavailable",
      err?.message || "Inference backend is currently unreachable."
    );
  }
}
