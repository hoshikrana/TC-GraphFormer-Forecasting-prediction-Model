/**
 * Client-Side Inference Provider for TC-GraphFormer (Phase 3).
 * Interacts with local FastAPI inference service or Hugging Face Space.
 * Provides resilient fallback to verified saved historical forecasts when
 * the remote backend is offline or asleep.
 */

export interface InferenceBackendHealth {
  status: "healthy" | "initializing" | "offline";
  service?: string;
  model_id?: string;
  version?: string;
  device?: string;
  supported_samples_count?: number;
  url: string;
}

export interface LiveInferenceResponse {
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

const DEFAULT_LOCAL_URL = "http://localhost:8000";

export function getInferenceEndpoint(): string {
  if (typeof window !== "undefined" && (window as any).__TC_INFERENCE_URL) {
    return (window as any).__TC_INFERENCE_URL;
  }
  return process.env.NEXT_PUBLIC_INFERENCE_ENDPOINT || DEFAULT_LOCAL_URL;
}

/**
 * Checks whether the backend inference service is reachable and healthy.
 */
export async function checkBackendHealth(endpoint?: string): Promise<InferenceBackendHealth> {
  const url = endpoint || getInferenceEndpoint();
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 2500);

  try {
    const res = await fetch(`${url}/health`, {
      method: "GET",
      signal: controller.signal,
      headers: { "Content-Type": "application/json" },
    });
    clearTimeout(timeoutId);

    if (res.ok) {
      const data = await res.json();
      return {
        status: data.status === "healthy" ? "healthy" : "initializing",
        service: data.service,
        model_id: data.model_id,
        version: data.version,
        device: data.device,
        supported_samples_count: data.supported_samples_count,
        url,
      };
    }
    return { status: "offline", url };
  } catch {
    clearTimeout(timeoutId);
    return { status: "offline", url };
  }
}

/**
 * Requests a live forward-pass prediction from the backend inference service.
 */
export async function requestLiveInference(
  sampleId: string,
  modelId: string = "S24_Ep10",
  endpoint?: string
): Promise<LiveInferenceResponse> {
  const url = endpoint || getInferenceEndpoint();
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 10000);

  try {
    const res = await fetch(`${url}/predict`, {
      method: "POST",
      signal: controller.signal,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sample_id: sampleId, model_id: modelId }),
    });
    clearTimeout(timeoutId);

    if (!res.ok) {
      const errorText = await res.text();
      throw new Error(`Inference service error (${res.status}): ${errorText}`);
    }

    return await res.json();
  } catch (err: any) {
    clearTimeout(timeoutId);
    if (err.name === "AbortError") {
      throw new Error("Inference request timed out after 10 seconds.");
    }
    throw err;
  }
}

