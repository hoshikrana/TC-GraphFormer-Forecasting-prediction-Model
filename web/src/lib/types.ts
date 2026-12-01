export interface CenterCoord {
  lat: number | null;
  lon: number | null;
}

export interface Bounds {
  min_lat: number | null;
  max_lat: number | null;
  min_lon: number | null;
  max_lon: number | null;
}

export interface StormSummary {
  storm_id: string;
  storm_name: string | null;
  season: number;
  basin: string;
  overpass_count: number;
  date_start_utc: string;
  date_end_utc: string;
  peak_vmax_kt: number | null;
  min_pmin_hpa: number | null;
  bounds: Bounds;
  storm_data_url: string;
}

export interface CatalogData {
  schema_version: string;
  partition: string;
  primary_model: string;
  model_metadata: {
    checkpoint_path: string;
    sha256: string | null;
    npz_path: string;
    description: string;
  };
  total_supported_storms: number;
  total_observations: number;
  storms: StormSummary[];
}

export interface SampleTimelineItem {
  sample_id: string;
  timestamp_utc: string;
  timestamp_epoch: number;
  lat: number | null;
  lon: number | null;
  vmax_kt: number | null;
  pmin_hpa: number | null;
  stage_raw: string | null;
  available_modalities: string[];
  forecast_json: string;
}

export interface StormDetail {
  schema_version: string;
  storm_id: string;
  storm_name: string | null;
  season: number;
  basin: string;
  observation_count: number;
  date_start_utc: string;
  date_end_utc: string;
  peak_vmax_kt: number | null;
  min_pmin_hpa: number | null;
  geographic_bounds: Bounds;
  samples_timeline: SampleTimelineItem[];
  trajectory_geojson: {
    type: string;
    features: any[];
  };
}

export interface HistoryObservation {
  sample_id: string;
  observation_id: string;
  timestamp_utc: string;
  timestamp_epoch: number;
  dt_hours: number;
  lat: number | null;
  lon: number | null;
  vmax_kt: number | null;
  pmin_hpa: number | null;
  stage_raw: string | null;
  available_modalities: string[];
  instrument?: string;
  platform?: string;
}

export interface ForecastCenter {
  horizon_hours: number;
  lat: number | null;
  lon: number | null;
  dx_east_km: number | null;
  dy_north_km: number | null;
}

export interface ForecastRecord {
  schema_version: string;
  sample_id: string;
  storm_id: string;
  storm_name: string | null;
  basin: string;
  season: number;
  issue_time_utc: string;
  timestamp_epoch: number;
  partition: string;
  prediction_source: string;
  checkpoint_sha256: string | null;
  model_input_schema: string;
  source_files: string[];
  instrument?: string;
  platform?: string;
  issue_center: CenterCoord;
  history: HistoryObservation[];
  current_estimates: {
    wind_kt: number | null;
    pressure_hpa: number | null;
    stage_class: number;
    stage_label: string;
    stage_name: string;
    stage_probabilities: number[];
  };
  forecast: {
    horizons_hours: number[];
    intensity_change_kt: (number | null)[];
    forecast_intensity_kt: (number | null)[];
    track_displacement_east_north_km: ([number | null, number | null])[];
    forecast_centers: ForecastCenter[];
    ri_probability_next_24h: number | null;
  };
  observed_outcomes: {
    available: boolean;
    current_wind_kt: number | null;
    current_pressure_hpa: number | null;
    current_stage_raw: string | null;
    current_stage_class: number | null;
    current_stage_label: string | null;
    intensity_change_kt: (number | null)[];
    future_intensity_kt: (number | null)[];
    track_displacement_east_north_km: ([number | null, number | null])[];
    observed_centers: ForecastCenter[];
    track_error_model_km?: (number | null)[];
    track_error_causal_velocity_km?: (number | null)[];
    ri_observed_next_24h: number | null;
  };
  validity: {
    wind: boolean;
    pressure: boolean;
    stage: boolean;
    ri: boolean;
    delta_v_horizons: boolean[];
    track_horizons: boolean[];
  };
  sensor_availability: {
    modalities: string[];
    has_ir: boolean;
    has_pmw: boolean;
    has_gprof: boolean;
    has_radar: boolean;
    has_causal_env: boolean;
  };
  geojson: {
    type: string;
    features: any[];
  };
  provenance: {
    exporter_version: string;
    canonical_metrics_source: string;
    prediction_npz: string;
  };
}

export interface ResearchMetricsData {
  schema_version: string;
  title: string;
  provenance_statement: string;
  splits: {
    VAL: { storms: number; observations: number; purpose: string };
    FINAL_TEST: { storms: number; observations: number; purpose: string };
  };
  task_definitions: {
    Task_A: string;
    Task_B: string;
  };
  validation_benchmarks_table: any[];
  held_out_test_benchmarks_table: any[];
  generalization_gap_table: any[];
  paired_bootstrap_significance_test: any;
  scientific_takeaways: Record<string, string>;
}

