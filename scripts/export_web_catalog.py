#!/usr/bin/env python3
"""
TC-GraphFormer Web Data Exporter (Phase 1)
Exports verified historical storm and forecast datasets from canonical research artifacts
into standardized, lightweight JSON/GeoJSON assets for the public web application.

Strict Guardrails:
- Partition restricted to VAL (development split). Rejects TEST / FINAL_TEST.
- Real observed best-track coordinates from NOAA TC-PRIMED sample index.
- Tangent-plane displacement inverse conversion validated against geodetic truth.
- Separate forecast vs observed outcome fields (no data leakage).
- Strict JSON standards: no NaN / Infinity values (mapped to null).
- Computes SHA-256 provenance manifest for all generated assets.
"""

import os
import sys
import math
import json
import hashlib
import argparse
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

# Root directory setup
REPO_ROOT = Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

from src.data.dataset import displacement_to_geodetic

EXPORTER_VERSION = "1.0.0"

CHECKPOINT_PROVENANCE = {
    "S24_Ep10": {
        "checkpoint_path": "checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt",
        "sha256": "352c2dbcfd46d46653904900f9f527547e09769ca165739071ebee41e62da836",
        "npz_path": "reports/canonical/s24_ep10_val_predictions.npz",
        "description": "Primary single-model service candidate (S24 Seed 42, Epoch 10, VAL loss 15.9896)",
    },
    "S24_Ep7": {
        "checkpoint_path": "checkpoints/tcprimed_100gb_exp_s24/best_mt_rel_err_checkpoint.pt",
        "sha256": "5de2bf460f1e1874a160afbd73c5721ba4bd97495b44bf352a47989af93cbe86",
        "npz_path": "reports/canonical/s24_ep7_val_predictions.npz",
        "description": "Composite relative error champion (S24 Seed 42, Epoch 7, VAL loss 16.1483)",
    },
    "S24_3Seed_Ensemble": {
        "checkpoint_path": "checkpoints/tcprimed_100gb_exp_s24/* (3 seeds)",
        "sha256": None,
        "npz_path": "reports/canonical/ensemble_s24_3seeds_val_predictions.npz",
        "description": "3-Seed Ensemble (Seed 42 Ep10, Seed 43 Ep6, Seed 44 Ep12, VAL loss 15.2303)",
    },
}

STAGE_INT_TO_LABEL = {
    0: "TD",        # Tropical / Subtropical / Monsoon Depression
    1: "TS",        # Tropical / Subtropical Storm
    2: "HU/TY",     # Hurricane / Typhoon
    3: "EX",        # Extratropical Cyclone
    4: "DB/LO/WV",  # Disturbance / Low / Wave
}

STAGE_INT_TO_FULL_NAME = {
    0: "Tropical Depression (TD/SD/MD)",
    1: "Tropical Storm (TS/SS)",
    2: "Hurricane / Typhoon (HU/TY)",
    3: "Extratropical Cyclone (EX)",
    4: "Disturbance / Remnant Low (DB/LO/WV)",
}


def sanitize_float(val: Any, decimals: int = 4) -> Optional[float]:
    """Sanitize float for strict JSON compliance (no NaN/Inf)."""
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, decimals)
    except (TypeError, ValueError):
        return None


def to_standard_lon(lon: float) -> float:
    """Normalize longitude from [0, 360] to standard [-180, 180] degrees."""
    lon_norm = ((float(lon) + 180.0) % 360.0) - 180.0
    if lon_norm == -180.0 and float(lon) > 0:
        return 180.0
    return round(lon_norm, 6)


def build_antimeridian_safe_geometry(coords: List[List[float]]) -> Dict[str, Any]:
    """
    Build a GeoJSON LineString or MultiLineString that splits cleanly across the
    antimeridian (+/-180 deg) whenever consecutive points jump by >180 deg longitude.
    """
    if len(coords) < 2:
        return {"type": "LineString", "coordinates": coords}

    segments: List[List[List[float]]] = [[coords[0]]]
    for i in range(1, len(coords)):
        lon1, lat1 = coords[i - 1]
        lon2, lat2 = coords[i]
        dlon = lon2 - lon1
        if abs(dlon) > 180.0:
            # Interpolate latitude at +/-180 deg boundary
            if lon1 > 0 and lon2 < 0:
                # Crossing eastward: +180 -> -180
                dist1 = 180.0 - lon1
                dist2 = lon2 + 180.0
                t = dist1 / (dist1 + dist2) if (dist1 + dist2) > 0 else 0.5
                lat_mid = round(lat1 + t * (lat2 - lat1), 4)
                segments[-1].append([180.0, lat_mid])
                segments.append([[-180.0, lat_mid], [lon2, lat2]])
            else:
                # Crossing westward: -180 -> +180
                dist1 = lon1 + 180.0
                dist2 = 180.0 - lon2
                t = dist1 / (dist1 + dist2) if (dist1 + dist2) > 0 else 0.5
                lat_mid = round(lat1 + t * (lat2 - lat1), 4)
                segments[-1].append([-180.0, lat_mid])
                segments.append([[180.0, lat_mid], [lon2, lat2]])
        else:
            segments[-1].append([lon2, lat2])

    if len(segments) == 1:
        return {"type": "LineString", "coordinates": segments[0]}
    return {"type": "MultiLineString", "coordinates": segments}


def compute_sha256(filepath: Path) -> str:
    """Compute SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


class WebDataExporter:
    """Exports validated historical cyclone data into web JSON/GeoJSON schema."""

    def __init__(
        self,
        partition: str = "VAL",
        model_name: str = "S24_Ep10",
        output_dir: Path = REPO_ROOT / "web/public/data/v1",
        sample_index_path: Path = REPO_ROOT / "reports/pipeline_100gb/sample_index.csv",
        per_storm_path: Path = REPO_ROOT / "reports/final/per_storm_val_s24_ep10.csv",
    ):
        if partition != "VAL":
            raise ValueError(
                f"Strict Guardrail: Web case export partition must be 'VAL', got '{partition}'. "
                "TEST and FINAL_TEST must never be used for demo case export."
            )
        if model_name not in CHECKPOINT_PROVENANCE:
            raise ValueError(
                f"Unknown model '{model_name}'. Choose from: {list(CHECKPOINT_PROVENANCE.keys())}"
            )

        self.partition = partition
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.sample_index_path = Path(sample_index_path)
        self.per_storm_path = Path(per_storm_path)

        self.model_info = CHECKPOINT_PROVENANCE[model_name]
        self.npz_path = REPO_ROOT / self.model_info["npz_path"]

        self._load_sources()

    def _load_sources(self):
        print(f"[EXPORTER] Loading sample index from {self.sample_index_path}...")
        self.df_all = pd.read_csv(self.sample_index_path)
        self.val_df = self.df_all[self.df_all["partition"] == self.partition].copy()
        print(f"[EXPORTER] Loaded {len(self.val_df)} observations for partition {self.partition}.")

        # Create quick sample_id -> row lookup dict
        self.sample_dict = self.val_df.set_index("sample_id").to_dict(orient="index")

        # Load per-storm summary stats
        print(f"[EXPORTER] Loading per-storm metadata from {self.per_storm_path}...")
        self.df_per_storm = pd.read_csv(self.per_storm_path)
        self.storm_names = dict(zip(self.df_per_storm["Storm ID"], self.df_per_storm["Name"]))
        # Authoritative IBTrACS / ATCF / JTWC / NHC storm display names
        self.storm_names.update({
            "AL122008": "Laura",
            "AL131998": "Mitch",
            "AL142012": "Nadine",
            "EP031999": "Three-E",
            "IO042021": "04B",
            "SH072000": "Jo",
            "WP072021": "07W (Emong)",
            "WP102018": "Maria",
            "WP191999": "Virgil",
            "WP262003": "Lupit",
        })

        # Load canonical predictions NPZ
        print(f"[EXPORTER] Loading predictions NPZ from {self.npz_path}...")
        self.npz_data = np.load(self.npz_path, allow_pickle=True)
        self.npz_sample_ids = self.npz_data["sample_ids"]

        # Validate alignment
        npz_set = set(self.npz_sample_ids)
        csv_set = set(self.val_df["sample_id"])
        if npz_set != csv_set:
            diff = npz_set.symmetric_difference(csv_set)
            raise ValueError(
                f"Mismatch between NPZ samples ({len(npz_set)}) and CSV samples ({len(csv_set)}). "
                f"Diff size: {len(diff)}"
            )
        print(f"[EXPORTER] Perfect 1:1 sample alignment verified ({len(npz_set)} samples).")

        # Build index mapping for NPZ arrays: sample_id -> int position in NPZ
        self.sample_to_npz_idx = {sid: i for i, sid in enumerate(self.npz_sample_ids)}

        # Build chronological storm observation index
        self.storm_observations: Dict[str, List[Dict[str, Any]]] = {}
        for storm_id, grp in self.val_df.groupby("storm_id"):
            sorted_grp = grp.sort_values("timestamp_epoch")
            self.storm_observations[storm_id] = sorted_grp.to_dict(orient="records")

    def _build_history_for_sample(
        self, storm_id: str, anchor_epoch: int, max_history_len: int = 4, max_hours: float = 72.0
    ) -> List[Dict[str, Any]]:
        """Extract up to max_history_len past observations within lookback window."""
        storm_obs = self.storm_observations[storm_id]
        anchor_idx = None
        for i, obs in enumerate(storm_obs):
            if obs["timestamp_epoch"] == anchor_epoch:
                anchor_idx = i
                break

        if anchor_idx is None:
            return []

        seq = []
        for j in range(anchor_idx, -1, -1):
            obs = storm_obs[j]
            dt_hours = (anchor_epoch - obs["timestamp_epoch"]) / 3600.0
            if dt_hours <= max_hours and len(seq) < max_history_len:
                lat0 = sanitize_float(obs["storm_latitude"])
                lon0_std = to_standard_lon(obs["storm_longitude"]) if obs["storm_longitude"] is not None else None

                # Modalities list
                modalities = []
                if obs.get("has_ir"):
                    modalities.append("IR")
                if obs.get("has_pmw"):
                    modalities.append("PMW")
                if obs.get("has_gprof"):
                    modalities.append("GPROF")
                if obs.get("has_radar"):
                    modalities.append("Radar")
                if obs.get("has_causal_env"):
                    modalities.append("ERA5")

                seq.append({
                    "sample_id": obs["sample_id"],
                    "observation_id": obs["observation_id"],
                    "timestamp_utc": obs["timestamp_utc"],
                    "timestamp_epoch": int(obs["timestamp_epoch"]),
                    "dt_hours": round(-dt_hours, 2),
                    "lat": lat0,
                    "lon": lon0_std,
                    "vmax_kt": sanitize_float(obs.get("intensity_vmax_kt"), 1),
                    "pmin_hpa": sanitize_float(obs.get("central_min_pressure_hpa"), 1),
                    "stage_raw": obs.get("development_stage_raw"),
                    "available_modalities": modalities,
                    "instrument": obs.get("instrument"),
                    "platform": obs.get("platform"),
                })
            else:
                break

        seq.reverse()
        return seq

    def export_sample(self, sample_id: str) -> Dict[str, Any]:
        """Export a single verified forecast record complying with the Prompt 01 schema."""
        row = self.sample_dict[sample_id]
        idx = self.sample_to_npz_idx[sample_id]

        storm_id = str(row["storm_id"])
        storm_name = self.storm_names.get(storm_id, None)
        basin = str(row["basin"])
        season = int(row["season"])
        issue_time_utc = str(row["timestamp_utc"])
        timestamp_epoch = int(row["timestamp_epoch"])

        raw_lat = sanitize_float(row["storm_latitude"], 4)
        raw_lon = row["storm_longitude"]
        has_center = raw_lat is not None and raw_lon is not None and not math.isnan(float(raw_lon))

        if has_center:
            issue_lat = raw_lat
            issue_lon_std = to_standard_lon(float(raw_lon))
            issue_center = {"lat": issue_lat, "lon": issue_lon_std}
        else:
            issue_lat = None
            issue_lon_std = None
            issue_center = {"lat": None, "lon": None}

        # History observations (up to 4, causal)
        history = self._build_history_for_sample(storm_id, timestamp_epoch)

        # NPZ predictions and masks
        v_pred = sanitize_float(self.npz_data["v_pred"][idx], 2)
        v_true = sanitize_float(self.npz_data["v_true"][idx], 2)
        v_mask = bool(self.npz_data["v_mask"][idx])

        p_pred = sanitize_float(self.npz_data["p_pred"][idx], 2)
        p_true = sanitize_float(self.npz_data["p_true"][idx], 2)
        p_mask = bool(self.npz_data["p_mask"][idx])

        s_pred_cls = int(self.npz_data["s_pred"][idx])
        s_true_cls = int(self.npz_data["s_true"][idx])
        s_prob = [sanitize_float(p, 4) for p in self.npz_data["s_prob"][idx]]
        s_mask = bool(self.npz_data["s_mask"][idx])

        dv_pred_arr = self.npz_data["dv_pred"][idx]
        dv_true_arr = self.npz_data["dv_true"][idx]
        dv_mask_arr = [bool(m) for m in self.npz_data["dv_mask"][idx]]

        ri_prob = sanitize_float(self.npz_data["ri_prob"][idx], 4)
        ri_true = sanitize_float(self.npz_data["ri_true"][idx], 1)
        ri_mask = bool(self.npz_data["ri_mask"][idx])

        tr_pred_arr = self.npz_data["tr_pred"][idx]    # (4, 2)
        tr_true_arr = self.npz_data["tr_true"][idx]    # (4, 2)
        tr_mask_arr = [bool(m) for m in self.npz_data["tr_mask"][idx]]
        track_err_nn_arr = [sanitize_float(e, 2) for e in self.npz_data["track_err_nn"][idx]]
        track_err_vel_arr = [sanitize_float(e, 2) for e in self.npz_data["track_err_vel"][idx]]

        horizons = [6, 12, 18, 24]

        # Forecast intensity & centers
        dv_pred_vals = [sanitize_float(dv_pred_arr[h_i], 2) for h_i in range(4)]
        future_v_pred_vals = []
        forecast_centers = []
        track_disp_pred = []

        for h_i, h in enumerate(horizons):
            dv_val = dv_pred_vals[h_i]
            if v_pred is not None and dv_val is not None:
                future_v_pred_vals.append(round(v_pred + dv_val, 2))
            else:
                future_v_pred_vals.append(None)

            dx = sanitize_float(tr_pred_arr[h_i, 0], 2)
            dy = sanitize_float(tr_pred_arr[h_i, 1], 2)
            track_disp_pred.append([dx, dy])

            if has_center and dx is not None and dy is not None:
                pred_lat, pred_lon_raw = displacement_to_geodetic(issue_lat, float(raw_lon), dx, dy)
                pred_lon_std = to_standard_lon(pred_lon_raw)
                forecast_centers.append({
                    "horizon_hours": h,
                    "lat": sanitize_float(pred_lat, 4),
                    "lon": pred_lon_std,
                    "dx_east_km": dx,
                    "dy_north_km": dy,
                })
            else:
                forecast_centers.append({
                    "horizon_hours": h,
                    "lat": None,
                    "lon": None,
                    "dx_east_km": dx,
                    "dy_north_km": dy,
                })

        # Observed outcomes (for reveal UX only)
        dv_true_vals = []
        future_v_true_vals = []
        observed_centers = []
        track_disp_true = []

        for h_i, h in enumerate(horizons):
            if dv_mask_arr[h_i]:
                dv_t = sanitize_float(dv_true_arr[h_i], 2)
                dv_true_vals.append(dv_t)
                if v_true is not None and dv_t is not None:
                    future_v_true_vals.append(round(v_true + dv_t, 2))
                else:
                    future_v_true_vals.append(None)
            else:
                dv_true_vals.append(None)
                future_v_true_vals.append(None)

            if tr_mask_arr[h_i]:
                dx_t = sanitize_float(tr_true_arr[h_i, 0], 2)
                dy_t = sanitize_float(tr_true_arr[h_i, 1], 2)
                track_disp_true.append([dx_t, dy_t])

                if has_center and dx_t is not None and dy_t is not None:
                    obs_lat, obs_lon_raw = displacement_to_geodetic(issue_lat, float(raw_lon), dx_t, dy_t)
                    obs_lon_std = to_standard_lon(obs_lon_raw)
                    observed_centers.append({
                        "horizon_hours": h,
                        "lat": sanitize_float(obs_lat, 4),
                        "lon": obs_lon_std,
                        "dx_east_km": dx_t,
                        "dy_north_km": dy_t,
                    })
                else:
                    observed_centers.append({
                        "horizon_hours": h,
                        "lat": None,
                        "lon": None,
                        "dx_east_km": dx_t,
                        "dy_north_km": dy_t,
                    })
            else:
                track_disp_true.append([None, None])
                observed_centers.append({
                    "horizon_hours": h,
                    "lat": None,
                    "lon": None,
                    "dx_east_km": None,
                    "dy_north_km": None,
                })

        # Modalities in anchor observation
        active_modalities = []
        if row.get("has_ir"):
            active_modalities.append("IR")
        if row.get("has_pmw"):
            active_modalities.append("PMW")
        if row.get("has_gprof"):
            active_modalities.append("GPROF")
        if row.get("has_radar"):
            active_modalities.append("Radar")
        if row.get("has_causal_env"):
            active_modalities.append("ERA5")

        # GeoJSON features for map
        geojson_features = []
        if has_center:
            # Issue Center Point
            geojson_features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [issue_lon_std, issue_lat]},
                "properties": {
                    "feature_type": "issue_center",
                    "sample_id": sample_id,
                    "storm_id": storm_id,
                    "timestamp_utc": issue_time_utc,
                    "estimated_vmax_kt": v_pred,
                    "observed_vmax_kt": v_true if v_mask else None,
                },
            })

            # Forecast Track Line
            fc_coords = [[issue_lon_std, issue_lat]]
            for fc in forecast_centers:
                if fc["lat"] is not None and fc["lon"] is not None:
                    fc_coords.append([fc["lon"], fc["lat"]])
            if len(fc_coords) > 1:
                geojson_features.append({
                    "type": "Feature",
                    "geometry": build_antimeridian_safe_geometry(fc_coords),
                    "properties": {
                        "feature_type": "forecast_track",
                        "model": self.model_name,
                        "horizons": horizons,
                    },
                })

            # Forecast Horizon Points
            for fc in forecast_centers:
                if fc["lat"] is not None and fc["lon"] is not None:
                    geojson_features.append({
                        "type": "Feature",
                        "geometry": {"type": "Point", "coordinates": [fc["lon"], fc["lat"]]},
                        "properties": {
                            "feature_type": "forecast_horizon_center",
                            "horizon_hours": fc["horizon_hours"],
                            "intensity_change_kt": dv_pred_vals[horizons.index(fc["horizon_hours"])],
                            "forecast_intensity_kt": future_v_pred_vals[horizons.index(fc["horizon_hours"])],
                            "dx_east_km": fc["dx_east_km"],
                            "dy_north_km": fc["dy_north_km"],
                        },
                    })

            # Observed Track Line (where valid)
            obs_coords = [[issue_lon_std, issue_lat]]
            for oc in observed_centers:
                if oc["lat"] is not None and oc["lon"] is not None:
                    obs_coords.append([oc["lon"], oc["lat"]])
            if len(obs_coords) > 1:
                geojson_features.append({
                    "type": "Feature",
                    "geometry": build_antimeridian_safe_geometry(obs_coords),
                    "properties": {
                        "feature_type": "observed_future_track",
                        "horizons": horizons,
                    },
                })

        record: Dict[str, Any] = {
            "schema_version": "1.0.0",
            "sample_id": sample_id,
            "storm_id": storm_id,
            "storm_name": storm_name,
            "basin": basin,
            "season": season,
            "issue_time_utc": issue_time_utc,
            "timestamp_epoch": timestamp_epoch,
            "partition": self.partition,
            "prediction_source": self.model_name,
            "checkpoint_sha256": self.model_info["sha256"],
            "model_input_schema": "v4_pmw_s3s6_recovered_cappi16_grid64",
            "source_files": [
                str(row.get("processed_container_path")),
                str(row.get("container_group_path")),
            ],
            "instrument": row.get("instrument"),
            "platform": row.get("platform"),
            "issue_center": issue_center,
            "history": history,
            "current_estimates": {
                "wind_kt": v_pred,
                "pressure_hpa": p_pred,
                "stage_class": s_pred_cls,
                "stage_label": STAGE_INT_TO_LABEL.get(s_pred_cls, "Unknown"),
                "stage_name": STAGE_INT_TO_FULL_NAME.get(s_pred_cls, "Unknown"),
                "stage_probabilities": s_prob,
            },
            "forecast": {
                "horizons_hours": horizons,
                "intensity_change_kt": dv_pred_vals,
                "forecast_intensity_kt": future_v_pred_vals,
                "track_displacement_east_north_km": track_disp_pred,
                "forecast_centers": forecast_centers,
                "ri_probability_next_24h": ri_prob,
            },
            "observed_outcomes": {
                "available": any(dv_mask_arr) or any(tr_mask_arr) or v_mask or p_mask,
                "current_wind_kt": v_true if v_mask else None,
                "current_pressure_hpa": p_true if p_mask else None,
                "current_stage_raw": row.get("development_stage_raw"),
                "current_stage_class": s_true_cls if s_mask else None,
                "current_stage_label": STAGE_INT_TO_LABEL.get(s_true_cls) if s_mask else None,
                "intensity_change_kt": dv_true_vals,
                "future_intensity_kt": future_v_true_vals,
                "track_displacement_east_north_km": track_disp_true,
                "observed_centers": observed_centers,
                "track_error_model_km": track_err_nn_arr,
                "track_error_causal_velocity_km": track_err_vel_arr,
                "ri_observed_next_24h": ri_true if ri_mask else None,
            },
            "validity": {
                "wind": v_mask,
                "pressure": p_mask,
                "stage": s_mask,
                "ri": ri_mask,
                "delta_v_horizons": dv_mask_arr,
                "track_horizons": tr_mask_arr,
            },
            "sensor_availability": {
                "modalities": active_modalities,
                "has_ir": bool(row.get("has_ir")),
                "has_pmw": bool(row.get("has_pmw")),
                "has_gprof": bool(row.get("has_gprof")),
                "has_radar": bool(row.get("has_radar")),
                "has_causal_env": bool(row.get("has_causal_env")),
            },
            "geojson": {
                "type": "FeatureCollection",
                "features": geojson_features,
            },
            "provenance": {
                "exporter_version": EXPORTER_VERSION,
                "canonical_metrics_source": "reports/canonical/val_table.csv",
                "prediction_npz": self.model_info["npz_path"],
            },
        }

        return record

    def export_storm(self, storm_id: str) -> Dict[str, Any]:
        """Export comprehensive metadata and full observed best-track trajectory for a storm."""
        obs_list = self.storm_observations[storm_id]
        storm_name = self.storm_names.get(storm_id, None)

        v_vals = [float(o["intensity_vmax_kt"]) for o in obs_list if pd.notnull(o.get("intensity_vmax_kt"))]
        p_vals = [float(o["central_min_pressure_hpa"]) for o in obs_list if pd.notnull(o.get("central_min_pressure_hpa"))]
        lats = [float(o["storm_latitude"]) for o in obs_list if pd.notnull(o.get("storm_latitude"))]
        lons_std = [to_standard_lon(float(o["storm_longitude"])) for o in obs_list if pd.notnull(o.get("storm_longitude"))]

        peak_vmax = max(v_vals) if v_vals else None
        min_pmin = min(p_vals) if p_vals else None

        bounds = {
            "min_lat": min(lats) if lats else None,
            "max_lat": max(lats) if lats else None,
            "min_lon": min(lons_std) if lons_std else None,
            "max_lon": max(lons_std) if lons_std else None,
        }

        # Build trajectory GeoJSON
        line_coords = []
        point_features = []

        timeline_samples = []

        for obs in obs_list:
            sid = obs["sample_id"]
            epoch = int(obs["timestamp_epoch"])
            time_utc = str(obs["timestamp_utc"])
            lat = sanitize_float(obs.get("storm_latitude"), 4)
            lon = obs.get("storm_longitude")
            lon_std = to_standard_lon(float(lon)) if lon is not None and not math.isnan(float(lon)) else None

            vmax = sanitize_float(obs.get("intensity_vmax_kt"), 1)
            pmin = sanitize_float(obs.get("central_min_pressure_hpa"), 1)
            stage_raw = obs.get("development_stage_raw")
            stage_int = STAGE_INT_TO_LABEL.get(obs.get("stage_int"), stage_raw)

            modalities = []
            if obs.get("has_ir"):
                modalities.append("IR")
            if obs.get("has_pmw"):
                modalities.append("PMW")
            if obs.get("has_gprof"):
                modalities.append("GPROF")
            if obs.get("has_radar"):
                modalities.append("Radar")
            if obs.get("has_causal_env"):
                modalities.append("ERA5")

            timeline_samples.append({
                "sample_id": sid,
                "timestamp_utc": time_utc,
                "timestamp_epoch": epoch,
                "lat": lat,
                "lon": lon_std,
                "vmax_kt": vmax,
                "pmin_hpa": pmin,
                "stage_raw": stage_raw,
                "available_modalities": modalities,
                "forecast_json": f"forecasts/{storm_id}/{sid}.json",
            })

            if lat is not None and lon_std is not None:
                line_coords.append([lon_std, lat])
                point_features.append({
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [lon_std, lat]},
                    "properties": {
                        "sample_id": sid,
                        "storm_id": storm_id,
                        "timestamp_utc": time_utc,
                        "vmax_kt": vmax,
                        "pmin_hpa": pmin,
                        "stage_raw": stage_raw,
                        "available_modalities": modalities,
                        "forecast_json": f"forecasts/{storm_id}/{sid}.json",
                    },
                })

        trajectory_features = []
        if len(line_coords) > 1:
            trajectory_features.append({
                "type": "Feature",
                "geometry": build_antimeridian_safe_geometry(line_coords),
                "properties": {
                    "storm_id": storm_id,
                    "storm_name": storm_name,
                    "observation_count": len(line_coords),
                },
            })
        trajectory_features.extend(point_features)

        storm_record: Dict[str, Any] = {
            "schema_version": "1.0.0",
            "storm_id": storm_id,
            "storm_name": storm_name,
            "season": int(obs_list[0]["season"]),
            "basin": str(obs_list[0]["basin"]),
            "observation_count": len(obs_list),
            "date_start_utc": obs_list[0]["timestamp_utc"],
            "date_end_utc": obs_list[-1]["timestamp_utc"],
            "peak_vmax_kt": peak_vmax,
            "min_pmin_hpa": min_pmin,
            "geographic_bounds": bounds,
            "samples_timeline": timeline_samples,
            "trajectory_geojson": {
                "type": "FeatureCollection",
                "features": trajectory_features,
            },
        }

        return storm_record

    def export_catalog(self, storm_ids: List[str]) -> Dict[str, Any]:
        """Export master catalog of supported storms and validation statistics."""
        storm_summaries = []

        for sid in storm_ids:
            obs = self.storm_observations[sid]
            name = self.storm_names.get(sid, None)
            v_vals = [float(o["intensity_vmax_kt"]) for o in obs if pd.notnull(o.get("intensity_vmax_kt"))]
            p_vals = [float(o["central_min_pressure_hpa"]) for o in obs if pd.notnull(o.get("central_min_pressure_hpa"))]
            lats = [float(o["storm_latitude"]) for o in obs if pd.notnull(o.get("storm_latitude"))]
            lons_std = [to_standard_lon(float(o["storm_longitude"])) for o in obs if pd.notnull(o.get("storm_longitude"))]

            storm_summaries.append({
                "storm_id": sid,
                "storm_name": name,
                "season": int(obs[0]["season"]),
                "basin": str(obs[0]["basin"]),
                "overpass_count": len(obs),
                "date_start_utc": obs[0]["timestamp_utc"],
                "date_end_utc": obs[-1]["timestamp_utc"],
                "peak_vmax_kt": max(v_vals) if v_vals else None,
                "min_pmin_hpa": min(p_vals) if p_vals else None,
                "bounds": {
                    "min_lat": min(lats) if lats else None,
                    "max_lat": max(lats) if lats else None,
                    "min_lon": min(lons_std) if lons_std else None,
                    "max_lon": max(lons_std) if lons_std else None,
                },
                "storm_data_url": f"storms/{sid}.json",
            })

        catalog = {
            "schema_version": "1.0.0",
            "partition": self.partition,
            "primary_model": self.model_name,
            "model_metadata": self.model_info,
            "total_supported_storms": len(storm_summaries),
            "total_observations": sum(s["overpass_count"] for s in storm_summaries),
            "storms": storm_summaries,
            "provenance": {
                "exporter_version": EXPORTER_VERSION,
                "source_pipeline": "reports/pipeline_100gb",
                "claims_audit": "reports/final/claims_audit.csv",
            },
        }

        return catalog

    def export_research_metrics(self) -> Dict[str, Any]:
        """Export read-only research metrics from frozen verified benchmarks."""
        # Load VAL comparison
        val_csv = REPO_ROOT / "reports/final/baseline_comparison.csv"
        df_val = pd.read_csv(val_csv)

        # Load TEST benchmark
        test_csv = REPO_ROOT / "reports/canonical_test/test_benchmark_table.csv"
        df_test = pd.read_csv(test_csv)

        # Load Generalization Gap table
        gap_csv = REPO_ROOT / "reports/final/generalization_gap_table.csv"
        df_gap = pd.read_csv(gap_csv) if gap_csv.exists() else None

        # Load Missing-Sensor Robustness table (VAL, seed-42 checkpoints)
        rob_csv = REPO_ROOT / "reports/final/missing_sensor_robustness.csv"
        df_rob = pd.read_csv(rob_csv) if rob_csv.exists() else None

        # Load TEST Bootstrap comparisons JSON
        boot_test_json = REPO_ROOT / "reports/canonical_test/test_bootstrap_comparisons.json"
        boot_test = json.loads(boot_test_json.read_text(encoding="utf-8")) if boot_test_json.exists() else {}

        research_metrics = {
            "schema_version": "1.0.0",
            "title": "TC-GraphFormer Research Benchmark Metrics & Scientific Claims Audit",
            "provenance_statement": (
                "All metrics are extracted from frozen, audited source tables. "
                "FINAL_TEST was evaluated once after model selection was frozen. "
                "No additional FINAL_TEST evaluation was performed during website development. "
                "Baselines are partitioned into Task A (estimation without lagged intensity) and "
                "Task B (operational nowcasting with prior best-track carryover)."
            ),
            "splits": {
                "TRAIN": {
                    "storms": 75,
                    "observations": 10545,
                    "season_range": "1997-2025",
                    "purpose": "Supervised training & MFM pretraining",
                },
                "VAL": {
                    "storms": 17,
                    "observations": 1815,
                    "season_range": "1998-2021",
                    "scored_counts": {"wind": 1815, "major": 245, "pressure": 1604, "stage": 1549, "dv24": 1576, "ri": 1576, "track_24h": 270},
                    "ri_positives": 92,
                    "ri_valid": 1576,
                    "ri_prevalence_pct": 5.84,
                    "ri_chance_pr_auc": 0.0584,
                    "purpose": "Model selection & hyperparameter validation",
                },
                "FINAL_TEST": {
                    "storms": 17,
                    "observations": 1429,
                    "season_range": "1998-2019",
                    "scored_counts": {"wind": 1429, "major": 164, "pressure": 1173, "stage": 1170, "dv24": 1227, "ri": 1227, "track_24h": 219},
                    "ri_positives": 87,
                    "ri_valid": 1227,
                    "ri_prevalence_pct": 7.09,
                    "ri_chance_pr_auc": 0.0709,
                    "purpose": "Strictly held-out out-of-sample generalization",
                },
            },
            "task_definitions": {
                "Task_A": "Intensity/Pressure Estimation (Without lagged intensity; uses satellite imagery + synoptic ERA5)",
                "Task_B": "Operational Nowcasting / Lagged Forecasting (Conditioned on prior best-track intensity & kinematics)",
            },
            "validation_benchmarks_table": df_val.replace({np.nan: None}).to_dict(orient="records"),
            "held_out_test_benchmarks_table": df_test.replace({np.nan: None}).to_dict(orient="records"),
            "generalization_gap_table": df_gap.replace({np.nan: None}).to_dict(orient="records") if df_gap is not None else [],
            "missing_sensor_robustness_table": df_rob.replace({np.nan: None}).to_dict(orient="records") if df_rob is not None else [],
            "paired_bootstrap_significance_test": boot_test,
            "scientific_takeaways": {
                "central_pressure": "TC-GraphFormer achieves statistically significant gains over CNNLSTM (delta -1.14 hPa) and ConvLSTM (delta -0.91 hPa) on FINAL_TEST (n=1,173).",
                "wind_mae": "TC-GraphFormer achieves statistically significant gains over ConvLSTM (delta -2.00 kt) on FINAL_TEST (n=1,429), while difference vs CNNLSTM (delta -0.76 kt) crosses zero.",
                "rapid_intensification": "On FINAL_TEST (n=1,227 valid RI obs, 87 positives, 7.09% prevalence, chance PR-AUC 0.0709), CNNLSTM (0.3698) and Tabular GBDT (0.3363) meet or exceed TC-GraphFormer (0.3222); difference is not statistically significant.",
                "track_displacement": "On FINAL_TEST (n=219), ConvLSTM achieves lowest +24h track error (184.29 km member-avg / 183.89 km vec-avg / 182.54 km geodesic; +9.77 km skill). TC-GraphFormer achieves 186.76 km member-avg / 186.54 km vec-avg / 185.19 km geodesic (+7.31 km / +7.52 km skill).",
                "ablation_findings": "Temporal transformer is the single critical architectural module (no_temporal degrades loss by +1.08 above 3-seed mean); graph and fusion modules operate within seed noise.",
                "missing_sensor_robustness": "On VAL (seed-42, n=1,815), TC-GraphFormer does NOT degrade less on all-wind MAE (+9.45 kt Drop All Satellite vs +9.02 kt CNNLSTM / +7.73 kt ConvLSTM; +11.95 kt Drop ENV Only), though major-hurricane MAE (n=245) degrades less under all-satellite drop (+7.99 kt vs +40.18 / +33.89 kt).",
            },
        }

        return research_metrics

    def run_export(
        self,
        storm_ids: Optional[List[str]] = None,
        max_samples_per_storm: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute full export pipeline."""
        if storm_ids is None:
            # Export all 17 VAL storms
            storm_ids = sorted(list(self.storm_observations.keys()))

        print(f"\n============================================================")
        print(f"TC-GRAPHFORMER WEB DATA EXPORTER")
        print(f"Partition: {self.partition} | Model: {self.model_name}")
        print(f"Target Storms: {len(storm_ids)} | Output: {self.output_dir}")
        print(f"============================================================\n")

        # Create output directories
        storms_dir = self.output_dir / "storms"
        forecasts_dir = self.output_dir / "forecasts"
        storms_dir.mkdir(parents=True, exist_ok=True)
        forecasts_dir.mkdir(parents=True, exist_ok=True)

        exported_sample_count = 0
        exported_files = []

        # 1. Export Storms and Forecasts
        for s_idx, storm_id in enumerate(storm_ids, 1):
            storm_obs = self.storm_observations[storm_id]
            storm_name = self.storm_names.get(storm_id, "Unnamed")
            print(f"[{s_idx}/{len(storm_ids)}] Exporting {storm_id} ({storm_name}) - {len(storm_obs)} observations...")

            # Export storm overview JSON
            storm_data = self.export_storm(storm_id)
            storm_file = storms_dir / f"{storm_id}.json"
            with open(storm_file, "w", encoding="utf-8", newline="\n") as f:
                json.dump(storm_data, f, indent=2)
            exported_files.append(storm_file)

            # Export individual sample forecasts
            storm_fc_dir = forecasts_dir / storm_id
            storm_fc_dir.mkdir(parents=True, exist_ok=True)

            obs_to_export = storm_obs[:max_samples_per_storm] if max_samples_per_storm else storm_obs
            for obs in obs_to_export:
                sid = obs["sample_id"]
                sample_data = self.export_sample(sid)
                sample_file = storm_fc_dir / f"{sid}.json"
                with open(sample_file, "w", encoding="utf-8", newline="\n") as f:
                    json.dump(sample_data, f, indent=2)
                exported_files.append(sample_file)
                exported_sample_count += 1

        # 2. Export Master Catalog
        print("\n[EXPORTER] Generating master catalog.json...")
        catalog_data = self.export_catalog(storm_ids)
        catalog_file = self.output_dir / "catalog.json"
        with open(catalog_file, "w", encoding="utf-8", newline="\n") as f:
            json.dump(catalog_data, f, indent=2)
        exported_files.append(catalog_file)

        # 3. Export Research Metrics
        print("[EXPORTER] Generating research_metrics.json...")
        metrics_data = self.export_research_metrics()
        metrics_file = self.output_dir / "research_metrics.json"
        with open(metrics_file, "w", encoding="utf-8", newline="\n") as f:
            json.dump(metrics_data, f, indent=2)
        exported_files.append(metrics_file)

        # 3b. Export Supported Real Inference Fixtures Index (from services/inference/fixtures)
        fixtures_manifest_path = REPO_ROOT / "services/inference/fixtures/fixtures_manifest.json"
        if fixtures_manifest_path.exists():
            print("[EXPORTER] Generating inference_supported_samples.json...")
            fm = json.loads(fixtures_manifest_path.read_text(encoding="utf-8"))
            supported_samples = [
                {
                    "sample_id": s["sample_id"],
                    "storm_id": s["storm_id"],
                    "storm_name": self.storm_names.get(s["storm_id"], s["storm_id"]),
                    "timestamp_epoch": s.get("timestamp_epoch"),
                    "history_length": s.get("history_length"),
                    "has_radar": s.get("has_radar"),
                }
                for s in fm.get("samples", [])
            ]
            supported_payload = {
                "schema_version": "1.0.0",
                "model_id": self.model_name,
                "checkpoint_sha256": self.model_info["sha256"],
                "total_saved_forecasts": exported_sample_count,
                "supported_compute_count": len(supported_samples),
                "sample_ids": [s["sample_id"] for s in supported_samples],
                "samples": supported_samples,
            }
            supported_file = self.output_dir / "inference_supported_samples.json"
            with open(supported_file, "w", encoding="utf-8", newline="\n") as f:
                json.dump(supported_payload, f, indent=2)
            exported_files.append(supported_file)

        # 4. Generate SHA-256 Manifest
        print("[EXPORTER] Computing SHA-256 checksum manifest...")
        manifest_entries = {}
        total_size_bytes = 0

        for fpath in exported_files:
            rel_path = fpath.relative_to(self.output_dir).as_posix()
            size = fpath.stat().st_size
            total_size_bytes += size
            sha = compute_sha256(fpath)
            manifest_entries[rel_path] = {
                "size_bytes": size,
                "sha256": sha,
            }

        manifest_data = {
            "schema_version": "1.0.0",
            "generation_time_utc": pd.Timestamp.now(tz="UTC").isoformat(),
            "partition": self.partition,
            "model_name": self.model_name,
            "total_files": len(exported_files),
            "total_size_bytes": total_size_bytes,
            "total_size_mb": round(total_size_bytes / (1024 * 1024), 2),
            "files": manifest_entries,
        }

        manifest_file = self.output_dir / "manifest.json"
        with open(manifest_file, "w", encoding="utf-8", newline="\n") as f:
            json.dump(manifest_data, f, indent=2)

        print("\n============================================================")
        print(f"EXPORT COMPLETED SUCCESSFULLY")
        print(f"Storms Exported:   {len(storm_ids)}")
        print(f"Forecasts Exported: {exported_sample_count}")
        print(f"Total Files:       {len(exported_files) + 1}")
        print(f"Total Size:        {manifest_data['total_size_mb']} MB")
        print(f"Output Root:       {self.output_dir}")
        print(f"============================================================\n")

        return manifest_data


def main():
    parser = argparse.ArgumentParser(description="TC-GraphFormer Web Data Exporter")
    parser.add_argument("--partition", type=str, default="VAL", choices=["VAL"], help="Partition (strictly VAL)")
    parser.add_argument("--model", type=str, default="S24_Ep10", choices=list(CHECKPOINT_PROVENANCE.keys()), help="Model checkpoint")
    parser.add_argument("--output-dir", type=str, default="web/public/data/v1", help="Target output directory")
    parser.add_argument("--storms", type=str, default=None, help="Comma-separated list of storm IDs (default: all 17 VAL storms)")
    parser.add_argument("--max-samples-per-storm", type=int, default=None, help="Limit samples per storm for fast smoke testing")

    args = parser.parse_args()

    storm_ids = [s.strip() for s in args.storms.split(",")] if args.storms else None
    out_path = REPO_ROOT / args.output_dir

    exporter = WebDataExporter(
        partition=args.partition,
        model_name=args.model,
        output_dir=out_path,
    )
    exporter.run_export(storm_ids=storm_ids, max_samples_per_storm=args.max_samples_per_storm)


if __name__ == "__main__":
    main()
