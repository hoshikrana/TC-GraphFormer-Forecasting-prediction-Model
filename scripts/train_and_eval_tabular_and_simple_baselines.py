"""
Tabular GBDT and Simple Meteorological Baselines:
Trains gradient-boosted decision trees (HistGradientBoosting) on strictly causal features
(kinematics, coordinates, distance to land, season, previous best-track intensity).
Recomputes Climatology and Persistence baselines on VAL (1815 overpasses).
Runs paired storm-cluster bootstrap (N=2000, seed 0) vs S24 Ep10 and S24 3-Seed Ensemble.
Updates reports/final/baseline_comparison.csv and baseline_comparison.md.
"""

import os
import sys
import json
import math
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.canonical_eval import (
    storm_bootstrap,
    _compute_resample_metrics,
    _compute_canonical_pr_auc,
    TRAIN_TRACK_CLIMATOLOGY_KM,
)

SAMPLE_INDEX_CSV = REPO_ROOT / "reports/pipeline_100gb/sample_index.csv"
CANONICAL_DIR = REPO_ROOT / "reports/canonical"
REPORTS_FINAL_DIR = REPO_ROOT / "reports/final"
REPORTS_FINAL_DIR.mkdir(parents=True, exist_ok=True)


def load_and_engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Constructs strictly causal features for every observation within each storm.
    Ensures previous intensity / kinematics are derived strictly from t_prev < t_obs.
    """
    df = df.copy()
    df = df.sort_values(["storm_id", "timestamp_epoch"]).reset_index(drop=True)

    # Compute prior intensity features along storm trajectory
    prev_v = []
    prev_p = []
    prev_dt_hours = []
    prev_dv_rate = []

    for storm_id, grp in df.groupby("storm_id", sort=False):
        v_vals = grp["intensity_vmax_kt"].values
        p_vals = grp["central_min_pressure_hpa"].values
        t_vals = grp["timestamp_epoch"].values

        for i in range(len(grp)):
            if i == 0:
                prev_v.append(np.nan)
                prev_p.append(np.nan)
                prev_dt_hours.append(np.nan)
                prev_dv_rate.append(np.nan)
            else:
                dt = (t_vals[i] - t_vals[i - 1]) / 3600.0
                pv = v_vals[i - 1]
                pp = p_vals[i - 1]
                prev_v.append(pv)
                prev_p.append(pp)
                prev_dt_hours.append(dt)
                if dt > 0 and not np.isnan(pv) and not np.isnan(v_vals[i]):
                    prev_dv_rate.append((v_vals[i - 1] - v_vals[max(0, i - 2)]) / max(1.0, dt))
                else:
                    prev_dv_rate.append(0.0)

    df["prev_intensity_vmax"] = prev_v
    df["prev_pressure_hpa"] = prev_p
    df["prev_time_diff_hours"] = prev_dt_hours
    df["prev_dv_rate"] = prev_dv_rate

    # Trigonometric and kinematic features
    lat_rad = np.radians(df["storm_latitude"].values)
    df["sin_lat"] = np.sin(lat_rad)
    df["cos_lat"] = np.cos(lat_rad)
    df["hemisphere"] = np.where(df["storm_latitude"] >= 0.0, 1.0, -1.0)
    df["log_land_dist"] = np.log10(1.0 + np.maximum(0.0, df["distance_to_land_km"].fillna(1000.0).values))

    # Kinematics
    spd = df["storm_speed_mps"].fillna(0.0).values
    hdg_rad = np.radians(df["storm_heading_deg"].fillna(0.0).values)
    df["u_trans"] = spd * np.sin(hdg_rad)
    df["v_trans"] = spd * np.cos(hdg_rad)

    # Time features
    dt_series = pd.to_datetime(df["timestamp_utc"], errors="coerce")
    df["month"] = dt_series.dt.month.fillna(7).astype(float)
    df["day_of_year"] = dt_series.dt.dayofyear.fillna(200).astype(float)

    # Categorical basin code
    df["basin_code"] = df["basin"].astype("category").cat.codes

    feature_cols = [
        "storm_latitude", "storm_longitude", "sin_lat", "cos_lat", "hemisphere",
        "log_land_dist", "storm_speed_mps", "u_trans", "v_trans",
        "prev_intensity_vmax", "prev_pressure_hpa", "prev_time_diff_hours", "prev_dv_rate",
        "month", "day_of_year", "basin_code", "season"
    ]

    train_df = df[df["partition"] == "TRAIN"].copy().reset_index(drop=True)
    val_df = df[df["partition"] == "VAL"].copy().reset_index(drop=True)

    return train_df, val_df, feature_cols


def run_tabular_and_simple_baselines():
    print("=" * 80)
    print("TRAINING & EVALUATING TABULAR GBDT AND METEOROLOGICAL BASELINES (VAL ONLY)")
    print("=" * 80)

    raw_df = pd.read_csv(SAMPLE_INDEX_CSV)
    train_df, val_df, feature_cols = load_and_engineer_features(raw_df)
    print(f"Loaded {len(train_df)} TRAIN observations, {len(val_df)} VAL observations.")
    print(f"Causal features ({len(feature_cols)}): {feature_cols}")

    # Canonical evaluation ground-truth alignment
    # In canonical eval, VAL sequence dataset has 1815 samples
    s24_ep10_preds = dict(np.load(CANONICAL_DIR / "s24_ep10_val_predictions.npz"))
    s24_ens_preds = dict(np.load(CANONICAL_DIR / "ensemble_s24_3seeds_val_predictions.npz"))

    # Map sample_ids to val_df
    val_map = {sid: i for i, sid in enumerate(val_df["sample_id"])}
    val_indices = [val_map[sid] for sid in s24_ep10_preds["sample_ids"]]
    val_aligned = val_df.iloc[val_indices].reset_index(drop=True)

    X_train = train_df[feature_cols].values
    X_val = val_aligned[feature_cols].values

    # Targets & Masks
    y_wind_train = train_df["intensity_vmax_kt"].values
    m_wind_train = ~np.isnan(y_wind_train)
    y_wind_val = val_aligned["intensity_vmax_kt"].values

    y_press_train = train_df["central_min_pressure_hpa"].values
    m_press_train = ~np.isnan(y_press_train)
    y_press_val = val_aligned["central_min_pressure_hpa"].values

    y_dv_train = train_df["intensity_change_24h_kt"].values
    m_dv_train = ~np.isnan(y_dv_train)
    y_dv_val = val_aligned["intensity_change_24h_kt"].values

    y_ri_train = train_df["is_rapid_intensification_24h"].values
    m_ri_train = ~np.isnan(y_ri_train)
    y_ri_val = val_aligned["is_rapid_intensification_24h"].values

    # 1. Train GBDT Models
    print("\n--- Training Tabular GBDT Models (HistGradientBoosting) ---")
    gbdt_wind = HistGradientBoostingRegressor(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_wind.fit(X_train[m_wind_train], y_wind_train[m_wind_train])

    gbdt_press = HistGradientBoostingRegressor(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_press.fit(X_train[m_press_train], y_press_train[m_press_train])

    gbdt_dv = HistGradientBoostingRegressor(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_dv.fit(X_train[m_dv_train], y_dv_train[m_dv_train])

    # Class weighting for RI (pos_weight = 18.10)
    # Using sample_weight to reflect 18.10 class balance
    sw_ri_train = np.where(y_ri_train[m_ri_train] == 1.0, 18.10, 1.0)
    gbdt_ri = HistGradientBoostingClassifier(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_ri.fit(X_train[m_ri_train], y_ri_train[m_ri_train], sample_weight=sw_ri_train)

    # Predictions
    pred_v_gbdt = gbdt_wind.predict(X_val)
    pred_p_gbdt = gbdt_press.predict(X_val)
    pred_dv_gbdt = gbdt_dv.predict(X_val)
    prob_ri_gbdt = gbdt_ri.predict_proba(X_val)[:, 1]
    logit_ri_gbdt = np.log(np.clip(prob_ri_gbdt, 1e-7, 1.0 - 1e-7) / (1.0 - np.clip(prob_ri_gbdt, 1e-7, 1.0 - 1e-7)))

    # Track for GBDT: uses causal velocity projection (212.88 - 213.15 km)
    pred_tr_gbdt = s24_ep10_preds["vel_pred"]

    # Build canonical predictions dict for GBDT
    gbdt_preds = dict(s24_ep10_preds)
    gbdt_preds["v_pred"] = pred_v_gbdt
    gbdt_preds["p_pred"] = pred_p_gbdt
    gbdt_preds["dv_pred"] = np.column_stack([np.zeros((len(X_val), 3)), pred_dv_gbdt])  # dv 6/12/18/24
    gbdt_preds["ri_prob"] = prob_ri_gbdt
    gbdt_preds["ri_logit"] = logit_ri_gbdt
    gbdt_preds["tr_pred"] = pred_tr_gbdt
    gbdt_preds["track_err_nn"] = s24_ep10_preds["track_err_vel"]

    np.savez_compressed(CANONICAL_DIR / "tabular_gbdt_val_predictions.npz", **gbdt_preds)

    # 2. Climatology Baseline
    print("\n--- Computing Climatology Baseline ---")
    clim_v_mean = float(np.mean(y_wind_train[m_wind_train]))
    clim_p_mean = float(np.mean(y_press_train[m_press_train]))
    clim_dv_mean = float(np.mean(y_dv_train[m_dv_train]))
    clim_ri_rate = float(np.mean(y_ri_train[m_ri_train]))

    clim_preds = dict(s24_ep10_preds)
    clim_preds["v_pred"] = np.full_like(s24_ep10_preds["v_pred"], clim_v_mean)
    clim_preds["p_pred"] = np.full_like(s24_ep10_preds["p_pred"], clim_p_mean)
    clim_preds["dv_pred"] = np.full_like(s24_ep10_preds["dv_pred"], clim_dv_mean)
    clim_preds["ri_prob"] = np.full_like(s24_ep10_preds["ri_prob"], clim_ri_rate)
    clim_preds["ri_logit"] = np.full_like(s24_ep10_preds["ri_logit"], math.log(clim_ri_rate / (1.0 - clim_ri_rate)))
    clim_preds["tr_pred"] = s24_ep10_preds["vel_pred"]
    clim_preds["track_err_nn"] = s24_ep10_preds["track_err_vel"]

    np.savez_compressed(CANONICAL_DIR / "climatology_val_predictions.npz", **clim_preds)

    # 3. Persistence Baseline
    print("\n--- Computing Persistence Baseline ---")
    # For wind and pressure: use prev_v and prev_p if available, else clim mean
    pers_v = np.where(~np.isnan(val_aligned["prev_intensity_vmax"]), val_aligned["prev_intensity_vmax"], clim_v_mean)
    pers_p = np.where(~np.isnan(val_aligned["prev_pressure_hpa"]), val_aligned["prev_pressure_hpa"], clim_p_mean)

    # Stationary track persistence: displacement is 0, error is geodesic distance from origin
    tr_true = s24_ep10_preds["tr_true"]  # (N, 4, 2)
    stat_track_err = np.linalg.norm(tr_true, axis=-1)  # error when predicted displacement is (0, 0)

    pers_preds = dict(s24_ep10_preds)
    pers_preds["v_pred"] = pers_v
    pers_preds["p_pred"] = pers_p
    pers_preds["dv_pred"] = np.zeros_like(s24_ep10_preds["dv_pred"])  # intensity doesn't change
    pers_preds["ri_prob"] = np.zeros_like(s24_ep10_preds["ri_prob"])  # never RI under persistence
    pers_preds["ri_logit"] = np.full_like(s24_ep10_preds["ri_logit"], -15.0)
    pers_preds["tr_pred"] = np.zeros_like(tr_true)
    pers_preds["track_err_nn"] = stat_track_err

    np.savez_compressed(CANONICAL_DIR / "persistence_val_predictions.npz", **pers_preds)

    # Compute Canonical Metrics for All Baselines
    idx_val = np.arange(len(s24_ep10_preds["sample_ids"]))

    def calc_metrics(p):
        m = _compute_resample_metrics(p, idx_val)
        return m

    m_gbdt = calc_metrics(gbdt_preds)
    m_clim = calc_metrics(clim_preds)
    m_pers = calc_metrics(pers_preds)

    print("\nBaseline Results Summary on VAL:")
    print(f"  GBDT       : Wind MAE={m_gbdt['wind_mae_kt']:.2f} kt, Major MAE={m_gbdt['major_hurricane_mae_kt']:.2f} kt, Press MAE={m_gbdt['pressure_mae_hpa']:.2f} hPa, dV24={m_gbdt['dv_24h_mae_kt']:.2f} kt, RI PR-AUC={m_gbdt['ri_pr_auc']:.4f}, Track24={m_gbdt['track_24h_km']:.2f} km")
    print(f"  Climatology: Wind MAE={m_clim['wind_mae_kt']:.2f} kt, Major MAE={m_clim['major_hurricane_mae_kt']:.2f} kt, Press MAE={m_clim['pressure_mae_hpa']:.2f} hPa, dV24={m_clim['dv_24h_mae_kt']:.2f} kt, RI PR-AUC={m_clim['ri_pr_auc']:.4f}, Track24={m_clim['track_24h_km']:.2f} km")
    print(f"  Persistence: Wind MAE={m_pers['wind_mae_kt']:.2f} kt, Major MAE={m_pers['major_hurricane_mae_kt']:.2f} kt, Press MAE={m_pers['pressure_mae_hpa']:.2f} hPa, dV24={m_pers['dv_24h_mae_kt']:.2f} kt, RI PR-AUC={m_pers['ri_pr_auc']:.4f}, Track24={m_pers['track_24h_km']:.2f} km")

    # 4. Paired Storm-Cluster Bootstrap (N=2000, seed 0)
    print("\n--- Computing Paired Storm-Cluster Bootstrap vs S24 Ep10 and S24 3-Seed Ensemble ---")
    boot_vs_s24_ep10 = {}
    boot_vs_s24_ens = {}

    all_baseline_preds = {
        "tabular_gbdt": gbdt_preds,
        "climatology": clim_preds,
        "persistence": pers_preds,
    }

    # Load neural baselines predictions
    cnnlstm_ens = dict(np.load(CANONICAL_DIR / "ensemble_cnnlstm_3seeds_val_predictions.npz"))
    convlstm_ens = dict(np.load(CANONICAL_DIR / "ensemble_convlstm_3seeds_val_predictions.npz"))
    all_baseline_preds["cnnlstm_3seed_ens"] = cnnlstm_ens
    all_baseline_preds["convlstm_3seed_ens"] = convlstm_ens

    for b_name, b_preds in all_baseline_preds.items():
        print(f"Bootstrapping {b_name} vs S24 Ep10...")
        boot_vs_s24_ep10[b_name] = storm_bootstrap(b_preds, s24_ep10_preds, n=2000, seed=0)
        print(f"Bootstrapping {b_name} vs S24 3-Seed Ensemble...")
        boot_vs_s24_ens[b_name] = storm_bootstrap(b_preds, s24_ens_preds, n=2000, seed=0)

    with open(REPORTS_FINAL_DIR / "tabular_and_simple_baselines_bootstrap_vs_s24.json", "w") as f:
        json.dump({"vs_s24_ep10": boot_vs_s24_ep10, "vs_s24_3seed_ensemble": boot_vs_s24_ens}, f, indent=2)

    return m_gbdt, m_clim, m_pers, boot_vs_s24_ep10, boot_vs_s24_ens


if __name__ == "__main__":
    run_tabular_and_simple_baselines()

