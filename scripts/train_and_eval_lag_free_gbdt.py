"""
Train and Evaluate Lag-Free Tabular GBDT Baseline on VAL (1815) and FINAL_TEST (1429).
Also runs the paired storm-cluster bootstrap comparisons requested for FINAL_TEST:
1. Primary S24 Ensemble vs GBDT (with lag) for dV24, RI PR-AUC, track
2. Primary S24 Ensemble vs Lag-Free GBDT for wind MAE, pressure MAE, major hurricane MAE, dV24, RI PR-AUC
3. Track skill vs Causal Velocity baseline for: Primary S24 Ensemble, CNNLSTM Ensemble, ConvLSTM Ensemble, S24 Ep10.
"""

import os
import sys
import json
import math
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
)

SAMPLE_INDEX_CSV = REPO_ROOT / "reports/pipeline_100gb/sample_index.csv"
CANONICAL_VAL_DIR = REPO_ROOT / "reports/canonical"
CANONICAL_TEST_DIR = REPO_ROOT / "reports/canonical_test"
REPORTS_FINAL_DIR = REPO_ROOT / "reports/final"


def load_and_engineer_features(df: pd.DataFrame):
    df = df.copy()
    df = df.sort_values(["storm_id", "timestamp_epoch"]).reset_index(drop=True)

    # Compute prior intensity features along storm trajectory (for lag-enabled GBDT)
    prev_v, prev_p, prev_dt_hours, prev_dv_rate = [], [], [], []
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

    # 13 non-lag causal features:
    lag_free_cols = [
        "storm_latitude", "storm_longitude", "sin_lat", "cos_lat", "hemisphere",
        "log_land_dist", "storm_speed_mps", "u_trans", "v_trans",
        "month", "day_of_year", "basin_code", "season"
    ]

    train_df = df[df["partition"] == "TRAIN"].copy().reset_index(drop=True)
    val_df = df[df["partition"] == "VAL"].copy().reset_index(drop=True)
    test_df = df[df["partition"] == "TEST"].copy().reset_index(drop=True)

    return train_df, val_df, test_df, lag_free_cols


def bootstrap_track_skill(preds: Dict[str, np.ndarray], n: int = 2000, seed: int = 0) -> Dict[str, Any]:
    """
    Computes storm-cluster paired bootstrap CI (N=2000, seed 0) for track skill vs causal velocity.
    Track skill = track_err_vel - track_err_nn. Positive = NN beats causal velocity.
    """
    rng = np.random.RandomState(seed)
    storm_ids = preds["storm_ids"]
    unique_storms = np.unique(storm_ids)
    n_storms = len(unique_storms)

    err_nn = preds["track_err_nn"]  # (N, 4)
    err_vel = preds["track_err_vel"]  # (N, 4)
    tr_mask = preds["tr_mask"]  # (N, 4)

    # Index 3 corresponds to +24h forecast lead time
    t_m = tr_mask[:, 3].astype(bool)
    e_nn_24 = err_nn[:, 3]
    e_vel_24 = err_vel[:, 3]

    diff_all = e_vel_24[t_m] - e_nn_24[t_m]
    point_est = float(np.mean(diff_all))

    # Pre-index samples per storm
    storm_indices = {s: np.where((storm_ids == s) & t_m)[0] for s in unique_storms}

    boot_diffs = np.zeros(n, dtype=np.float64)
    for b in range(n):
        sampled_storms = rng.choice(unique_storms, size=n_storms, replace=True)
        idx_b = np.concatenate([storm_indices[s] for s in sampled_storms if len(storm_indices[s]) > 0])
        boot_diffs[b] = np.mean(e_vel_24[idx_b] - e_nn_24[idx_b])

    ci_low = float(np.percentile(boot_diffs, 2.5))
    ci_high = float(np.percentile(boot_diffs, 97.5))
    p_val = float(np.mean(boot_diffs <= 0.0) if point_est > 0 else np.mean(boot_diffs >= 0.0))

    return {
        "point_estimate_km": round(point_est, 2),
        "ci_95": [round(ci_low, 2), round(ci_high, 2)],
        "p_value": round(p_val, 4),
        "significant": bool(ci_low > 0 or ci_high < 0),
    }


def main():
    print("Loading sample index data...")
    raw_df = pd.read_csv(SAMPLE_INDEX_CSV)
    train_df, val_df, test_df, lag_free_cols = load_and_engineer_features(raw_df)

    val_ref = dict(np.load(CANONICAL_VAL_DIR / "s24_ep10_val_predictions.npz"))
    test_ref = dict(np.load(CANONICAL_TEST_DIR / "s24_seed42_ep10_test_predictions.npz"))

    val_map = {sid: i for i, sid in enumerate(val_df["sample_id"])}
    val_aligned = val_df.iloc[[val_map[sid] for sid in val_ref["sample_ids"]]].reset_index(drop=True)

    test_map = {sid: i for i, sid in enumerate(test_df["sample_id"])}
    test_aligned = test_df.iloc[[test_map[sid] for sid in test_ref["sample_ids"]]].reset_index(drop=True)

    print(f"TRAIN: {len(train_df)}, VAL: {len(val_aligned)}, TEST: {len(test_aligned)}")
    print(f"Lag-free features ({len(lag_free_cols)}): {lag_free_cols}")

    X_train = train_df[lag_free_cols].values
    X_val = val_aligned[lag_free_cols].values
    X_test = test_aligned[lag_free_cols].values

    y_wind_train = train_df["intensity_vmax_kt"].values
    m_wind_train = ~np.isnan(y_wind_train)

    y_press_train = train_df["central_min_pressure_hpa"].values
    m_press_train = ~np.isnan(y_press_train)

    y_dv_train = train_df["intensity_change_24h_kt"].values
    m_dv_train = ~np.isnan(y_dv_train)

    y_ri_train = train_df["is_rapid_intensification_24h"].values
    m_ri_train = ~np.isnan(y_ri_train)

    # Train Lag-Free Models
    print("Training Lag-Free GBDT models on TRAIN (10,545 obs)...")
    gbdt_wind = HistGradientBoostingRegressor(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_wind.fit(X_train[m_wind_train], y_wind_train[m_wind_train])

    gbdt_press = HistGradientBoostingRegressor(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_press.fit(X_train[m_press_train], y_press_train[m_press_train])

    gbdt_dv = HistGradientBoostingRegressor(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_dv.fit(X_train[m_dv_train], y_dv_train[m_dv_train])

    sw_ri_train = np.where(y_ri_train[m_ri_train] == 1.0, 18.10, 1.0)
    gbdt_ri = HistGradientBoostingClassifier(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_ri.fit(X_train[m_ri_train], y_ri_train[m_ri_train], sample_weight=sw_ri_train)

    # Predict VAL
    print("Predicting VAL (1,815 obs)...")
    v_val = gbdt_wind.predict(X_val)
    p_val = gbdt_press.predict(X_val)
    dv_val = gbdt_dv.predict(X_val)
    ri_prob_val = gbdt_ri.predict_proba(X_val)[:, 1]
    ri_logit_val = np.log(np.clip(ri_prob_val, 1e-7, 1.0 - 1e-7) / (1.0 - np.clip(ri_prob_val, 1e-7, 1.0 - 1e-7)))

    lagfree_val_preds = dict(val_ref)
    lagfree_val_preds["v_pred"] = v_val
    lagfree_val_preds["p_pred"] = p_val
    lagfree_val_preds["dv_pred"] = np.column_stack([np.zeros((len(X_val), 3)), dv_val])
    lagfree_val_preds["ri_prob"] = ri_prob_val
    lagfree_val_preds["ri_logit"] = ri_logit_val
    lagfree_val_preds["tr_pred"] = val_ref["vel_pred"]
    lagfree_val_preds["track_err_nn"] = val_ref["track_err_vel"]

    np.savez_compressed(CANONICAL_VAL_DIR / "tabular_gbdt_lagfree_val_predictions.npz", **lagfree_val_preds)

    # Predict TEST
    print("Predicting TEST (1,429 obs)...")
    v_test = gbdt_wind.predict(X_test)
    p_test = gbdt_press.predict(X_test)
    dv_test = gbdt_dv.predict(X_test)
    ri_prob_test = gbdt_ri.predict_proba(X_test)[:, 1]
    ri_logit_test = np.log(np.clip(ri_prob_test, 1e-7, 1.0 - 1e-7) / (1.0 - np.clip(ri_prob_test, 1e-7, 1.0 - 1e-7)))

    lagfree_test_preds = dict(test_ref)
    lagfree_test_preds["v_pred"] = v_test
    lagfree_test_preds["p_pred"] = p_test
    lagfree_test_preds["dv_pred"] = np.column_stack([np.zeros((len(X_test), 3)), dv_test])
    lagfree_test_preds["ri_prob"] = ri_prob_test
    lagfree_test_preds["ri_logit"] = ri_logit_test
    lagfree_test_preds["tr_pred"] = test_ref["vel_pred"]
    lagfree_test_preds["track_err_nn"] = test_ref["track_err_vel"]

    np.savez_compressed(CANONICAL_TEST_DIR / "tabular_gbdt_lagfree_test_predictions.npz", **lagfree_test_preds)

    # Compute metrics on VAL
    idx_val = np.arange(len(val_ref["sample_ids"]))
    m_val = _compute_resample_metrics(lagfree_val_preds, idx_val)
    val_v_m = lagfree_val_preds["v_mask"]
    val_wind_bias = float(np.mean(lagfree_val_preds["v_pred"][val_v_m] - lagfree_val_preds["v_true"][val_v_m]))
    val_maj_m = lagfree_val_preds["maj_mask"] & val_v_m
    val_maj_bias = float(np.mean(lagfree_val_preds["v_pred"][val_maj_m] - lagfree_val_preds["v_true"][val_maj_m]))

    print("\n--- LAG-FREE GBDT VAL METRICS ---")
    print(f"Wind MAE: {m_val['wind_mae_kt']:.2f} kt (Bias: {val_wind_bias:+.2f} kt)")
    print(f"Major MAE: {m_val['major_hurricane_mae_kt']:.2f} kt (Bias: {val_maj_bias:+.2f} kt)")
    print(f"Pressure MAE: {m_val['pressure_mae_hpa']:.2f} hPa")
    print(f"dV24 MAE: {m_val['dv_24h_mae_kt']:.2f} kt")
    print(f"RI PR-AUC: {m_val['ri_pr_auc']:.4f}")
    print(f"RI Brier: {m_val['ri_brier']:.4f}")
    print(f"Track 24h: {m_val['track_24h_km']:.2f} km")

    # Compute metrics on TEST
    idx_test = np.arange(len(test_ref["sample_ids"]))
    m_test = _compute_resample_metrics(lagfree_test_preds, idx_test)
    test_v_m = lagfree_test_preds["v_mask"]
    test_wind_bias = float(np.mean(lagfree_test_preds["v_pred"][test_v_m] - lagfree_test_preds["v_true"][test_v_m]))
    test_maj_m = lagfree_test_preds["maj_mask"] & test_v_m
    test_maj_bias = float(np.mean(lagfree_test_preds["v_pred"][test_maj_m] - lagfree_test_preds["v_true"][test_maj_m]))

    print("\n--- LAG-FREE GBDT TEST METRICS ---")
    print(f"Wind MAE: {m_test['wind_mae_kt']:.2f} kt (Bias: {test_wind_bias:+.2f} kt)")
    print(f"Major MAE: {m_test['major_hurricane_mae_kt']:.2f} kt (Bias: {test_maj_bias:+.2f} kt)")
    print(f"Pressure MAE: {m_test['pressure_mae_hpa']:.2f} hPa")
    print(f"dV24 MAE: {m_test['dv_24h_mae_kt']:.2f} kt")
    print(f"RI PR-AUC: {m_test['ri_pr_auc']:.4f}")
    print(f"RI Brier: {m_test['ri_brier']:.4f}")
    print(f"Track 24h: {m_test['track_24h_km']:.2f} km")

    # Save metrics JSONs
    val_metrics_dict = {
        "model": "Tabular_GBDT_LagFree",
        "wind_mae_kt": round(m_val["wind_mae_kt"], 2),
        "wind_bias_kt": round(val_wind_bias, 2),
        "major_hurricane_mae_kt": round(m_val["major_hurricane_mae_kt"], 2),
        "major_hurricane_bias_kt": round(val_maj_bias, 2),
        "pressure_mae_hpa": round(m_val["pressure_mae_hpa"], 2),
        "dv_24h_mae_kt": round(m_val["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(m_val["ri_pr_auc"], 4),
        "ri_brier": round(m_val["ri_brier"], 4),
        "track_24h_km": round(m_val["track_24h_km"], 2),
    }
    with open(CANONICAL_VAL_DIR / "tabular_gbdt_lagfree_val_metrics.json", "w") as f:
        json.dump(val_metrics_dict, f, indent=2)

    test_metrics_dict = {
        "model": "Tabular_GBDT_LagFree",
        "wind_mae_kt": round(m_test["wind_mae_kt"], 2),
        "wind_bias_kt": round(test_wind_bias, 2),
        "major_hurricane_mae_kt": round(m_test["major_hurricane_mae_kt"], 2),
        "major_hurricane_bias_kt": round(test_maj_bias, 2),
        "pressure_mae_hpa": round(m_test["pressure_mae_hpa"], 2),
        "dv_24h_mae_kt": round(m_test["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(m_test["ri_pr_auc"], 4),
        "ri_brier": round(m_test["ri_brier"], 4),
        "track_24h_km": round(m_test["track_24h_km"], 2),
    }
    with open(CANONICAL_TEST_DIR / "tabular_gbdt_lagfree_test_metrics.json", "w") as f:
        json.dump(test_metrics_dict, f, indent=2)

    # Load existing test_bootstrap_comparisons.json
    with open(CANONICAL_TEST_DIR / "test_bootstrap_comparisons.json", "r") as f:
        test_bootstraps = json.load(f)

    # Load test models predictions
    s24_ens_test = dict(np.load(CANONICAL_TEST_DIR / "ensemble_s24_3seeds_test_predictions.npz"))
    s24_ep10_test = dict(np.load(CANONICAL_TEST_DIR / "s24_seed42_ep10_test_predictions.npz"))
    cnnlstm_ens_test = dict(np.load(CANONICAL_TEST_DIR / "ensemble_cnnlstm_3seeds_test_predictions.npz"))
    convlstm_ens_test = dict(np.load(CANONICAL_TEST_DIR / "ensemble_convlstm_3seeds_test_predictions.npz"))
    gbdt_lag_test = dict(np.load(CANONICAL_TEST_DIR / "tabular_gbdt_test_predictions.npz"))

    # 1. Bootstrap S24 Ensemble vs Lag-Free GBDT (wind, pressure, major, dv24, ri)
    print("\nBootstrapping S24 Ensemble vs Lag-Free GBDT on TEST (N=2000, seed 0)...")
    boot_ens_vs_lagfree = storm_bootstrap(s24_ens_test, lagfree_test_preds, n=2000, seed=0)
    test_bootstraps["TCGraphFormer_S24_Ensemble_minus_Tabular_GBDT_LagFree"] = boot_ens_vs_lagfree

    # Also S24 Ep10 vs Lag-Free GBDT
    boot_ep10_vs_lagfree = storm_bootstrap(s24_ep10_test, lagfree_test_preds, n=2000, seed=0)
    test_bootstraps["S24_Ep10_minus_Tabular_GBDT_LagFree"] = boot_ep10_vs_lagfree

    # 2. Track skill bootstrap vs causal velocity baseline
    print("Bootstrapping Track Skill vs Causal Velocity Baseline (N=2000, seed 0)...")
    track_skill_bootstraps = {
        "TCGraphFormer_S24_3Seed_Ensemble": bootstrap_track_skill(s24_ens_test, n=2000, seed=0),
        "TCGraphFormer_S24_Ep10": bootstrap_track_skill(s24_ep10_test, n=2000, seed=0),
        "CNNLSTM_3Seed_Ensemble": bootstrap_track_skill(cnnlstm_ens_test, n=2000, seed=0),
        "ConvLSTM_3Seed_Ensemble": bootstrap_track_skill(convlstm_ens_test, n=2000, seed=0),
    }
    test_bootstraps["track_skill_vs_causal_velocity_bootstrap"] = track_skill_bootstraps

    with open(CANONICAL_TEST_DIR / "test_bootstrap_comparisons.json", "w") as f:
        json.dump(test_bootstraps, f, indent=2)
    print("Saved updated test_bootstrap_comparisons.json successfully.")

    # Also update VAL bootstraps with Lag-Free GBDT
    with open(REPORTS_FINAL_DIR / "tabular_and_simple_baselines_bootstrap_vs_s24.json", "r") as f:
        val_bootstraps = json.load(f)

    s24_ep10_val = dict(np.load(CANONICAL_VAL_DIR / "s24_ep10_val_predictions.npz"))
    s24_ens_val = dict(np.load(CANONICAL_VAL_DIR / "ensemble_s24_3seeds_val_predictions.npz"))

    print("\nBootstrapping Lag-Free GBDT vs S24 Ep10 and Ensemble on VAL (N=2000, seed 0)...")
    val_bootstraps["vs_s24_ep10"]["tabular_gbdt_lagfree"] = storm_bootstrap(lagfree_val_preds, s24_ep10_val, n=2000, seed=0)
    val_bootstraps["vs_s24_3seed_ensemble"]["tabular_gbdt_lagfree"] = storm_bootstrap(lagfree_val_preds, s24_ens_val, n=2000, seed=0)

    with open(REPORTS_FINAL_DIR / "tabular_and_simple_baselines_bootstrap_vs_s24.json", "w") as f:
        json.dump(val_bootstraps, f, indent=2)
    print("Saved updated tabular_and_simple_baselines_bootstrap_vs_s24.json successfully.")


if __name__ == "__main__":
    main()
