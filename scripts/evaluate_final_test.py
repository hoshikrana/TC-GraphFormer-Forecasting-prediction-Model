"""
FINAL_TEST Benchmark Runner:
Evaluates TC-GraphFormer and all standard baselines on the strictly held-out
quarantined FINAL_TEST partition (17 storms, 1,429 observations).

Protocol:
- One-time evaluation, strictly out-of-sample.
- Checkpoints frozen from VAL selection.
- Evaluates:
    1. Primary Model: TC-GraphFormer S24 3-Seed Ensemble (Seed 42 Ep10, Seed 43 Ep6, Seed 44 Ep12)
    2. Single-Seed S24 models: Seed 42 Ep10, Seed 43 Ep6, Seed 44 Ep12, and S24 Ep7 (best VAL composite)
    3. Deep learning baselines:
       - CNNLSTM (seeds 42, 43, 44 & 3-seed ensemble)
       - ConvLSTM (seeds 42, 43, 44 & 3-seed ensemble)
    4. Tabular & Meteorological baselines:
       - Tabular GBDT (17 causal features, HistGradientBoosting)
       - Climatology (historical TRAIN mean)
       - Persistence (lag-1 carryover)
       - Causal Velocity Track baseline
- Paired storm-cluster bootstrap (N=2000, seed 0) against the S24 3-Seed Ensemble and S24 Ep10.
- Exports tables and artifacts into reports/canonical_test/ and reports/final/.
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
import torch
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.canonical_eval import (
    evaluate,
    storm_bootstrap,
    save_canonical_predictions_npz,
    _compute_resample_metrics,
    _compute_canonical_pr_auc,
    _compute_balanced_stage_acc_pct,
    DEFAULT_SAMPLE_INDEX_100GB,
    TRAIN_TRACK_CLIMATOLOGY_KM,
)
from src.training.losses import MultiTaskLoss

OUTPUT_DIR = REPO_ROOT / "reports/canonical_test"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_FINAL_DIR = REPO_ROOT / "reports/final"
REPORTS_FINAL_DIR.mkdir(parents=True, exist_ok=True)


def compute_ensemble_predictions(preds_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    """Compute ensemble predictions across seeds by averaging outputs."""
    ens = {}
    for key in ["sample_ids", "storm_ids", "timestamps", "v_true", "v_mask", "maj_mask", "p_true", "p_mask",
                "s_true", "s_mask", "dv_true", "dv_mask", "ri_true", "ri_mask", "tr_true", "tr_mask",
                "vel_pred", "track_err_vel"]:
        if key in preds_list[0]:
            ens[key] = preds_list[0][key]

    for key in ["v_pred", "p_pred", "dv_pred", "tr_pred", "track_err_nn"]:
        ens[key] = np.mean([p[key] for p in preds_list], axis=0)

    s_probs = np.mean([p["s_prob"] for p in preds_list], axis=0)
    ens["s_prob"] = s_probs
    ens["s_pred"] = np.argmax(s_probs, axis=-1)

    ri_probs = np.mean([p["ri_prob"] for p in preds_list], axis=0)
    ens["ri_prob"] = ri_probs
    clipped_ri = np.clip(ri_probs, 1e-7, 1.0 - 1e-7)
    ens["ri_logit"] = np.log(clipped_ri / (1.0 - clipped_ri))

    return ens


def evaluate_ensemble_metrics(ens_preds: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Compute global multitask loss and canonical metrics on ensemble predictions."""
    idx = np.arange(len(ens_preds["sample_ids"]))
    m = _compute_resample_metrics(ens_preds, idx)

    loss_fn = MultiTaskLoss(
        weight_intensity=1.0,
        weight_pressure=0.5,
        weight_stage=0.5,
        weight_intensity_change=1.0,
        weight_ri=2.0,
        weight_track=1.0,
        ri_pos_weight=18.10,
        regime_max_extra_weight=2.5,
        regime_power=2.0,
        ri_prior_shift_factor=0.85,
        intensity_huber_beta=8.0,
        intensity_std_scale=1.0,
    )

    preds = {
        "intensity": torch.from_numpy(ens_preds["v_pred"]).float(),
        "pressure": torch.from_numpy(ens_preds["p_pred"]).float(),
        "stage_logits": torch.from_numpy(np.log(np.clip(ens_preds["s_prob"], 1e-12, 1.0))).float(),
        "intensity_change": torch.from_numpy(ens_preds["dv_pred"]).float(),
        "ri_logits": torch.from_numpy(np.log(np.clip(ens_preds["ri_prob"], 1e-7, 1.0 - 1e-7) / (1.0 - np.clip(ens_preds["ri_prob"], 1e-7, 1.0 - 1e-7)))).float(),
        "track_delta": torch.from_numpy(ens_preds["tr_pred"]).float().view(-1, 8),
    }

    targets = {
        "intensity": torch.from_numpy(ens_preds["v_true"]).float(),
        "intensity_mask": torch.from_numpy(ens_preds["v_mask"].astype(np.float32)).float(),
        "pressure": torch.from_numpy(ens_preds["p_true"]).float(),
        "pressure_mask": torch.from_numpy(ens_preds["p_mask"].astype(np.float32)).float(),
        "stage": torch.from_numpy(ens_preds["s_true"]).long(),
        "stage_mask": torch.from_numpy(ens_preds["s_mask"].astype(np.float32)).float(),
        "intensity_change": torch.from_numpy(ens_preds["dv_true"]).float(),
        "intensity_change_mask": torch.from_numpy(ens_preds["dv_mask"].astype(np.float32)).float(),
        "rapid_intensification": torch.from_numpy(ens_preds["ri_true"]).float(),
        "ri_mask": torch.from_numpy(ens_preds["ri_mask"].astype(np.float32)).float(),
        "track_displacement": torch.from_numpy(ens_preds["tr_true"]).float(),
        "track_mask": torch.from_numpy(ens_preds["tr_mask"].astype(np.float32)).float(),
    }

    total_loss, loss_dict = loss_fn(preds, targets)
    global_loss = total_loss.item()

    task_losses_raw = {}
    task_losses_weighted = {}
    for t_key, w_val in loss_fn.task_weights.items():
        u_key = f"unreduced_loss_{t_key}"
        c_key = "valid_track_components_count" if t_key == "track" else f"valid_{t_key}_count"
        cnt = float(loss_dict[c_key])
        raw_t = float(loss_dict[u_key]) / max(1.0, cnt) if cnt > 0 else 0.0
        task_losses_raw[f"loss_{t_key}"] = round(raw_t, 4)
        task_losses_weighted[f"weighted_loss_{t_key}"] = round(raw_t * float(w_val), 4)

    counts = {
        "intensity": int(np.sum(ens_preds["v_mask"])),
        "pressure": int(np.sum(ens_preds["p_mask"])),
        "stage": int(np.sum(ens_preds["s_mask"])),
        "intensity_change": int(np.sum(ens_preds["dv_mask"])),
        "ri": int(np.sum(ens_preds["ri_mask"])),
        "track": int(np.sum(ens_preds["tr_mask"])),
    }

    tr_skill = m["track_24h_skill_vs_causal_vel_km"]
    tr_causal = m["track_24h_km"] + tr_skill

    # Compute wind bias and major hurricane bias
    v_mask = ens_preds["v_mask"]
    wind_bias = float(np.mean(ens_preds["v_pred"][v_mask] - ens_preds["v_true"][v_mask])) if np.sum(v_mask) > 0 else 0.0

    maj_mask = ens_preds["maj_mask"] & v_mask
    maj_bias = float(np.mean(ens_preds["v_pred"][maj_mask] - ens_preds["v_true"][maj_mask])) if np.sum(maj_mask) > 0 else 0.0

    return {
        "global_v1_reference_loss": round(global_loss, 4),
        "wind_mae_kt": round(m["wind_mae_kt"], 2),
        "wind_bias_kt": round(wind_bias, 2),
        "major_hurricane_mae_kt": round(m["major_hurricane_mae_kt"], 2),
        "major_hurricane_bias_kt": round(maj_bias, 2),
        "pressure_mae_hpa": round(m["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": round(m["balanced_stage_acc_pct"], 2),
        "dv_24h_mae_kt": round(m["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(m["ri_pr_auc"], 4),
        "ri_brier": round(m["ri_brier"], 4),
        "track_24h_km": round(m["track_24h_km"], 2),
        "track_24h_causal_vel_baseline_km": round(tr_causal, 2),
        "track_24h_skill_vs_causal_vel_km": round(tr_skill, 2),
        "task_losses_weighted": task_losses_weighted,
        "valid_counts": counts,
    }


def load_and_engineer_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[str]]:
    """Constructs strictly causal features across storm trajectories."""
    df = df.copy()
    df = df.sort_values(["storm_id", "timestamp_epoch"]).reset_index(drop=True)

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

    lat_rad = np.radians(df["storm_latitude"].values)
    df["sin_lat"] = np.sin(lat_rad)
    df["cos_lat"] = np.cos(lat_rad)
    df["hemisphere"] = np.where(df["storm_latitude"] >= 0.0, 1.0, -1.0)
    df["log_land_dist"] = np.log10(1.0 + np.maximum(0.0, df["distance_to_land_km"].fillna(1000.0).values))

    spd = df["storm_speed_mps"].fillna(0.0).values
    hdg_rad = np.radians(df["storm_heading_deg"].fillna(0.0).values)
    df["u_trans"] = spd * np.sin(hdg_rad)
    df["v_trans"] = spd * np.cos(hdg_rad)

    dt_series = pd.to_datetime(df["timestamp_utc"], errors="coerce")
    df["month"] = dt_series.dt.month.fillna(7).astype(float)
    df["day_of_year"] = dt_series.dt.dayofyear.fillna(200).astype(float)
    df["basin_code"] = df["basin"].astype("category").cat.codes

    feature_cols = [
        "storm_latitude", "storm_longitude", "sin_lat", "cos_lat", "hemisphere",
        "log_land_dist", "storm_speed_mps", "u_trans", "v_trans",
        "prev_intensity_vmax", "prev_pressure_hpa", "prev_time_diff_hours", "prev_dv_rate",
        "month", "day_of_year", "basin_code", "season"
    ]

    train_df = df[df["partition"] == "TRAIN"].copy().reset_index(drop=True)
    val_df = df[df["partition"] == "VAL"].copy().reset_index(drop=True)
    test_df = df[df["partition"] == "TEST"].copy().reset_index(drop=True)

    return train_df, val_df, test_df, feature_cols


def run_final_test_benchmark():
    print("=" * 80)
    print("STARTING SANCTIONED ONE-TIME FINAL_TEST BENCHMARK EVALUATION")
    print("Partition: TEST (17 storms, 1,429 observations)")
    print("=" * 80, flush=True)

    checkpoints_to_eval = [
        # TC-GraphFormer Models
        ("S24_Seed42_Ep10", REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt"),
        ("S24_Seed43_Ep6", REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24_seed43/best_checkpoint.pt"),
        ("S24_Seed44_Ep12", REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24_seed44/best_checkpoint.pt"),
        ("S24_Ep7", REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24/best_mt_rel_err_checkpoint.pt"),
        # CNNLSTM Baselines
        ("CNNLSTM_Seed42", REPO_ROOT / "checkpoints/tcprimed_100gb_exp_cnnlstm_seed42/best_checkpoint.pt"),
        ("CNNLSTM_Seed43", REPO_ROOT / "checkpoints/tcprimed_100gb_exp_cnnlstm_seed43/best_checkpoint.pt"),
        ("CNNLSTM_Seed44", REPO_ROOT / "checkpoints/tcprimed_100gb_exp_cnnlstm_seed44/best_checkpoint.pt"),
        # ConvLSTM Baselines
        ("ConvLSTM_Seed42", REPO_ROOT / "checkpoints/tcprimed_100gb_exp_convlstm_seed42/best_checkpoint.pt"),
        ("ConvLSTM_Seed43", REPO_ROOT / "checkpoints/tcprimed_100gb_exp_convlstm_seed43/best_checkpoint.pt"),
        ("ConvLSTM_Seed44", REPO_ROOT / "checkpoints/tcprimed_100gb_exp_convlstm_seed44/best_checkpoint.pt"),
    ]

    all_preds = {}
    all_metrics = {}

    for name, ckpt_p in checkpoints_to_eval:
        npz_path = OUTPUT_DIR / f"{name.lower()}_test_predictions.npz"
        metrics_json = OUTPUT_DIR / f"{name.lower()}_test_metrics.json"

        if npz_path.exists() and metrics_json.exists():
            print(f"[{name}] Loading cached test predictions from {npz_path}...", flush=True)
            preds = dict(np.load(npz_path))
            with open(metrics_json, "r") as f:
                metrics = json.load(f)
        else:
            print(f"\n[FINAL_TEST EVAL] Evaluating {name} ({ckpt_p.name})...", flush=True)
            res = evaluate(
                checkpoint_path=str(ckpt_p),
                split="test",
                use_ema=False,
                allow_final_test=True,
            )
            preds = res["predictions"]
            metrics = {k: v for k, v in res.items() if k not in ("predictions", "per_storm_table")}

            save_canonical_predictions_npz(res, npz_path)

            storm_csv = OUTPUT_DIR / f"{name.lower()}_test_per_storm.csv"
            res["per_storm_table"].to_csv(storm_csv, index=False)

            with open(metrics_json, "w") as f:
                json.dump(metrics, f, indent=2)

        all_preds[name] = preds
        all_metrics[name] = metrics

        print(
            f"[{name}] Loss: {metrics['global_v1_reference_loss']} | "
            f"Wind MAE: {metrics['wind_mae_kt']} kt | "
            f"Major MAE: {metrics['major_hurricane_mae_kt']} kt | "
            f"Press MAE: {metrics['pressure_mae_hpa']} hPa | "
            f"Stage: {metrics['balanced_stage_acc_pct']}% | "
            f"RI PR-AUC: {metrics['ri_pr_auc']} | "
            f"Track 24h: {metrics['track_24h_km']} km (Skill: {metrics['track_24h_skill_vs_causal_vel_km']:+.2f} km)",
            flush=True,
        )

    # 1. Primary Model: TC-GraphFormer S24 3-Seed Ensemble
    print("\n--- Computing TC-GraphFormer S24 3-Seed Ensemble on FINAL_TEST ---", flush=True)
    s24_ens_preds = compute_ensemble_predictions([
        all_preds["S24_Seed42_Ep10"],
        all_preds["S24_Seed43_Ep6"],
        all_preds["S24_Seed44_Ep12"],
    ])
    s24_ens_metrics = evaluate_ensemble_metrics(s24_ens_preds)
    np.savez_compressed(OUTPUT_DIR / "ensemble_s24_3seeds_test_predictions.npz", **s24_ens_preds)
    with open(OUTPUT_DIR / "ensemble_s24_3seeds_test_metrics.json", "w") as f:
        json.dump(s24_ens_metrics, f, indent=2)
    all_preds["TC-GraphFormer_S24_Ensemble"] = s24_ens_preds
    all_metrics["TC-GraphFormer_S24_Ensemble"] = s24_ens_metrics

    print(
        f"[TC-GraphFormer S24 Ensemble] Loss: {s24_ens_metrics['global_v1_reference_loss']} | "
        f"Wind MAE: {s24_ens_metrics['wind_mae_kt']} kt | "
        f"Major MAE: {s24_ens_metrics['major_hurricane_mae_kt']} kt | "
        f"Press MAE: {s24_ens_metrics['pressure_mae_hpa']} hPa | "
        f"Stage: {s24_ens_metrics['balanced_stage_acc_pct']}% | "
        f"RI PR-AUC: {s24_ens_metrics['ri_pr_auc']} | "
        f"Track 24h: {s24_ens_metrics['track_24h_km']} km (Skill: {s24_ens_metrics['track_24h_skill_vs_causal_vel_km']:+.2f} km)",
        flush=True,
    )

    # 2. CNNLSTM 3-Seed Ensemble
    print("\n--- Computing CNNLSTM 3-Seed Ensemble on FINAL_TEST ---", flush=True)
    cnn_ens_preds = compute_ensemble_predictions([
        all_preds["CNNLSTM_Seed42"],
        all_preds["CNNLSTM_Seed43"],
        all_preds["CNNLSTM_Seed44"],
    ])
    cnn_ens_metrics = evaluate_ensemble_metrics(cnn_ens_preds)
    np.savez_compressed(OUTPUT_DIR / "ensemble_cnnlstm_3seeds_test_predictions.npz", **cnn_ens_preds)
    with open(OUTPUT_DIR / "ensemble_cnnlstm_3seeds_test_metrics.json", "w") as f:
        json.dump(cnn_ens_metrics, f, indent=2)
    all_preds["CNNLSTM_Ensemble"] = cnn_ens_preds
    all_metrics["CNNLSTM_Ensemble"] = cnn_ens_metrics

    # 3. ConvLSTM 3-Seed Ensemble
    print("\n--- Computing ConvLSTM 3-Seed Ensemble on FINAL_TEST ---", flush=True)
    conv_ens_preds = compute_ensemble_predictions([
        all_preds["ConvLSTM_Seed42"],
        all_preds["ConvLSTM_Seed43"],
        all_preds["ConvLSTM_Seed44"],
    ])
    conv_ens_metrics = evaluate_ensemble_metrics(conv_ens_preds)
    np.savez_compressed(OUTPUT_DIR / "ensemble_convlstm_3seeds_test_predictions.npz", **conv_ens_preds)
    with open(OUTPUT_DIR / "ensemble_convlstm_3seeds_test_metrics.json", "w") as f:
        json.dump(conv_ens_metrics, f, indent=2)
    all_preds["ConvLSTM_Ensemble"] = conv_ens_preds
    all_metrics["ConvLSTM_Ensemble"] = conv_ens_metrics

    # 4. Tabular GBDT and Simple Baselines on FINAL_TEST
    print("\n--- Training Tabular GBDT and Evaluating on FINAL_TEST ---", flush=True)
    raw_df = pd.read_csv(REPO_ROOT / DEFAULT_SAMPLE_INDEX_100GB)
    train_df, val_df, test_df, feature_cols = load_and_engineer_features(raw_df)

    ref_preds = all_preds["S24_Seed42_Ep10"]
    test_map = {sid: i for i, sid in enumerate(test_df["sample_id"])}
    test_indices = [test_map[sid] for sid in ref_preds["sample_ids"]]
    test_aligned = test_df.iloc[test_indices].reset_index(drop=True)

    X_train = train_df[feature_cols].values
    X_test = test_aligned[feature_cols].values

    y_wind_train = train_df["intensity_vmax_kt"].values
    m_wind_train = ~np.isnan(y_wind_train)
    y_press_train = train_df["central_min_pressure_hpa"].values
    m_press_train = ~np.isnan(y_press_train)
    y_dv_train = train_df["intensity_change_24h_kt"].values
    m_dv_train = ~np.isnan(y_dv_train)
    y_ri_train = train_df["is_rapid_intensification_24h"].values
    m_ri_train = ~np.isnan(y_ri_train)

    gbdt_wind = HistGradientBoostingRegressor(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_wind.fit(X_train[m_wind_train], y_wind_train[m_wind_train])

    gbdt_press = HistGradientBoostingRegressor(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_press.fit(X_train[m_press_train], y_press_train[m_press_train])

    gbdt_dv = HistGradientBoostingRegressor(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_dv.fit(X_train[m_dv_train], y_dv_train[m_dv_train])

    sw_ri_train = np.where(y_ri_train[m_ri_train] == 1.0, 18.10, 1.0)
    gbdt_ri = HistGradientBoostingClassifier(random_state=42, max_iter=200, min_samples_leaf=20)
    gbdt_ri.fit(X_train[m_ri_train], y_ri_train[m_ri_train], sample_weight=sw_ri_train)

    pred_v_gbdt = gbdt_wind.predict(X_test)
    pred_p_gbdt = gbdt_press.predict(X_test)
    pred_dv_gbdt = gbdt_dv.predict(X_test)
    prob_ri_gbdt = gbdt_ri.predict_proba(X_test)[:, 1]
    logit_ri_gbdt = np.log(np.clip(prob_ri_gbdt, 1e-7, 1.0 - 1e-7) / (1.0 - np.clip(prob_ri_gbdt, 1e-7, 1.0 - 1e-7)))

    gbdt_preds = dict(ref_preds)
    gbdt_preds["v_pred"] = pred_v_gbdt
    gbdt_preds["p_pred"] = pred_p_gbdt
    gbdt_preds["dv_pred"] = np.column_stack([np.zeros((len(X_test), 3)), pred_dv_gbdt])
    gbdt_preds["ri_prob"] = prob_ri_gbdt
    gbdt_preds["ri_logit"] = logit_ri_gbdt
    gbdt_preds["tr_pred"] = ref_preds["vel_pred"]
    gbdt_preds["track_err_nn"] = ref_preds["track_err_vel"]

    np.savez_compressed(OUTPUT_DIR / "tabular_gbdt_test_predictions.npz", **gbdt_preds)
    all_preds["Tabular_GBDT"] = gbdt_preds

    # Compute GBDT metrics
    idx_test = np.arange(len(ref_preds["sample_ids"]))
    gbdt_m = _compute_resample_metrics(gbdt_preds, idx_test)
    v_m = gbdt_preds["v_mask"]
    gbdt_wind_bias = float(np.mean(gbdt_preds["v_pred"][v_m] - gbdt_preds["v_true"][v_m]))
    maj_m = gbdt_preds["maj_mask"] & v_m
    gbdt_maj_bias = float(np.mean(gbdt_preds["v_pred"][maj_m] - gbdt_preds["v_true"][maj_m])) if np.sum(maj_m) > 0 else 0.0

    gbdt_metrics = {
        "global_v1_reference_loss": None,
        "wind_mae_kt": round(gbdt_m["wind_mae_kt"], 2),
        "wind_bias_kt": round(gbdt_wind_bias, 2),
        "major_hurricane_mae_kt": round(gbdt_m["major_hurricane_mae_kt"], 2),
        "major_hurricane_bias_kt": round(gbdt_maj_bias, 2),
        "pressure_mae_hpa": round(gbdt_m["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": None,
        "dv_24h_mae_kt": round(gbdt_m["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(gbdt_m["ri_pr_auc"], 4),
        "ri_brier": round(gbdt_m["ri_brier"], 4),
        "track_24h_km": round(gbdt_m["track_24h_km"], 2),
        "track_24h_causal_vel_baseline_km": round(gbdt_m["track_24h_km"], 2),
        "track_24h_skill_vs_causal_vel_km": 0.0,
    }
    all_metrics["Tabular_GBDT"] = gbdt_metrics

    # 5. Climatology Baseline
    print("\n--- Computing Climatology Baseline on FINAL_TEST ---", flush=True)
    clim_v = float(np.mean(y_wind_train[m_wind_train]))
    clim_p = float(np.mean(y_press_train[m_press_train]))
    clim_dv = float(np.mean(y_dv_train[m_dv_train]))
    clim_ri = float(np.mean(y_ri_train[m_ri_train]))

    clim_preds = dict(ref_preds)
    clim_preds["v_pred"] = np.full(len(X_test), clim_v)
    clim_preds["p_pred"] = np.full(len(X_test), clim_p)
    clim_preds["dv_pred"] = np.column_stack([np.zeros((len(X_test), 3)), np.full(len(X_test), clim_dv)])
    clim_preds["s_prob"] = np.full((len(X_test), 5), 0.2)
    clim_preds["s_pred"] = np.zeros(len(X_test), dtype=np.int64)
    clim_preds["ri_prob"] = np.full(len(X_test), clim_ri)
    clim_preds["ri_logit"] = np.full(len(X_test), np.log(clim_ri / (1.0 - clim_ri)))
    clim_preds["tr_pred"] = ref_preds["vel_pred"]
    clim_preds["track_err_nn"] = ref_preds["track_err_vel"]

    np.savez_compressed(OUTPUT_DIR / "climatology_test_predictions.npz", **clim_preds)
    all_preds["Climatology"] = clim_preds

    clim_m = _compute_resample_metrics(clim_preds, idx_test)
    clim_wind_bias = float(np.mean(clim_preds["v_pred"][v_m] - clim_preds["v_true"][v_m]))
    clim_maj_bias = float(np.mean(clim_preds["v_pred"][maj_m] - clim_preds["v_true"][maj_m])) if np.sum(maj_m) > 0 else 0.0

    clim_metrics = {
        "global_v1_reference_loss": None,
        "wind_mae_kt": round(clim_m["wind_mae_kt"], 2),
        "wind_bias_kt": round(clim_wind_bias, 2),
        "major_hurricane_mae_kt": round(clim_m["major_hurricane_mae_kt"], 2),
        "major_hurricane_bias_kt": round(clim_maj_bias, 2),
        "pressure_mae_hpa": round(clim_m["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": 20.00,
        "dv_24h_mae_kt": round(clim_m["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(clim_m["ri_pr_auc"], 4),
        "ri_brier": round(clim_m["ri_brier"], 4),
        "track_24h_km": round(clim_m["track_24h_km"], 2),
        "track_24h_causal_vel_baseline_km": round(clim_m["track_24h_km"], 2),
        "track_24h_skill_vs_causal_vel_km": 0.0,
    }
    all_metrics["Climatology"] = clim_metrics

    # 6. Persistence Baseline
    print("\n--- Computing Persistence Baseline on FINAL_TEST ---", flush=True)
    pers_v = test_aligned["prev_intensity_vmax"].fillna(clim_v).values
    pers_p = test_aligned["prev_pressure_hpa"].fillna(clim_p).values
    pers_dv = np.zeros(len(X_test))
    pers_ri = np.zeros(len(X_test))

    pers_preds = dict(ref_preds)
    pers_preds["v_pred"] = pers_v
    pers_preds["p_pred"] = pers_p
    pers_preds["dv_pred"] = np.column_stack([np.zeros((len(X_test), 3)), pers_dv])
    pers_preds["s_prob"] = np.full((len(X_test), 5), 0.2)
    pers_preds["s_pred"] = np.zeros(len(X_test), dtype=np.int64)
    pers_preds["ri_prob"] = pers_ri
    pers_preds["ri_logit"] = np.full(len(X_test), -15.0)

    # Stationary track persistence: displacement is 0 km
    dx = pers_preds["tr_true"][..., 0]
    dy = pers_preds["tr_true"][..., 1]
    stat_track_err = np.sqrt(dx**2 + dy**2)
    pers_preds["tr_pred"] = np.zeros_like(pers_preds["tr_true"])
    pers_preds["track_err_nn"] = stat_track_err

    np.savez_compressed(OUTPUT_DIR / "persistence_test_predictions.npz", **pers_preds)
    all_preds["Persistence"] = pers_preds

    pers_m = _compute_resample_metrics(pers_preds, idx_test)
    pers_wind_bias = float(np.mean(pers_preds["v_pred"][v_m] - pers_preds["v_true"][v_m]))
    pers_maj_bias = float(np.mean(pers_preds["v_pred"][maj_m] - pers_preds["v_true"][maj_m])) if np.sum(maj_m) > 0 else 0.0
    pers_tr_skill = pers_m["track_24h_skill_vs_causal_vel_km"]
    pers_causal = pers_m["track_24h_km"] + pers_tr_skill

    pers_metrics = {
        "global_v1_reference_loss": None,
        "wind_mae_kt": round(pers_m["wind_mae_kt"], 2),
        "wind_bias_kt": round(pers_wind_bias, 2),
        "major_hurricane_mae_kt": round(pers_m["major_hurricane_mae_kt"], 2),
        "major_hurricane_bias_kt": round(pers_maj_bias, 2),
        "pressure_mae_hpa": round(pers_m["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": 20.00,
        "dv_24h_mae_kt": round(pers_m["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(pers_m["ri_pr_auc"], 4),
        "ri_brier": round(pers_m["ri_brier"], 4),
        "track_24h_km": round(pers_m["track_24h_km"], 2),
        "track_24h_causal_vel_baseline_km": round(pers_causal, 2),
        "track_24h_skill_vs_causal_vel_km": round(pers_tr_skill, 2),
    }
    all_metrics["Persistence"] = pers_metrics

    # 7. Paired Storm-Cluster Bootstrap (N=2000, seed 0)
    print("\n" + "=" * 80)
    print("RUNNING PAIRED STORM-CLUSTER BOOTSTRAP (N=2000, seed 0) ON FINAL_TEST")
    print("=" * 80, flush=True)

    bootstraps = {}

    comparisons_vs_ens = [
        ("S24_Seed42_Ep10", all_preds["S24_Seed42_Ep10"]),
        ("S24_Seed43_Ep6", all_preds["S24_Seed43_Ep6"]),
        ("S24_Seed44_Ep12", all_preds["S24_Seed44_Ep12"]),
        ("S24_Ep7", all_preds["S24_Ep7"]),
        ("CNNLSTM_Ensemble", all_preds["CNNLSTM_Ensemble"]),
        ("ConvLSTM_Ensemble", all_preds["ConvLSTM_Ensemble"]),
        ("Tabular_GBDT", all_preds["Tabular_GBDT"]),
        ("Climatology", all_preds["Climatology"]),
        ("Persistence", all_preds["Persistence"]),
    ]

    for comp_name, comp_p in comparisons_vs_ens:
        print(f"Bootstrapping TC-GraphFormer S24 Ensemble vs {comp_name}...", flush=True)
        boot = storm_bootstrap(s24_ens_preds, comp_p, n=2000, seed=0)
        bootstraps[f"TCGraphFormer_S24_Ensemble_minus_{comp_name}"] = boot

    # Also bootstrap single-seed Ep10 vs baselines for direct single-seed comparison
    for comp_name in ["CNNLSTM_Ensemble", "ConvLSTM_Ensemble", "Tabular_GBDT"]:
        print(f"Bootstrapping S24 Ep10 vs {comp_name}...", flush=True)
        boot = storm_bootstrap(all_preds["S24_Seed42_Ep10"], all_preds[comp_name], n=2000, seed=0)
        bootstraps[f"S24_Ep10_minus_{comp_name}"] = boot

    with open(OUTPUT_DIR / "test_bootstrap_comparisons.json", "w") as f:
        json.dump(bootstraps, f, indent=2)

    # 8. Compute Mean ± Std across seeds for architectures
    def get_stats(vals):
        arr = np.array(vals, dtype=np.float64)
        return float(np.mean(arr)), float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0

    s24_seeds = ["S24_Seed42_Ep10", "S24_Seed43_Ep6", "S24_Seed44_Ep12"]
    cnn_seeds = ["CNNLSTM_Seed42", "CNNLSTM_Seed43", "CNNLSTM_Seed44"]
    conv_seeds = ["ConvLSTM_Seed42", "ConvLSTM_Seed43", "ConvLSTM_Seed44"]

    def make_seed_agg(seeds, name):
        agg = {}
        for k in ["global_v1_reference_loss", "wind_mae_kt", "major_hurricane_mae_kt", "pressure_mae_hpa",
                  "balanced_stage_acc_pct", "dv_24h_mae_kt", "ri_pr_auc", "ri_brier", "track_24h_km", "track_24h_skill_vs_causal_vel_km"]:
            vals = [all_metrics[s][k] for s in seeds]
            m, s = get_stats(vals)
            agg[k] = f"{m:.2f} ± {s:.2f}" if k not in ("ri_pr_auc", "ri_brier") else f"{m:.4f} ± {s:.4f}"
            agg[f"{k}_mean"] = m
            agg[f"{k}_std"] = s
        return agg

    s24_agg = make_seed_agg(s24_seeds, "S24")
    cnn_agg = make_seed_agg(cnn_seeds, "CNNLSTM")
    conv_agg = make_seed_agg(conv_seeds, "ConvLSTM")

    # 9. Build Summary Table
    table_rows = [
        {
            "model": "TC-GraphFormer S24 3-Seed Ens (Primary)",
            "mechanism": "Multi-Modal GNN + Transformer",
            "params": "2,977,797 (1.00x)",
            "loss": s24_ens_metrics["global_v1_reference_loss"],
            "wind_mae": s24_ens_metrics["wind_mae_kt"],
            "wind_bias": s24_ens_metrics["wind_bias_kt"],
            "maj_mae": s24_ens_metrics["major_hurricane_mae_kt"],
            "maj_bias": s24_ens_metrics["major_hurricane_bias_kt"],
            "press_mae": s24_ens_metrics["pressure_mae_hpa"],
            "stage_acc": s24_ens_metrics["balanced_stage_acc_pct"],
            "dv24_mae": s24_ens_metrics["dv_24h_mae_kt"],
            "ri_pr_auc": s24_ens_metrics["ri_pr_auc"],
            "ri_brier": s24_ens_metrics["ri_brier"],
            "track_24h": s24_ens_metrics["track_24h_km"],
            "track_skill": s24_ens_metrics["track_24h_skill_vs_causal_vel_km"],
        },
        {
            "model": "TC-GraphFormer S24 (3 Seeds Mean ± Std)",
            "mechanism": "Multi-Modal GNN + Transformer",
            "params": "2,977,797 (1.00x)",
            "loss": s24_agg["global_v1_reference_loss"],
            "wind_mae": s24_agg["wind_mae_kt"],
            "wind_bias": f"{np.mean([all_metrics[s]['wind_bias_kt'] for s in s24_seeds]):.2f}",
            "maj_mae": s24_agg["major_hurricane_mae_kt"],
            "maj_bias": f"{np.mean([all_metrics[s]['major_hurricane_bias_kt'] for s in s24_seeds]):.2f}",
            "press_mae": s24_agg["pressure_mae_hpa"],
            "stage_acc": s24_agg["balanced_stage_acc_pct"],
            "dv24_mae": s24_agg["dv_24h_mae_kt"],
            "ri_pr_auc": s24_agg["ri_pr_auc"],
            "ri_brier": s24_agg["ri_brier"],
            "track_24h": s24_agg["track_24h_km"],
            "track_skill": s24_agg["track_24h_skill_vs_causal_vel_km"],
        },
        {
            "model": "TC-GraphFormer S24 Ep10 (Seed 42)",
            "mechanism": "Multi-Modal GNN + Transformer",
            "params": "2,977,797 (1.00x)",
            "loss": all_metrics["S24_Seed42_Ep10"]["global_v1_reference_loss"],
            "wind_mae": all_metrics["S24_Seed42_Ep10"]["wind_mae_kt"],
            "wind_bias": all_metrics["S24_Seed42_Ep10"]["wind_bias_kt"],
            "maj_mae": all_metrics["S24_Seed42_Ep10"]["major_hurricane_mae_kt"],
            "maj_bias": all_metrics["S24_Seed42_Ep10"]["major_hurricane_bias_kt"],
            "press_mae": all_metrics["S24_Seed42_Ep10"]["pressure_mae_hpa"],
            "stage_acc": all_metrics["S24_Seed42_Ep10"]["balanced_stage_acc_pct"],
            "dv24_mae": all_metrics["S24_Seed42_Ep10"]["dv_24h_mae_kt"],
            "ri_pr_auc": all_metrics["S24_Seed42_Ep10"]["ri_pr_auc"],
            "ri_brier": all_metrics["S24_Seed42_Ep10"]["ri_brier"],
            "track_24h": all_metrics["S24_Seed42_Ep10"]["track_24h_km"],
            "track_skill": all_metrics["S24_Seed42_Ep10"]["track_24h_skill_vs_causal_vel_km"],
        },
        {
            "model": "TC-GraphFormer S24 Ep7 (VAL Best RI/Comp)",
            "mechanism": "Multi-Modal GNN + Transformer",
            "params": "2,977,797 (1.00x)",
            "loss": all_metrics["S24_Ep7"]["global_v1_reference_loss"],
            "wind_mae": all_metrics["S24_Ep7"]["wind_mae_kt"],
            "wind_bias": all_metrics["S24_Ep7"]["wind_bias_kt"],
            "maj_mae": all_metrics["S24_Ep7"]["major_hurricane_mae_kt"],
            "maj_bias": all_metrics["S24_Ep7"]["major_hurricane_bias_kt"],
            "press_mae": all_metrics["S24_Ep7"]["pressure_mae_hpa"],
            "stage_acc": all_metrics["S24_Ep7"]["balanced_stage_acc_pct"],
            "dv24_mae": all_metrics["S24_Ep7"]["dv_24h_mae_kt"],
            "ri_pr_auc": all_metrics["S24_Ep7"]["ri_pr_auc"],
            "ri_brier": all_metrics["S24_Ep7"]["ri_brier"],
            "track_24h": all_metrics["S24_Ep7"]["track_24h_km"],
            "track_skill": all_metrics["S24_Ep7"]["track_24h_skill_vs_causal_vel_km"],
        },
        {
            "model": "CNNLSTM (3 Seeds Mean ± Std)",
            "mechanism": "CNN Encoders + GAP + 2-Layer LSTM",
            "params": "2,245,508 (0.75x)",
            "loss": cnn_agg["global_v1_reference_loss"],
            "wind_mae": cnn_agg["wind_mae_kt"],
            "wind_bias": f"{np.mean([all_metrics[s]['wind_bias_kt'] for s in cnn_seeds]):.2f}",
            "maj_mae": cnn_agg["major_hurricane_mae_kt"],
            "maj_bias": f"{np.mean([all_metrics[s]['major_hurricane_bias_kt'] for s in cnn_seeds]):.2f}",
            "press_mae": cnn_agg["pressure_mae_hpa"],
            "stage_acc": cnn_agg["balanced_stage_acc_pct"],
            "dv24_mae": cnn_agg["dv_24h_mae_kt"],
            "ri_pr_auc": cnn_agg["ri_pr_auc"],
            "ri_brier": cnn_agg["ri_brier"],
            "track_24h": cnn_agg["track_24h_km"],
            "track_skill": cnn_agg["track_24h_skill_vs_causal_vel_km"],
        },
        {
            "model": "CNNLSTM 3-Seed Ensemble",
            "mechanism": "CNN Encoders + GAP + 2-Layer LSTM",
            "params": "2,245,508 (0.75x)",
            "loss": cnn_ens_metrics["global_v1_reference_loss"],
            "wind_mae": cnn_ens_metrics["wind_mae_kt"],
            "wind_bias": cnn_ens_metrics["wind_bias_kt"],
            "maj_mae": cnn_ens_metrics["major_hurricane_mae_kt"],
            "maj_bias": cnn_ens_metrics["major_hurricane_bias_kt"],
            "press_mae": cnn_ens_metrics["pressure_mae_hpa"],
            "stage_acc": cnn_ens_metrics["balanced_stage_acc_pct"],
            "dv24_mae": cnn_ens_metrics["dv_24h_mae_kt"],
            "ri_pr_auc": cnn_ens_metrics["ri_pr_auc"],
            "ri_brier": cnn_ens_metrics["ri_brier"],
            "track_24h": cnn_ens_metrics["track_24h_km"],
            "track_skill": cnn_ens_metrics["track_24h_skill_vs_causal_vel_km"],
        },
        {
            "model": "ConvLSTM (3 Seeds Mean ± Std)",
            "mechanism": "CNN Encoders + ConvLSTM Cell (32x32)",
            "params": "2,382,980 (0.80x)",
            "loss": conv_agg["global_v1_reference_loss"],
            "wind_mae": conv_agg["wind_mae_kt"],
            "wind_bias": f"{np.mean([all_metrics[s]['wind_bias_kt'] for s in conv_seeds]):.2f}",
            "maj_mae": conv_agg["major_hurricane_mae_kt"],
            "maj_bias": f"{np.mean([all_metrics[s]['major_hurricane_bias_kt'] for s in conv_seeds]):.2f}",
            "press_mae": conv_agg["pressure_mae_hpa"],
            "stage_acc": conv_agg["balanced_stage_acc_pct"],
            "dv24_mae": conv_agg["dv_24h_mae_kt"],
            "ri_pr_auc": conv_agg["ri_pr_auc"],
            "ri_brier": conv_agg["ri_brier"],
            "track_24h": conv_agg["track_24h_km"],
            "track_skill": conv_agg["track_24h_skill_vs_causal_vel_km"],
        },
        {
            "model": "ConvLSTM 3-Seed Ensemble",
            "mechanism": "CNN Encoders + ConvLSTM Cell (32x32)",
            "params": "2,382,980 (0.80x)",
            "loss": conv_ens_metrics["global_v1_reference_loss"],
            "wind_mae": conv_ens_metrics["wind_mae_kt"],
            "wind_bias": conv_ens_metrics["wind_bias_kt"],
            "maj_mae": conv_ens_metrics["major_hurricane_mae_kt"],
            "maj_bias": conv_ens_metrics["major_hurricane_bias_kt"],
            "press_mae": conv_ens_metrics["pressure_mae_hpa"],
            "stage_acc": conv_ens_metrics["balanced_stage_acc_pct"],
            "dv24_mae": conv_ens_metrics["dv_24h_mae_kt"],
            "ri_pr_auc": conv_ens_metrics["ri_pr_auc"],
            "ri_brier": conv_ens_metrics["ri_brier"],
            "track_24h": conv_ens_metrics["track_24h_km"],
            "track_skill": conv_ens_metrics["track_24h_skill_vs_causal_vel_km"],
        },
        {
            "model": "Tabular GBDT (No Imagery)",
            "mechanism": "HistGradientBoosting (17 Causal Features)",
            "params": "Tree Ensemble",
            "loss": "N/A",
            "wind_mae": f"{gbdt_metrics['wind_mae_kt']}",
            "wind_bias": f"{gbdt_metrics['wind_bias_kt']}",
            "maj_mae": f"{gbdt_metrics['major_hurricane_mae_kt']}",
            "maj_bias": f"{gbdt_metrics['major_hurricane_bias_kt']}",
            "press_mae": f"{gbdt_metrics['pressure_mae_hpa']}",
            "stage_acc": "N/A",
            "dv24_mae": f"{gbdt_metrics['dv_24h_mae_kt']}",
            "ri_pr_auc": f"{gbdt_metrics['ri_pr_auc']}",
            "ri_brier": f"{gbdt_metrics['ri_brier']}",
            "track_24h": f"{gbdt_metrics['track_24h_km']}",
            "track_skill": f"{gbdt_metrics['track_24h_skill_vs_causal_vel_km']}",
        },
        {
            "model": "Climatology Baseline",
            "mechanism": "Historical Training Mean",
            "params": "0 (Statistical)",
            "loss": "N/A",
            "wind_mae": f"{clim_metrics['wind_mae_kt']}",
            "wind_bias": f"{clim_metrics['wind_bias_kt']}",
            "maj_mae": f"{clim_metrics['major_hurricane_mae_kt']}",
            "maj_bias": f"{clim_metrics['major_hurricane_bias_kt']}",
            "press_mae": f"{clim_metrics['pressure_mae_hpa']}",
            "stage_acc": f"{clim_metrics['balanced_stage_acc_pct']}",
            "dv24_mae": f"{clim_metrics['dv_24h_mae_kt']}",
            "ri_pr_auc": f"{clim_metrics['ri_pr_auc']}",
            "ri_brier": f"{clim_metrics['ri_brier']}",
            "track_24h": f"{clim_metrics['track_24h_km']}",
            "track_skill": f"{clim_metrics['track_24h_skill_vs_causal_vel_km']}",
        },
        {
            "model": "Persistence Baseline",
            "mechanism": "Lag-1 State Carryover (Stationary Track)",
            "params": "0 (Statistical)",
            "loss": "N/A",
            "wind_mae": f"{pers_metrics['wind_mae_kt']}",
            "wind_bias": f"{pers_metrics['wind_bias_kt']}",
            "maj_mae": f"{pers_metrics['major_hurricane_mae_kt']}",
            "maj_bias": f"{pers_metrics['major_hurricane_bias_kt']}",
            "press_mae": f"{pers_metrics['pressure_mae_hpa']}",
            "stage_acc": f"{pers_metrics['balanced_stage_acc_pct']}",
            "dv24_mae": f"{pers_metrics['dv_24h_mae_kt']}",
            "ri_pr_auc": f"{pers_metrics['ri_pr_auc']}",
            "ri_brier": f"{pers_metrics['ri_brier']}",
            "track_24h": f"{pers_metrics['track_24h_km']}",
            "track_skill": f"{pers_metrics['track_24h_skill_vs_causal_vel_km']}",
        },
        {
            "model": "Causal Velocity Track Baseline",
            "mechanism": "Causal translation vector projection",
            "params": "0 (Kinematic)",
            "loss": "N/A",
            "wind_mae": "N/A",
            "wind_bias": "N/A",
            "maj_mae": "N/A",
            "maj_bias": "N/A",
            "press_mae": "N/A",
            "stage_acc": "N/A",
            "dv24_mae": "N/A",
            "ri_pr_auc": "N/A",
            "ri_brier": "N/A",
            "track_24h": f"{pers_metrics['track_24h_causal_vel_baseline_km']}",
            "track_skill": "0.00 (Ref)",
        },
    ]

    summary_df = pd.DataFrame(table_rows)
    summary_csv = OUTPUT_DIR / "test_benchmark_table.csv"
    summary_df.to_csv(summary_csv, index=False)
    summary_df.to_csv(REPORTS_FINAL_DIR / "final_test_benchmark.csv", index=False)

    summary_json = {
        "benchmark_partition": "FINAL_TEST",
        "n_storms": 17,
        "n_observations": len(ref_preds["sample_ids"]),
        "models": all_metrics,
        "seed_aggregations": {
            "S24": s24_agg,
            "CNNLSTM": cnn_agg,
            "ConvLSTM": conv_agg,
        },
        "table_rows": table_rows,
    }
    with open(OUTPUT_DIR / "test_benchmark_summary.json", "w") as f:
        json.dump(summary_json, f, indent=2)
    with open(REPORTS_FINAL_DIR / "final_test_benchmark.json", "w") as f:
        json.dump(summary_json, f, indent=2)

    print("\n" + "=" * 80)
    print(f"BENCHMARK COMPLETE! Saved results to {summary_csv}")
    print("=" * 80, flush=True)


if __name__ == "__main__":
    run_final_test_benchmark()

