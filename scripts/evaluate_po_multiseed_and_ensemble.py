"""
Post-Training Evaluation & 3-Seed Ensemble for exp_s24 with encode_present_only: true.
Evaluates Seed 44, builds 3-seed present-only ensemble, computes paired storm-cluster bootstrap
vs baseline 3-seed ensemble, and outputs full comparison tables.
"""

import os
import sys
import json
import time
from pathlib import Path
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.canonical_eval import (
    evaluate,
    storm_bootstrap,
    save_canonical_predictions_npz,
    _compute_resample_metrics,
)
from src.training.losses import MultiTaskLoss

CANONICAL_DIR = REPO_ROOT / "reports/canonical"
PHASE_DIR = REPO_ROOT / "reports/phase2e4_100gb"
CKPT_PO44 = REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24_present_only_seed44/best_checkpoint.pt"


def compute_ensemble_predictions(preds_list: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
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
    v1_global_loss = total_loss.item()

    rel_wind = round(m["wind_mae_kt"], 2) / 24.71
    rel_press = round(m["pressure_mae_hpa"], 2) / 18.92
    rel_stage = (100.0 - round(m["stage_acc_pct"], 2)) / 78.05
    rel_dv = float(np.mean([round(m[f"dv_{h}h_mae_kt"], 2) for h in [6, 12, 18, 24]])) / 8.1075
    rel_ri = 0.5 * ((1.0 - round(m["ri_pr_auc"], 4)) / 0.9564 + (round(m["ri_brier"], 4) / 0.0550))
    track_maes = []
    for h_idx, h in enumerate([6, 12, 18, 24]):
        m_tr = ens_preds["tr_mask"][:, h_idx].astype(bool)
        track_maes.append(float(np.mean(ens_preds["track_err_nn"][m_tr, h_idx])))
    rel_track = float(np.mean([round(x, 2) for x in track_maes])) / 119.2525
    val_mt_rel_err = float((rel_wind + rel_press + rel_stage + rel_dv + rel_ri + rel_track) / 6.0)

    task_losses_raw = {}
    task_losses_weighted = {}
    for t_key, w_val in loss_fn.task_weights.items():
        u_key = f"unreduced_loss_{t_key}"
        c_key = "valid_track_components_count" if t_key == "track" else f"valid_{t_key}_count"
        cnt = float(loss_dict[c_key])
        raw_t = float(loss_dict[u_key]) / max(1.0, cnt) if cnt > 0 else 0.0
        task_losses_raw[f"loss_{t_key}"] = round(raw_t, 4)
        task_losses_weighted[f"weighted_loss_{t_key}"] = round(raw_t * float(w_val), 4)

    res = {
        "global_v1_reference_loss": round(v1_global_loss, 4),
        "val_mt_rel_err": round(val_mt_rel_err, 4),
        "wind_mae_kt": round(m["wind_mae_kt"], 2),
        "wind_bias_kt": round(m["wind_bias_kt"], 2),
        "major_hurricane_mae_kt": round(m["major_hurricane_mae_kt"], 2),
        "major_hurricane_bias_kt": round(m["major_hurricane_bias_kt"], 2),
        "pressure_mae_hpa": round(m["pressure_mae_hpa"], 2),
        "stage_acc_pct": round(m["stage_acc_pct"], 2),
        "balanced_stage_acc_pct": round(m["balanced_stage_acc_pct"], 2),
        "dv_6h_mae_kt": round(m["dv_6h_mae_kt"], 2),
        "dv_12h_mae_kt": round(m["dv_12h_mae_kt"], 2),
        "dv_18h_mae_kt": round(m["dv_18h_mae_kt"], 2),
        "dv_24h_mae_kt": round(m["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(m["ri_pr_auc"], 4),
        "ri_brier": round(m["ri_brier"], 4),
        "track_24h_km": round(m["track_24h_km"], 2),
        "track_24h_skill_vs_causal_vel_km": round(m["track_24h_skill_vs_causal_vel_km"], 2),
        "task_losses_raw": task_losses_raw,
        "task_losses_weighted": task_losses_weighted,
    }
    return res


def run_pipeline():
    print("=" * 80)
    print("STEP 2-4: EVALUATION & ENSEMBLE FOR EXP_S24 ENCODE_PRESENT_ONLY")
    print("=" * 80)

    pred_path_44 = CANONICAL_DIR / "s24_present_only_seed44_val_predictions.npz"
    if pred_path_44.exists():
        print(f"Loading existing Seed 44 predictions from {pred_path_44}...")
        preds_po44 = dict(np.load(pred_path_44))
    else:
        print("\n[1] Evaluating S24 Present-Only Seed 44 on VAL...")
        res_po44 = evaluate(CKPT_PO44, split="val")
        save_canonical_predictions_npz(res_po44, pred_path_44)
        metrics_po44 = {k: v for k, v in res_po44.items() if k not in ("predictions", "per_storm_table")}
        with open(CANONICAL_DIR / "s24_present_only_seed44_val_metrics.json", "w") as f:
            json.dump(metrics_po44, f, indent=2)
        preds_po44 = res_po44["predictions"]

    # 2. Load all 3 Present-Only seeds
    preds_po42 = dict(np.load(CANONICAL_DIR / "s24_present_only_seed42_val_predictions.npz"))
    preds_po43 = dict(np.load(CANONICAL_DIR / "s24_present_only_seed43_val_predictions.npz"))

    # 3. Build 3-Seed Present-Only Ensemble
    print("\n[2] Building 3-Seed Present-Only Ensemble...")
    ens_po_preds = compute_ensemble_predictions([preds_po42, preds_po43, preds_po44])
    ens_po_metrics = evaluate_ensemble_metrics(ens_po_preds)
    np.savez_compressed(CANONICAL_DIR / "ensemble_s24_present_only_3seeds_val_predictions.npz", **ens_po_preds)
    with open(CANONICAL_DIR / "ensemble_s24_present_only_3seeds_val_metrics.json", "w") as f:
        json.dump(ens_po_metrics, f, indent=2)

    # 4. Load Baseline 3-Seed Ensemble
    print("\n[3] Loading Baseline 3-Seed Ensemble & Bootstrapping vs Present-Only Ensemble...")
    base_ens_preds = dict(np.load(CANONICAL_DIR / "ensemble_s24_3seeds_val_predictions.npz"))

    # Paired storm-cluster bootstrap (N=2000, seed 0): Present-Only Ensemble vs Baseline Ensemble
    boot = storm_bootstrap(ens_po_preds, base_ens_preds, n=2000, seed=0)
    with open(CANONICAL_DIR / "s24_present_only_ensemble_vs_baseline_ensemble_bootstrap.json", "w") as f:
        json.dump(boot, f, indent=2)

    print("\n[DONE] Pipeline completed successfully!")


if __name__ == "__main__":
    run_pipeline()

