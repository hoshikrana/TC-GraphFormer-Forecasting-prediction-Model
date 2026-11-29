"""
Canonical Evaluation & Paired Seed Comparison for encode_present_only:
- Evaluates best checkpoints for seed 42 and seed 43 with canonical_eval.evaluate
- Saves canonical prediction .npz files
- Computes epoch-to-epoch VAL loss variance
- Computes paired storm cluster bootstrap against baseline S24 runs
- Compares against the S24 seed noise yardstick (16.76 +/- 0.67) and checks guardrails (Major MAE <= 8.18 kt).
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.canonical_eval import evaluate, storm_bootstrap, save_canonical_predictions_npz

CANONICAL_DIR = REPO_ROOT / "reports/canonical"
REPORTS_DIR = REPO_ROOT / "reports/phase2e4_100gb"
CKPT_DIR_42 = REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24_present_only_seed42"
CKPT_DIR_43 = REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24_present_only_seed43"

BEST_CKPT_42 = CKPT_DIR_42 / "best_checkpoint.pt"
BEST_CKPT_43 = CKPT_DIR_43 / "best_checkpoint.pt"


def compute_epoch_val_loss_variance(history_or_csv_path):
    if isinstance(history_or_csv_path, (str, Path)) and os.path.exists(str(history_or_csv_path)):
        df = pd.read_csv(str(history_or_csv_path))
        col = "val_loss_global" if "val_loss_global" in df.columns else ("val_eval_loss_global" if "val_eval_loss_global" in df.columns else ("val_loss" if "val_loss" in df.columns else None))
        if col:
            losses = df[col].dropna().values
            return float(np.var(losses, ddof=1)), float(np.std(losses, ddof=1)), len(losses), losses
    elif isinstance(history_or_csv_path, list):
        losses = [float(h.get("val_loss_global", h.get("val_eval_loss_global", h.get("val_loss")))) for h in history_or_csv_path if ("val_loss_global" in h or "val_eval_loss_global" in h or "val_loss" in h)]
        return float(np.var(losses, ddof=1)), float(np.std(losses, ddof=1)), len(losses), np.array(losses)
    return float("nan"), float("nan"), 0, np.array([])


def main():
    print("==================================================================")
    print("STEP 3: CANONICAL EVALUATION OF S24 WITH ENCODE_PRESENT_ONLY=TRUE")
    print("==================================================================")

    # 1. Evaluate Seed 42
    print(f"\n[1/4] Running canonical_eval on S24 Present-Only Seed 42...")
    res_42 = evaluate(BEST_CKPT_42, split="val")
    save_canonical_predictions_npz(res_42, CANONICAL_DIR / "s24_present_only_seed42_val_predictions.npz")
    print(f"  Seed 42 Best Ep {res_42['epoch']}: GlobalLoss = {res_42['global_v1_reference_loss']:.4f} | "
          f"Wind MAE = {res_42['wind_mae_kt']:.2f} kt (Bias: {res_42['wind_bias_kt']:+.2f}) | "
          f"Major MAE = {res_42['major_hurricane_mae_kt']:.2f} kt (Bias: {res_42['major_hurricane_bias_kt']:+.2f}) | "
          f"MT_REL_ERR = {res_42['val_mt_rel_err']:.4f}")

    # 2. Evaluate Seed 43
    print(f"\n[2/4] Running canonical_eval on S24 Present-Only Seed 43...")
    res_43 = evaluate(BEST_CKPT_43, split="val")
    save_canonical_predictions_npz(res_43, CANONICAL_DIR / "s24_present_only_seed43_val_predictions.npz")
    print(f"  Seed 43 Best Ep {res_43['epoch']}: GlobalLoss = {res_43['global_v1_reference_loss']:.4f} | "
          f"Wind MAE = {res_43['wind_mae_kt']:.2f} kt (Bias: {res_43['wind_bias_kt']:+.2f}) | "
          f"Major MAE = {res_43['major_hurricane_mae_kt']:.2f} kt (Bias: {res_43['major_hurricane_bias_kt']:+.2f}) | "
          f"MT_REL_ERR = {res_43['val_mt_rel_err']:.4f}")

    # 3. Epoch-to-epoch VAL loss variance
    print(f"\n[3/4] Computing epoch-to-epoch VAL loss variance...")
    # Baseline S24 Seed 42
    with open(REPORTS_DIR / "exp_s24_longer_schedule_summary.json", "r") as f:
        s24_s42_hist = json.load(f)["history"]
    base_var_42, base_std_42, n_base_42, base_losses_42 = compute_epoch_val_loss_variance(s24_s42_hist)

    # Baseline S24 Seed 43
    base_var_43, base_std_43, n_base_43, base_losses_43 = compute_epoch_val_loss_variance(REPORTS_DIR / "exp_s24_seed43_epochs.csv")

    # Present-Only Seed 42
    po_var_42, po_std_42, n_po_42, po_losses_42 = compute_epoch_val_loss_variance(REPORTS_DIR / "exp_s24_present_only_seed42_epochs.csv")

    # Present-Only Seed 43
    po_var_43, po_std_43, n_po_43, po_losses_43 = compute_epoch_val_loss_variance(REPORTS_DIR / "exp_s24_present_only_seed43_epochs.csv")

    print(f"  Epoch-to-epoch VAL Loss Variance:")
    print(f"    - Baseline Seed 42: Var = {base_var_42:.4f} (Std = {base_std_42:.4f}, N = {n_base_42})")
    print(f"    - Present  Seed 42: Var = {po_var_42:.4f} (Std = {po_std_42:.4f}, N = {n_po_42})")
    print(f"    - Baseline Seed 43: Var = {base_var_43:.4f} (Std = {base_std_43:.4f}, N = {n_base_43})")
    print(f"    - Present  Seed 43: Var = {po_var_43:.4f} (Std = {po_std_43:.4f}, N = {n_po_43})")

    # 4. Paired Storm Bootstrap
    print(f"\n[4/4] Computing Paired Storm-Cluster Bootstrap (n=2000, seed=0)...")
    base_preds_42 = dict(np.load(CANONICAL_DIR / "s24_ep10_val_predictions.npz"))
    base_preds_43 = dict(np.load(CANONICAL_DIR / "s24_seed43_val_predictions.npz"))

    po_preds_42 = res_42["predictions"]
    po_preds_43 = res_43["predictions"]

    boot_42 = storm_bootstrap(po_preds_42, base_preds_42, n=2000, seed=0)
    boot_43 = storm_bootstrap(po_preds_43, base_preds_43, n=2000, seed=0)

    # 5. Paired Seed Summary Table
    # S24 noise yardstick: loss 16.76 +/- 0.67
    mean_po_loss = np.mean([res_42["global_v1_reference_loss"], res_43["global_v1_reference_loss"]])
    std_po_loss = np.std([res_42["global_v1_reference_loss"], res_43["global_v1_reference_loss"]], ddof=1)
    
    mean_po_wind = np.mean([res_42["wind_mae_kt"], res_43["wind_mae_kt"]])
    mean_po_major = np.mean([res_42["major_hurricane_mae_kt"], res_43["major_hurricane_mae_kt"]])

    # Base S24 42 & 43
    base_loss_42 = 15.9896
    base_loss_43 = 17.0634
    base_wind_42 = 6.85
    base_wind_43 = 7.60
    base_major_42 = 7.68
    base_major_43 = 8.21

    print("\n" + "=" * 95)
    print("PAIRED SEED COMPARISON: S24 BASELINE vs S24 ENCODE_PRESENT_ONLY")
    print("=" * 95)
    print(f"{'Metric':<25} | {'Baseline (Seed 42)':<18} | {'Present (Seed 42)':<18} | {'Delta (PO - Base)':<18}")
    print("-" * 95)
    print(f"{'Global V1 Loss':<25} | {base_loss_42:<18.4f} | {res_42['global_v1_reference_loss']:<18.4f} | {res_42['global_v1_reference_loss'] - base_loss_42:<+18.4f}")
    print(f"{'Wind MAE (kt)':<25} | {base_wind_42:<18.2f} | {res_42['wind_mae_kt']:<18.2f} | {res_42['wind_mae_kt'] - base_wind_42:<+18.2f}")
    print(f"{'Major MAE (kt)':<25} | {base_major_42:<18.2f} | {res_42['major_hurricane_mae_kt']:<18.2f} | {res_42['major_hurricane_mae_kt'] - base_major_42:<+18.2f}")
    print(f"{'VAL MT REL ERR':<25} | {0.5646:<18.4f} | {res_42['val_mt_rel_err']:<18.4f} | {res_42['val_mt_rel_err'] - 0.5646:<+18.4f}")
    print(f"{'Epoch-to-epoch Std':<25} | {base_std_42:<18.4f} | {po_std_42:<18.4f} | {po_std_42 - base_std_42:<+18.4f}")

    print("\n" + "-" * 95)
    print(f"{'Metric':<25} | {'Baseline (Seed 43)':<18} | {'Present (Seed 43)':<18} | {'Delta (PO - Base)':<18}")
    print("-" * 95)
    print(f"{'Global V1 Loss':<25} | {base_loss_43:<18.4f} | {res_43['global_v1_reference_loss']:<18.4f} | {res_43['global_v1_reference_loss'] - base_loss_43:<+18.4f}")
    print(f"{'Wind MAE (kt)':<25} | {base_wind_43:<18.2f} | {res_43['wind_mae_kt']:<18.2f} | {res_43['wind_mae_kt'] - base_wind_43:<+18.2f}")
    print(f"{'Major MAE (kt)':<25} | {base_major_43:<18.2f} | {res_43['major_hurricane_mae_kt']:<18.2f} | {res_43['major_hurricane_mae_kt'] - base_major_43:<+18.2f}")
    print(f"{'VAL MT REL ERR':<25} | {0.5894:<18.4f} | {res_43['val_mt_rel_err']:<18.4f} | {res_43['val_mt_rel_err'] - 0.5894:<+18.4f}")
    print(f"{'Epoch-to-epoch Std':<25} | {base_std_43:<18.4f} | {po_std_43:<18.4f} | {po_std_43 - base_std_43:<+18.4f}")

    print("\n" + "=" * 95)
    print("NOISE YARDSTICK & GUARDRAIL DECISION CRITERIA")
    print("=" * 95)
    print(f"S24 Baseline Seed Spread (Noise Yardstick) : Loss = 16.76 +/- 0.67 (Spread: [15.99, 17.23])")
    print(f"S24 Present-Only Seed Mean +/- Std         : Loss = {mean_po_loss:.4f} +/- {std_po_loss:.4f} ([{res_43['global_v1_reference_loss']:.4f}, {res_42['global_v1_reference_loss']:.4f}])")
    print(f"Paired Deltas (Present - Baseline):")
    print(f"  - Seed 42: Loss {res_42['global_v1_reference_loss'] - base_loss_42:+.4f} | Major MAE {res_42['major_hurricane_mae_kt'] - base_major_42:+.2f} kt")
    print(f"  - Seed 43: Loss {res_43['global_v1_reference_loss'] - base_loss_43:+.4f} | Major MAE {res_43['major_hurricane_mae_kt'] - base_major_43:+.2f} kt")
    print(f"Guardrail Check (Major MAE <= 8.18 kt):")
    print(f"  - Seed 42 Major MAE = {res_42['major_hurricane_mae_kt']:.2f} kt <= 8.18 kt: {'PASS' if res_42['major_hurricane_mae_kt'] <= 8.18 else 'FAIL'}")
    print(f"  - Seed 43 Major MAE = {res_43['major_hurricane_mae_kt']:.2f} kt <= 8.18 kt: {'PASS' if res_43['major_hurricane_mae_kt'] <= 8.18 else 'FAIL'}")

    comparison_payload = {
        "s24_noise_yardstick": {"loss_mean": 16.7595, "loss_std": 0.6717},
        "present_only_seed42": {
            "epoch": res_42["epoch"],
            "global_v1_loss": res_42["global_v1_reference_loss"],
            "val_mt_rel_err": res_42["val_mt_rel_err"],
            "wind_mae_kt": res_42["wind_mae_kt"],
            "wind_bias_kt": res_42["wind_bias_kt"],
            "major_mae_kt": res_42["major_hurricane_mae_kt"],
            "major_bias_kt": res_42["major_hurricane_bias_kt"],
            "epoch_loss_variance": po_var_42,
            "epoch_loss_std": po_std_42,
            "paired_delta_vs_base_s42": {
                "loss_delta": res_42["global_v1_reference_loss"] - base_loss_42,
                "wind_mae_delta": res_42["wind_mae_kt"] - base_wind_42,
                "major_mae_delta": res_42["major_hurricane_mae_kt"] - base_major_42,
            },
            "bootstrap_vs_base_s42": boot_42,
        },
        "present_only_seed43": {
            "epoch": res_43["epoch"],
            "global_v1_loss": res_43["global_v1_reference_loss"],
            "val_mt_rel_err": res_43["val_mt_rel_err"],
            "wind_mae_kt": res_43["wind_mae_kt"],
            "wind_bias_kt": res_43["wind_bias_kt"],
            "major_mae_kt": res_43["major_hurricane_mae_kt"],
            "major_bias_kt": res_43["major_hurricane_bias_kt"],
            "epoch_loss_variance": po_var_43,
            "epoch_loss_std": po_std_43,
            "paired_delta_vs_base_s43": {
                "loss_delta": res_43["global_v1_reference_loss"] - base_loss_43,
                "wind_mae_delta": res_43["wind_mae_kt"] - base_wind_43,
                "major_mae_delta": res_43["major_hurricane_mae_kt"] - base_major_43,
            },
            "bootstrap_vs_base_s43": boot_43,
        },
    }

    out_json = CANONICAL_DIR / "s24_present_only_comparison.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(comparison_payload, f, indent=2)
    print(f"\n[OK] Comparison summary saved to: {out_json}")


if __name__ == "__main__":
    main()

