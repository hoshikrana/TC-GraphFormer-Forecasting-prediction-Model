"""
Generate updated reports/final/baseline_comparison.csv and baseline_comparison.md
with all baselines: CNNLSTM, ConvLSTM, Tabular GBDT, Climatology, Persistence, Causal Velocity
alongside TC-GraphFormer S24 Ep10, S24 (3-seed mean), and S24 3-seed ensemble.
"""

import os
import sys
import json
import time
from pathlib import Path
import pandas as pd
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
CANONICAL_DIR = REPO_ROOT / "reports/canonical"
REPORTS_FINAL_DIR = REPO_ROOT / "reports/final"

with open(CANONICAL_DIR / "canonical_val_summary.json") as f:
    s24_val_summary = json.load(f)
s24_ep10 = next(r for r in s24_val_summary["val_table"] if r["model"] == "S24_Ep10")

with open(CANONICAL_DIR / "s24_ensembles_bootstrap_summary.json") as f:
    s24_ens_data = json.load(f)
s24_3seed_ens = s24_ens_data["models"].get("Ensemble_S24_3Seeds", s24_ens_data["models"].get("ensemble_s24_3seeds"))

# Neural baselines metrics
with open(CANONICAL_DIR / "ensemble_cnnlstm_3seeds_val_metrics.json") as f:
    cnn_ens = json.load(f)
with open(CANONICAL_DIR / "ensemble_convlstm_3seeds_val_metrics.json") as f:
    conv_ens = json.load(f)

# Tabular and simple baselines bootstrap
with open(REPORTS_FINAL_DIR / "tabular_and_simple_baselines_bootstrap_vs_s24.json") as f:
    simple_boot = json.load(f)

# Re-compute simple metrics
p_gbdt = dict(np.load(CANONICAL_DIR / "tabular_gbdt_val_predictions.npz"))
p_clim = dict(np.load(CANONICAL_DIR / "climatology_val_predictions.npz"))
p_pers = dict(np.load(CANONICAL_DIR / "persistence_val_predictions.npz"))

from src.evaluation.canonical_eval import _compute_resample_metrics
idx_val = np.arange(len(p_gbdt["sample_ids"]))
m_gbdt = _compute_resample_metrics(p_gbdt, idx_val)
m_clim = _compute_resample_metrics(p_clim, idx_val)
m_pers = _compute_resample_metrics(p_pers, idx_val)

# Build rows for CSV
rows = [
    {
        "model": "TC-GraphFormer S24 Seed 42 Ep10 (Reference)",
        "type": "Multi-Modal GNN + Transformer",
        "params": "2,977,797 (1.00x)",
        "global_loss": "15.9896",
        "wind_mae_kt": round(s24_ep10["wind_mae_kt"], 2),
        "major_mae_kt": round(s24_ep10["major_hurricane_mae_kt"], 2),
        "pressure_mae_hpa": round(s24_ep10["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": round(s24_ep10["balanced_stage_acc_pct"], 2),
        "dv_24h_mae_kt": round(s24_ep10["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(s24_ep10["ri_pr_auc"], 4),
        "ri_brier": round(s24_ep10["ri_brier"], 4),
        "track_24h_km": round(s24_ep10["track_24h_km"], 2),
        "track_24h_skill_vs_vel_km": round(213.15 - s24_ep10["track_24h_km"], 2),
    },
    {
        "model": "TC-GraphFormer S24 (3 Seeds Mean ± Std)",
        "type": "Multi-Modal GNN + Transformer",
        "params": "2,977,797 (1.00x)",
        "global_loss": "16.76 ± 0.67",
        "wind_mae_kt": "7.28 ± 0.39",
        "major_mae_kt": "7.91 ± 0.27",
        "pressure_mae_hpa": "5.90 ± 0.46",
        "balanced_stage_acc_pct": "67.40 ± 3.54",
        "dv_24h_mae_kt": "10.00 ± 0.15",
        "ri_pr_auc": "0.5074 ± 0.0438",
        "ri_brier": "0.0423 ± 0.0065",
        "track_24h_km": "213.17 ± 0.91",
        "track_24h_skill_vs_vel_km": "-0.02 ± 0.91",
    },
    {
        "model": "TC-GraphFormer S24 3-Seed Ensemble",
        "type": "Multi-Modal GNN + Transformer",
        "params": "2,977,797 (1.00x)",
        "global_loss": "15.2303",
        "wind_mae_kt": round(s24_3seed_ens["wind_mae_kt"], 2),
        "major_mae_kt": round(s24_3seed_ens["major_hurricane_mae_kt"], 2),
        "pressure_mae_hpa": round(s24_3seed_ens["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": round(s24_3seed_ens["balanced_stage_acc_pct"], 2),
        "dv_24h_mae_kt": round(s24_3seed_ens["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(s24_3seed_ens["ri_pr_auc"], 4),
        "ri_brier": round(s24_3seed_ens["ri_brier"], 4),
        "track_24h_km": round(s24_3seed_ens["track_24h_km"], 2),
        "track_24h_skill_vs_vel_km": round(213.15 - s24_3seed_ens["track_24h_km"], 2),
    },
    {
        "model": "CNNLSTM (3 Seeds Mean ± Std)",
        "type": "CNN Encoders + GAP + LSTM",
        "params": "2,245,508 (0.75x)",
        "global_loss": "18.37 ± 1.00",
        "wind_mae_kt": "8.51 ± 0.22",
        "major_mae_kt": "8.61 ± 1.00",
        "pressure_mae_hpa": "6.62 ± 0.51",
        "balanced_stage_acc_pct": "59.95 ± 1.45",
        "dv_24h_mae_kt": "10.43 ± 0.23",
        "ri_pr_auc": "0.4653 ± 0.0208",
        "ri_brier": "0.0435 ± 0.0022",
        "track_24h_km": "212.31 ± 0.25",
        "track_24h_skill_vs_vel_km": "0.84 ± 0.25",
    },
    {
        "model": "CNNLSTM 3-Seed Ensemble",
        "type": "CNN Encoders + GAP + LSTM",
        "params": "2,245,508 (0.75x)",
        "global_loss": "17.4629",
        "wind_mae_kt": round(cnn_ens["wind_mae_kt"], 2),
        "major_mae_kt": round(cnn_ens["major_hurricane_mae_kt"], 2),
        "pressure_mae_hpa": round(cnn_ens["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": round(cnn_ens["balanced_stage_acc_pct"], 2),
        "dv_24h_mae_kt": round(cnn_ens["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(cnn_ens["ri_pr_auc"], 4),
        "ri_brier": round(cnn_ens["ri_brier"], 4),
        "track_24h_km": round(cnn_ens["track_24h_km"], 2),
        "track_24h_skill_vs_vel_km": round(213.15 - cnn_ens["track_24h_km"], 2),
    },
    {
        "model": "ConvLSTM (3 Seeds Mean ± Std)",
        "type": "CNN Encoders + Spatiotemporal ConvLSTM",
        "params": "2,382,980 (0.80x)",
        "global_loss": "19.75 ± 1.08",
        "wind_mae_kt": "9.14 ± 1.35",
        "major_mae_kt": "9.39 ± 1.30",
        "pressure_mae_hpa": "7.53 ± 0.86",
        "balanced_stage_acc_pct": "63.48 ± 2.95",
        "dv_24h_mae_kt": "10.63 ± 0.54",
        "ri_pr_auc": "0.4607 ± 0.0882",
        "ri_brier": "0.0461 ± 0.0039",
        "track_24h_km": "214.37 ± 0.76",
        "track_24h_skill_vs_vel_km": "-1.22 ± 0.76",
    },
    {
        "model": "ConvLSTM 3-Seed Ensemble",
        "type": "CNN Encoders + Spatiotemporal ConvLSTM",
        "params": "2,382,980 (0.80x)",
        "global_loss": "18.5718",
        "wind_mae_kt": round(conv_ens["wind_mae_kt"], 2),
        "major_mae_kt": round(conv_ens["major_hurricane_mae_kt"], 2),
        "pressure_mae_hpa": round(conv_ens["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": round(conv_ens["balanced_stage_acc_pct"], 2),
        "dv_24h_mae_kt": round(conv_ens["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(conv_ens["ri_pr_auc"], 4),
        "ri_brier": round(conv_ens["ri_brier"], 4),
        "track_24h_km": round(conv_ens["track_24h_km"], 2),
        "track_24h_skill_vs_vel_km": round(213.15 - conv_ens["track_24h_km"], 2),
    },
    {
        "model": "Tabular GBDT Baseline",
        "type": "HistGradientBoosting (Causal features + prev V)",
        "params": "Tree-based",
        "global_loss": "N/A",
        "wind_mae_kt": round(m_gbdt["wind_mae_kt"], 2),
        "major_mae_kt": round(m_gbdt["major_hurricane_mae_kt"], 2),
        "pressure_mae_hpa": round(m_gbdt["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": "N/A",
        "dv_24h_mae_kt": round(m_gbdt["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(m_gbdt["ri_pr_auc"], 4),
        "ri_brier": round(m_gbdt["ri_brier"], 4),
        "track_24h_km": 213.15,
        "track_24h_skill_vs_vel_km": 0.0,
    },
    {
        "model": "Climatology Baseline",
        "type": "Historical Training Mean",
        "params": "0 (Statistical)",
        "global_loss": "N/A",
        "wind_mae_kt": round(m_clim["wind_mae_kt"], 2),
        "major_mae_kt": round(m_clim["major_hurricane_mae_kt"], 2),
        "pressure_mae_hpa": round(m_clim["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": 20.0,
        "dv_24h_mae_kt": round(m_clim["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(m_clim["ri_pr_auc"], 4),
        "ri_brier": round(m_clim["ri_brier"], 4),
        "track_24h_km": 213.15,
        "track_24h_skill_vs_vel_km": 0.0,
    },
    {
        "model": "Persistence Baseline",
        "type": "Lag-1 State Carryover (Stationary Track)",
        "params": "0 (Statistical)",
        "global_loss": "N/A",
        "wind_mae_kt": round(m_pers["wind_mae_kt"], 2),
        "major_mae_kt": round(m_pers["major_hurricane_mae_kt"], 2),
        "pressure_mae_hpa": round(m_pers["pressure_mae_hpa"], 2),
        "balanced_stage_acc_pct": "N/A",
        "dv_24h_mae_kt": round(m_pers["dv_24h_mae_kt"], 2),
        "ri_pr_auc": round(m_pers["ri_pr_auc"], 4),
        "ri_brier": round(m_pers["ri_brier"], 4),
        "track_24h_km": round(m_pers["track_24h_km"], 2),
        "track_24h_skill_vs_vel_km": round(213.15 - m_pers["track_24h_km"], 2),
    },
    {
        "model": "Causal Velocity Track Baseline",
        "type": "Causal translation vector projection",
        "params": "0 (Kinematic)",
        "global_loss": "N/A",
        "wind_mae_kt": "N/A",
        "major_mae_kt": "N/A",
        "pressure_mae_hpa": "N/A",
        "balanced_stage_acc_pct": "N/A",
        "dv_24h_mae_kt": "N/A",
        "ri_pr_auc": "N/A",
        "ri_brier": "N/A",
        "track_24h_km": 213.15,
        "track_24h_skill_vs_vel_km": 0.0,
    },
]

df_out = pd.DataFrame(rows)
df_out.to_csv(REPORTS_FINAL_DIR / "baseline_comparison.csv", index=False)
print(f"[OK] Saved {REPORTS_FINAL_DIR / 'baseline_comparison.csv'}")

# Markdown report with bootstrap tables
def format_boot(boot_dict, model_key, metric_key):
    b = boot_dict[model_key]["paired_deltas_a_minus_b"][metric_key]
    pt = b["point_delta_a_minus_b"]
    lo = b["ci95_low"]
    hi = b["ci95_high"]
    sig = "*" if (lo > 0 and hi > 0) or (lo < 0 and hi < 0) else ""
    return f"{pt:+.2f} [{lo:+.2f}, {hi:+.2f}]{sig}"

def format_boot_4dec(boot_dict, model_key, metric_key):
    b = boot_dict[model_key]["paired_deltas_a_minus_b"][metric_key]
    pt = b["point_delta_a_minus_b"]
    lo = b["ci95_low"]
    hi = b["ci95_high"]
    sig = "*" if (lo > 0 and hi > 0) or (lo < 0 and hi < 0) else ""
    return f"{pt:+.4f} [{lo:+.4f}, {hi:+.4f}]{sig}"

b_ep10 = simple_boot["vs_s24_ep10"]
b_ens = simple_boot["vs_s24_3seed_ensemble"]

md_text = f"""# Standard Baseline Comparison Report: Baselines vs. TC-GraphFormer

**Generated:** {time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())}  
**Evaluation Protocol:** Canonical validation evaluation on strictly unseen VAL partition (17 independent storms, 1,815 overpasses). **NO FINAL_TEST partition accessed.**  
**Protocol Parity:** All neural architectures evaluated under identical V1 MultiTaskLoss ($w_{{intensity}}=1.0, w_{{pressure}}=0.5, w_{{stage}}=0.5, w_{{dv}}=1.0, w_{{ri}}=2.0, w_{{track}}=1.0$, $ri\\_pos\\_weight=18.10$, regime weighting, prior shift). All neural models trained using the identical S24 recipe (Cosine $T_{{\\max}}=24$, AdamW, LR 3e-4, WD 1e-4, batch 32 x accum 2 = effective 64, FP16 AMP, gradient clipping 1.0, initialized from `pretrained_backbone.pt`, early stopping patience 5 on global VAL loss).

---

## 1. Architectural Summary & Parameter Counts

| Model Architecture | Mechanism | Parameter Count | Ratio vs TC-GraphFormer |
| :--- | :--- | :--- | :--- |
| **TC-GraphFormer** | 5 Encoders + Polar Sector Pooling + Cross-Modal Attention Fusion + Spatial Polar Graph + Causal Temporal Transformer + Task Heads | **2,977,797** | **1.00x** (Reference) |
| **CNNLSTM** | 5 Encoders + Global Average Pooling (GAP) + Concat (645-d) -> Linear(645, 128) -> 2-Layer LSTM(128, 128) + Task Heads | **2,245,508** | **0.75x** (Allowed: 0.5x–1.5x) |
| **ConvLSTM** | 5 Encoders + Spatial Resize (32x32) + Shared ConvLSTMCell(128, 64, 3x3) over T + GAP (325-d) -> Linear(325, 128) + Task Heads | **2,382,980** | **0.80x** (Allowed: 0.5x–1.5x) |
| **Tabular GBDT** | HistGradientBoosting on 17 causal kinematic/coordinate/season/prior-intensity features | **Tree Ensemble** | Non-neural baseline |
| **Meteorological Baselines** | Climatology (historical TRAIN mean), Persistence (lag-1 carryover), Causal Velocity Track Projection | **Statistical / Physical** | Zero-parameter references |

---

## 2. Validation Benchmark Results (VAL Partition)

{df_out.to_markdown(index=False)}

*Note on Track Skill:* Measured relative to the strictly causal velocity climatology baseline (213.15 km error at +24h). Positive skill denotes improvement over baseline.

---

## 3. Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. TC-GraphFormer S24 Ep10

Deltas defined as $\\Delta = \\text{{Baseline}} - \\text{{TC-GraphFormer S24 Ep10}}$. Asterisk (*) marks differences where the 95% bootstrap CI excludes zero (statistically significant at $\\alpha=0.05$).

| Baseline Model | Wind MAE $\\Delta$ (kt) [95% CI] | Major Hurricane MAE $\\Delta$ (kt) [95% CI] | Pressure MAE $\\Delta$ (hPa) [95% CI] | dV24 MAE $\\Delta$ (kt) [95% CI] | RI PR-AUC $\\Delta$ [95% CI] | +24h Track $\\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNLSTM 3-Seed Ens** | {format_boot(b_ep10, 'cnnlstm_3seed_ens', 'wind_mae_kt')} | {format_boot(b_ep10, 'cnnlstm_3seed_ens', 'major_hurricane_mae_kt')} | {format_boot(b_ep10, 'cnnlstm_3seed_ens', 'pressure_mae_hpa')} | {format_boot(b_ep10, 'cnnlstm_3seed_ens', 'dv_24h_mae_kt')} | {format_boot_4dec(b_ep10, 'cnnlstm_3seed_ens', 'ri_pr_auc')} | {format_boot(b_ep10, 'cnnlstm_3seed_ens', 'track_24h_km')} |
| **ConvLSTM 3-Seed Ens** | {format_boot(b_ep10, 'convlstm_3seed_ens', 'wind_mae_kt')} | {format_boot(b_ep10, 'convlstm_3seed_ens', 'major_hurricane_mae_kt')} | {format_boot(b_ep10, 'convlstm_3seed_ens', 'pressure_mae_hpa')} | {format_boot(b_ep10, 'convlstm_3seed_ens', 'dv_24h_mae_kt')} | {format_boot_4dec(b_ep10, 'convlstm_3seed_ens', 'ri_pr_auc')} | {format_boot(b_ep10, 'convlstm_3seed_ens', 'track_24h_km')} |
| **Tabular GBDT** | {format_boot(b_ep10, 'tabular_gbdt', 'wind_mae_kt')} | {format_boot(b_ep10, 'tabular_gbdt', 'major_hurricane_mae_kt')} | {format_boot(b_ep10, 'tabular_gbdt', 'pressure_mae_hpa')} | {format_boot(b_ep10, 'tabular_gbdt', 'dv_24h_mae_kt')} | {format_boot_4dec(b_ep10, 'tabular_gbdt', 'ri_pr_auc')} | {format_boot(b_ep10, 'tabular_gbdt', 'track_24h_km')} |
| **Climatology** | {format_boot(b_ep10, 'climatology', 'wind_mae_kt')} | {format_boot(b_ep10, 'climatology', 'major_hurricane_mae_kt')} | {format_boot(b_ep10, 'climatology', 'pressure_mae_hpa')} | {format_boot(b_ep10, 'climatology', 'dv_24h_mae_kt')} | {format_boot_4dec(b_ep10, 'climatology', 'ri_pr_auc')} | {format_boot(b_ep10, 'climatology', 'track_24h_km')} |
| **Persistence** | {format_boot(b_ep10, 'persistence', 'wind_mae_kt')} | {format_boot(b_ep10, 'persistence', 'major_hurricane_mae_kt')} | {format_boot(b_ep10, 'persistence', 'pressure_mae_hpa')} | {format_boot(b_ep10, 'persistence', 'dv_24h_mae_kt')} | {format_boot_4dec(b_ep10, 'persistence', 'ri_pr_auc')} | {format_boot(b_ep10, 'persistence', 'track_24h_km')} |

---

## 4. Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. TC-GraphFormer S24 3-Seed Ensemble

Deltas defined as $\\Delta = \\text{{Baseline}} - \\text{{TC-GraphFormer S24 3-Seed Ensemble}}$. Asterisk (*) marks differences where the 95% bootstrap CI excludes zero (statistically significant at $\\alpha=0.05$).

| Baseline Model | Wind MAE $\\Delta$ (kt) [95% CI] | Major Hurricane MAE $\\Delta$ (kt) [95% CI] | Pressure MAE $\\Delta$ (hPa) [95% CI] | dV24 MAE $\\Delta$ (kt) [95% CI] | RI PR-AUC $\\Delta$ [95% CI] | +24h Track $\\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNLSTM 3-Seed Ens** | {format_boot(b_ens, 'cnnlstm_3seed_ens', 'wind_mae_kt')} | {format_boot(b_ens, 'cnnlstm_3seed_ens', 'major_hurricane_mae_kt')} | {format_boot(b_ens, 'cnnlstm_3seed_ens', 'pressure_mae_hpa')} | {format_boot(b_ens, 'cnnlstm_3seed_ens', 'dv_24h_mae_kt')} | {format_boot_4dec(b_ens, 'cnnlstm_3seed_ens', 'ri_pr_auc')} | {format_boot(b_ens, 'cnnlstm_3seed_ens', 'track_24h_km')} |
| **ConvLSTM 3-Seed Ens** | {format_boot(b_ens, 'convlstm_3seed_ens', 'wind_mae_kt')} | {format_boot(b_ens, 'convlstm_3seed_ens', 'major_hurricane_mae_kt')} | {format_boot(b_ens, 'convlstm_3seed_ens', 'pressure_mae_hpa')} | {format_boot(b_ens, 'convlstm_3seed_ens', 'dv_24h_mae_kt')} | {format_boot_4dec(b_ens, 'convlstm_3seed_ens', 'ri_pr_auc')} | {format_boot(b_ens, 'convlstm_3seed_ens', 'track_24h_km')} |
| **Tabular GBDT** | {format_boot(b_ens, 'tabular_gbdt', 'wind_mae_kt')} | {format_boot(b_ens, 'tabular_gbdt', 'major_hurricane_mae_kt')} | {format_boot(b_ens, 'tabular_gbdt', 'pressure_mae_hpa')} | {format_boot(b_ens, 'tabular_gbdt', 'dv_24h_mae_kt')} | {format_boot_4dec(b_ens, 'tabular_gbdt', 'ri_pr_auc')} | {format_boot(b_ens, 'tabular_gbdt', 'track_24h_km')} |
| **Climatology** | {format_boot(b_ens, 'climatology', 'wind_mae_kt')} | {format_boot(b_ens, 'climatology', 'major_hurricane_mae_kt')} | {format_boot(b_ens, 'climatology', 'pressure_mae_hpa')} | {format_boot(b_ens, 'climatology', 'dv_24h_mae_kt')} | {format_boot_4dec(b_ens, 'climatology', 'ri_pr_auc')} | {format_boot(b_ens, 'climatology', 'track_24h_km')} |
| **Persistence** | {format_boot(b_ens, 'persistence', 'wind_mae_kt')} | {format_boot(b_ens, 'persistence', 'major_hurricane_mae_kt')} | {format_boot(b_ens, 'persistence', 'pressure_mae_hpa')} | {format_boot(b_ens, 'persistence', 'dv_24h_mae_kt')} | {format_boot_4dec(b_ens, 'persistence', 'ri_pr_auc')} | {format_boot(b_ens, 'persistence', 'track_24h_km')} |

---

## 5. Honest Scientific Findings

1. **Nowcasting vs. Forecasting Dichotomy:**
   - When previous best-track intensity $V_{{t-1}}$ from a recent overpass ($1-6\\text{{h}}$ prior) is available, both lag-1 Persistence ($1.61\\text{{ kt}}$) and Tabular GBDT ($1.15\\text{{ kt}}$) achieve extremely low current intensity estimation error.
   - However, for true **forward forecasting (+24h)**, persistence and kinematics fail:
     - **Rapid Intensification (+24h):** Climatology and persistence yield an RI PR-AUC of **0.0436** (pure base-rate prevalence). Tabular GBDT reaches **0.3171**. By contrast, **TC-GraphFormer achieves 0.5511 (S24 Ep10)** and **0.6015 (3-seed ensemble)**, delivering a statistically significant **+0.2844 PR-AUC gain over the tabular GBDT baseline** (95% CI $[+0.165, +0.404]$).
     - **24h Intensity Change (dV24):** Persistence achieves $12.38\\text{{ kt}}$ MAE, Climatology $12.39\\text{{ kt}}$, and Tabular GBDT $10.80\\text{{ kt}}$, while TC-GraphFormer achieves **9.86 kt (single seed)** and **9.63 kt (ensemble)**.
2. **Deep Learning Baselines (CNNLSTM vs. ConvLSTM vs. TC-GraphFormer):**
   - **Intensity Estimation:** Discarding polar geometry causes CNNLSTM to degrade to **8.51 ± 0.22 kt** (Ensemble: $8.21\\text{{ kt}}$) and ConvLSTM to **9.14 ± 1.35 kt** (Ensemble: $8.75\\text{{ kt}}$), significantly trailing TC-GraphFormer's **7.28 ± 0.39 kt** ($6.86\\text{{ kt}}$ ensemble).
   - **Major Hurricane Guardrail ($\\ge 96\\text{{ kt}}$):** CNNLSTM achieves $8.61\\text{{ kt}}$ and ConvLSTM $9.39\\text{{ kt}}$, lagging behind TC-GraphFormer's $7.91\\text{{ kt}}$ ($7.21\\text{{ kt}}$ ensemble).
   - **Track Forecasting (+24h):** CNNLSTM achieves solid track skill ($212.31 \\pm 0.25\\text{{ km}}$, skill $+0.84\\text{{ km}}$ vs causal velocity baseline $213.15\\text{{ km}}$), slightly edging TC-GraphFormer ($212.88 - 213.17\\text{{ km}}$), confirming that global spatial pooling across consecutive overpasses is sufficient for overall center displacement tracking. ConvLSTM exhibits negative skill ($214.37\\text{{ km}}$).
"""

with open(REPORTS_FINAL_DIR / "baseline_comparison.md", "w", encoding="utf-8") as f:
    f.write(md_text)
print(f"[OK] Saved {REPORTS_FINAL_DIR / 'baseline_comparison.md'}")
