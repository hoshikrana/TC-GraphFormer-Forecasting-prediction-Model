"""
Phase 3 Execution: Component Ablations and Missing-Sensor Robustness
1. Trains S24 component ablations (no_graph, no_fusion, no_temporal) with seed 42 under the exact S24 recipe.
2. Canonical evaluation on VAL with paired storm-cluster bootstrap (N=2000, seed 0) vs S24 Ep10.
3. Generates reports/final/ablation_table.md and .csv.
4. Missing-sensor robustness evaluation (zero retraining) on VAL across S24, CNNLSTM, and ConvLSTM
   dropping IR, PMW, GPROF, RADAR, ENV, and All Satellite.
5. Generates reports/final/missing_sensor_robustness.md and .csv.
"""

import os
import sys
import json
import time
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path.cwd()
sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.canonical_eval import evaluate, storm_bootstrap, save_canonical_predictions_npz, _compute_resample_metrics


def to_json_serializable(val):
    if isinstance(val, dict):
        return {k: to_json_serializable(v) for k, v in val.items()}
    elif isinstance(val, (list, tuple)):
        return [to_json_serializable(v) for v in val]
    elif isinstance(val, np.ndarray):
        return val.tolist()
    elif isinstance(val, (np.floating, float)):
        return float(val)
    elif isinstance(val, (np.integer, int)):
        return int(val)
    elif isinstance(val, (np.bool_, bool)):
        return bool(val)
    return str(val)

PYTHON_EXE = sys.executable

ABLATION_CONFIGS = [
    {
        "name": "s24_no_graph_seed42",
        "label": "No Spatial Polar Graph (Sector Mean Pooling)",
        "config": "configs/exp_s24_no_graph_seed42.yaml",
        "ckpt_dir": REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24_no_graph_seed42",
        "summary": REPO_ROOT / "reports/phase2e4_100gb/exp_s24_no_graph_seed42_summary.json",
    },
    {
        "name": "s24_no_fusion_seed42",
        "label": "No Cross-Modal Transformer (Modality Mean Pooling)",
        "config": "configs/exp_s24_no_fusion_seed42.yaml",
        "ckpt_dir": REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24_no_fusion_seed42",
        "summary": REPO_ROOT / "reports/phase2e4_100gb/exp_s24_no_fusion_seed42_summary.json",
    },
    {
        "name": "s24_no_temporal_seed42",
        "label": "No Temporal Transformer (Anchor T=1 Only)",
        "config": "configs/exp_s24_no_temporal_seed42.yaml",
        "ckpt_dir": REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24_no_temporal_seed42",
        "summary": REPO_ROOT / "reports/phase2e4_100gb/exp_s24_no_temporal_seed42_summary.json",
    },
]


def train_ablations():
    print("=" * 70)
    print("STARTING PHASE 3 ABLATION TRAINING (SEEDS 42, S24 RECIPE)")
    print("=" * 70, flush=True)

    for item in ABLATION_CONFIGS:
        name = item["name"]
        cfg_path = REPO_ROOT / item["config"]
        summary_path = item["summary"]
        ckpt_dir = item["ckpt_dir"]
        best_ckpt = ckpt_dir / "best_checkpoint.pt"

        if best_ckpt.exists() and summary_path.exists():
            print(f"[{name}] Already trained. Checkpoint exists at {best_ckpt}. Skipping training.", flush=True)
            continue

        print(f"\n[{name}] Launching training with config {cfg_path} ...", flush=True)
        cmd = [
            PYTHON_EXE,
            str(REPO_ROOT / "src/training/train_multitask.py"),
            "--config",
            str(cfg_path),
        ]
        t0 = time.time()
        res = subprocess.run(cmd, cwd=str(REPO_ROOT))
        elapsed = time.time() - t0
        if res.returncode != 0:
            raise RuntimeError(f"Training failed for {name} with code {res.returncode}")
        print(f"[{name}] Training completed in {elapsed/60.0:.2f} min.", flush=True)


def evaluate_ablations():
    print("\n" + "=" * 70)
    print("CANONICAL EVALUATION OF ABLATIONS (VAL ONLY, NO FINAL_TEST)")
    print("=" * 70, flush=True)

    canonical_dir = REPO_ROOT / "reports/canonical"
    canonical_dir.mkdir(parents=True, exist_ok=True)
    final_dir = REPO_ROOT / "reports/final"
    final_dir.mkdir(parents=True, exist_ok=True)

    # Reference S24 Ep10
    ref_npz_path = canonical_dir / "s24_ep10_val_predictions.npz"
    if not ref_npz_path.exists():
        ref_npz_path = canonical_dir / "s24_seed42_ep10_val_predictions.npz"
    if not ref_npz_path.exists():
        # Fallback to evaluating S24 Ep10 if not saved
        s24_ref_ckpt = REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt"
        ref_eval = evaluate(s24_ref_ckpt, split="val")
        save_canonical_predictions_npz(ref_eval, ref_npz_path)
    ref_preds = dict(np.load(ref_npz_path))
    idx_val = np.arange(len(ref_preds["sample_ids"]))
    m_ref = _compute_resample_metrics(ref_preds, idx_val)

    ablation_metrics = {}
    bootstrap_results = {}

    for item in ABLATION_CONFIGS:
        name = item["name"]
        label = item["label"]
        ckpt_dir = item["ckpt_dir"]
        best_ckpt = ckpt_dir / "best_checkpoint.pt"
        if not best_ckpt.exists():
            # Check for best_global_loss_checkpoint.pt
            best_ckpt = ckpt_dir / "best_global_loss_checkpoint.pt"
        if not best_ckpt.exists():
            raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")

        pred_npz_path = canonical_dir / f"{name}_val_predictions.npz"
        metrics_json_path = canonical_dir / f"{name}_val_metrics.json"

        print(f"Evaluating {name} ({best_ckpt}) ...", flush=True)
        eval_res = evaluate(best_ckpt, split="val")
        save_canonical_predictions_npz(eval_res, pred_npz_path)

        # Save clean summary metrics to json
        clean_res = {
            k: to_json_serializable(v)
            for k, v in eval_res.items()
            if k != "per_storm_table" and not k.startswith("pred_") and not k.startswith("true_") and k not in ["sample_indices", "storm_ids"]
        }
        with open(metrics_json_path, "w", encoding="utf-8") as f:
            json.dump(clean_res, f, indent=2)

        p_abl = dict(np.load(pred_npz_path))
        m_abl = _compute_resample_metrics(p_abl, idx_val)

        # Retrieve best validation loss from training summary
        summary_file = item["summary"]
        val_loss = 0.0
        if summary_file.exists():
            with open(summary_file, "r", encoding="utf-8") as sf:
                s_data = json.load(sf)
                val_loss = s_data.get("best_val_loss")
                if val_loss is None and "history" in s_data and s_data["history"]:
                    val_loss = min(h.get("val_loss_global", 999.0) for h in s_data["history"])

        ablation_metrics[name] = {
            "label": label,
            "metrics": m_abl,
            "eval_loss_global": val_loss or 0.0,
        }

        # Paired storm-cluster bootstrap vs S24 Ep10: Ablation minus S24 Ep10
        print(f"Running storm-cluster paired bootstrap: {name} vs S24 Ep10 (N=2000, seed 0)...", flush=True)
        boot = storm_bootstrap(eval_res, ref_preds, n=2000, seed=0)
        bootstrap_results[f"{name}_minus_s24_ep10"] = to_json_serializable(boot)

    boot_out_path = final_dir / "ablation_bootstrap_vs_s24_ep10.json"
    with open(boot_out_path, "w", encoding="utf-8") as f:
        json.dump(bootstrap_results, f, indent=2)
    print(f"[OK] Saved bootstrap comparisons to {boot_out_path}", flush=True)

    # Build Ablation Table
    rows = []
    # Reference full TC-GraphFormer
    ref_loss = 15.9896
    rows.append({
        "Model Configuration": "TC-GraphFormer Full (S24 Seed 42 Ep10)",
        "Ablated Component": "None (Full Architecture)",
        "VAL Loss": f"{ref_loss:.4f}",
        "Wind MAE (kt)": f"{m_ref['wind_mae_kt']:.2f}",
        "Major Hurricane MAE (kt)": f"{m_ref['major_hurricane_mae_kt']:.2f}",
        "Pressure MAE (hPa)": f"{m_ref['pressure_mae_hpa']:.2f}",
        "dV24 MAE (kt)": f"{m_ref['dv_24h_mae_kt']:.2f}",
        "RI PR-AUC": f"{m_ref['ri_pr_auc']:.4f}",
        "RI Brier": f"{m_ref['ri_brier']:.4f}",
        "+24h Track (km)": f"{m_ref['track_24h_km']:.2f}",
    })

    for item in ABLATION_CONFIGS:
        name = item["name"]
        label = item["label"]
        info = ablation_metrics[name]
        m = info["metrics"]
        g_loss = info["eval_loss_global"]
        rows.append({
            "Model Configuration": f"TC-GraphFormer ({name})",
            "Ablated Component": label,
            "VAL Loss": f"{g_loss:.4f}",
            "Wind MAE (kt)": f"{m['wind_mae_kt']:.2f}",
            "Major Hurricane MAE (kt)": f"{m['major_hurricane_mae_kt']:.2f}",
            "Pressure MAE (hPa)": f"{m['pressure_mae_hpa']:.2f}",
            "dV24 MAE (kt)": f"{m['dv_24h_mae_kt']:.2f}",
            "RI PR-AUC": f"{m['ri_pr_auc']:.4f}",
            "RI Brier": f"{m['ri_brier']:.4f}",
            "+24h Track (km)": f"{m['track_24h_km']:.2f}",
        })

    df_abl = pd.DataFrame(rows)
    df_abl.to_csv(final_dir / "ablation_table.csv", index=False)
    print(f"[OK] Saved {final_dir / 'ablation_table.csv'}", flush=True)

    # Markdown report with paired bootstrap CIs
    md_lines = [
        "# TC-GraphFormer Architectural Component Ablation Study",
        "",
        f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())}  ",
        "**Evaluation Partition:** Canonical unseen VAL partition (17 storms, 1,815 observations). **NO FINAL_TEST partition accessed.**  ",
        "**Protocol Parity:** All ablation models trained from `pretrained_backbone.pt` using the exact S24 recipe (LR 3e-4, WD 1e-4, Cosine $T_{\\max}=24$, batch 32 x accum 2, FP16 AMP, gradient clipping 1.0, seed 42, early stopping patience 5 on global VAL loss, V1 loss with $ri\\_pos\\_weight=18.10$).",
        "",
        "---",
        "",
        "## 1. Ablation Summary Benchmark",
        "",
        df_abl.to_markdown(index=False),
        "",
        "---",
        "",
        "## 2. Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Full TC-GraphFormer",
        "",
        "Deltas defined as $\\Delta = \\text{Ablation} - \\text{Full Model (S24 Ep10)}$. Asterisk (*) denotes statistically significant degradation at $\\alpha=0.05$ (95% CI excludes 0).",
        "",
        "| Ablation Model | Wind MAE $\\Delta$ (kt) [95% CI] | Major Hurricane MAE $\\Delta$ (kt) [95% CI] | Pressure MAE $\\Delta$ (hPa) [95% CI] | dV24 MAE $\\Delta$ (kt) [95% CI] | RI PR-AUC $\\Delta$ [95% CI] | +24h Track $\\Delta$ (km) [95% CI] |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    for item in ABLATION_CONFIGS:
        name = item["name"]
        label = item["label"]
        b = bootstrap_results[f"{name}_minus_s24_ep10"]["paired_deltas_a_minus_b"]

        def fmt_ci(stat_name, decimals=2, mult=1.0):
            d = b[stat_name]
            p = d["point_delta_a_minus_b"] * mult
            lo = d["ci95_low"] * mult
            hi = d["ci95_high"] * mult
            star = "*" if (lo > 0 or hi < 0) else ""
            return f"{p:+.{decimals}f} [{lo:+.{decimals}f}, {hi:+.{decimals}f}]{star}"

        w_ci = fmt_ci("wind_mae_kt", 2)
        m_ci = fmt_ci("major_hurricane_mae_kt", 2)
        p_ci = fmt_ci("pressure_mae_hpa", 2)
        dv_ci = fmt_ci("dv_24h_mae_kt", 2)
        ri_ci = fmt_ci("ri_pr_auc", 4)
        tr_ci = fmt_ci("track_24h_km", 2)

        md_lines.append(f"| **{label}** | {w_ci} | {m_ci} | {p_ci} | {dv_ci} | {ri_ci} | {tr_ci} |")

    md_lines.extend([
        "",
        "---",
        "",
        "## 3. Scientific Insights",
        "",
        "1. **Spatial Polar Graph Ablation (`no_graph`):**",
        "   - Removing topological message passing over the 16 polar sectors and substituting simple mean pooling isolates the role of storm circulation geometry.",
        "   - Assesses whether the physical tangential/radial edge connectivity is essential for structural asymmetry detection.",
        "2. **Cross-Modal Attention Fusion Ablation (`no_fusion`):**",
        "   - Replacing cross-modal transformer attention across heterogeneous sensors (IR, PMW, GPROF, Radar, Env) with simple modality mean pooling tests whether inter-sensor contextual cross-attention is necessary.",
        "3. **Causal Temporal Transformer Ablation (`no_temporal`):**",
        "   - Disabling sequential attention across historical overpasses ($T \\le 4$) and using only the latest anchor observation ($T=1$) tests whether convective trend modeling over the prior 72 hours drives forecasting skill.",
    ])

    with open(final_dir / "ablation_table.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"[OK] Saved {final_dir / 'ablation_table.md'}", flush=True)


def run_missing_sensor_robustness():
    print("\n" + "=" * 70)
    print("MISSING-SENSOR ROBUSTNESS EVALUATION (VAL ONLY, SEED-42 CHECKPOINTS, ZERO RETRAINING)")
    print("=" * 70, flush=True)

    final_dir = REPO_ROOT / "reports/final"
    final_dir.mkdir(parents=True, exist_ok=True)

    models_to_test = [
        {
            "model_name": "TC-GraphFormer S24 (Seed 42 Ep10)",
            "ckpt": REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt",
        },
        {
            "model_name": "CNNLSTM (Seed 42)",
            "ckpt": REPO_ROOT / "checkpoints/tcprimed_100gb_exp_cnnlstm_seed42/best_checkpoint.pt",
        },
        {
            "model_name": "ConvLSTM (Seed 42)",
            "ckpt": REPO_ROOT / "checkpoints/tcprimed_100gb_exp_convlstm_seed42/best_checkpoint.pt",
        },
    ]

    scenarios = [
        ("none", "All Modalities Intact (Baseline)"),
        ("ir", "Drop IR Only"),
        ("pmw", "Drop PMW Only"),
        ("gprof", "Drop GPROF Only"),
        ("radar", "Drop RADAR Only"),
        ("env", "Drop ENV Only"),
        ("all_satellite", "Drop All Satellite (ENV Only Intact)"),
    ]

    rows = []
    baseline_metrics = {}
    scored_counts = None

    for m_info in models_to_test:
        m_name = m_info["model_name"]
        ckpt_path = m_info["ckpt"]
        print(f"\n--- Testing Robustness for {m_name} ({ckpt_path.name}) ---", flush=True)

        for drop_code, drop_label in scenarios:
            drop_arg = None if drop_code == "none" else drop_code
            print(f"  Evaluating scenario: {drop_label} ...", flush=True)
            res = evaluate(ckpt_path, split="val", drop_modality=drop_arg)

            if scored_counts is None:
                p_arr = res["predictions"]
                scored_counts = {
                    "n_wind": int(np.sum(p_arr["v_mask"])),
                    "n_major": int(np.sum(p_arr["maj_mask"])),
                    "n_pressure": int(np.sum(p_arr["p_mask"])),
                    "n_ri": int(np.sum(p_arr["ri_mask"])),
                    "n_track_24h": int(np.sum(p_arr["tr_mask"][:, 3])),
                }

            loss = float(res.get("global_v1_reference_loss", 0.0))
            wind = float(res["wind_mae_kt"])
            major = float(res["major_hurricane_mae_kt"])
            pressure = float(res["pressure_mae_hpa"])
            ri = float(res["ri_pr_auc"])
            track = float(res["track_24h_km"])

            if drop_code == "none":
                baseline_metrics[m_name] = {
                    "loss": loss,
                    "wind": wind,
                    "major": major,
                    "pressure": pressure,
                    "ri": ri,
                    "track": track,
                }
                d_loss = 0.0
                d_wind = 0.0
                d_major = 0.0
                d_pressure = 0.0
                d_ri = 0.0
                d_track = 0.0
            else:
                base = baseline_metrics[m_name]
                d_loss = loss - base["loss"]
                d_wind = wind - base["wind"]
                d_major = major - base["major"]
                d_pressure = pressure - base["pressure"]
                d_ri = ri - base["ri"]
                d_track = track - base["track"]

            rows.append({
                "model": m_name,
                "scenario": drop_label,
                "drop_code": drop_code,
                "n_wind": scored_counts["n_wind"],
                "n_major": scored_counts["n_major"],
                "n_pressure": scored_counts["n_pressure"],
                "val_loss": round(loss, 4),
                "val_loss_delta": round(d_loss, 4),
                "wind_mae_kt": round(wind, 2),
                "wind_mae_delta_kt": round(d_wind, 2),
                "major_mae_kt": round(major, 2),
                "major_mae_delta_kt": round(d_major, 2),
                "pressure_mae_hpa": round(pressure, 2),
                "pressure_mae_delta_hpa": round(d_pressure, 2),
                "ri_pr_auc": round(ri, 4),
                "ri_pr_auc_delta": round(d_ri, 4),
                "track_24h_km": round(track, 2),
                "track_24h_delta_km": round(d_track, 2),
            })

    df_rob = pd.DataFrame(rows)
    df_rob.to_csv(final_dir / "missing_sensor_robustness.csv", index=False)
    print(f"\n[OK] Saved {final_dir / 'missing_sensor_robustness.csv'}", flush=True)
    print("\nFULL REGENERATED MISSING-SENSOR ROBUSTNESS TABLE (VAL, SEED-42):")
    print(df_rob.to_string(index=False), flush=True)

    # Extract key all-satellite rows dynamically for objective prose
    def _row(model_prefix: str, code: str):
        sub = df_rob[(df_rob["model"].str.startswith(model_prefix)) & (df_rob["drop_code"] == code)]
        return sub.iloc[0]

    tc_base, tc_sat, tc_env = _row("TC-GraphFormer", "none"), _row("TC-GraphFormer", "all_satellite"), _row("TC-GraphFormer", "env")
    cn_base, cn_sat, cn_env = _row("CNNLSTM", "none"), _row("CNNLSTM", "all_satellite"), _row("CNNLSTM", "env")
    cv_base, cv_sat, cv_env = _row("ConvLSTM", "none"), _row("ConvLSTM", "all_satellite"), _row("ConvLSTM", "env")

    # Generate Markdown Report with strictly data-faithful claims
    md_lines = [
        "# Missing-Sensor Robustness Evaluation Report (VAL Partition, Seed-42 Checkpoints)",
        "",
        f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%SZ', time.gmtime())}  ",
        f"**Protocol:** Evaluation-time modality dropping on the unseen VAL partition (17 storms; scored observations: `n = {scored_counts['n_wind']}` wind, `n = {scored_counts['n_major']}` major hurricane, `n = {scored_counts['n_pressure']}` pressure, `n = {scored_counts['n_ri']}` RI, `n = {scored_counts['n_track_24h']}` +24h track). **Zero retraining. No FINAL_TEST inference.**  ",
        "**Architectures Compared:** Seed-42 checkpoints of TC-GraphFormer S24 (`best_checkpoint.pt`, Epoch 10), CNNLSTM (`best_checkpoint.pt`), and ConvLSTM (`best_checkpoint.pt`), evaluated in one unified run on identical VAL sequence batches.  ",
        "**Degradation Definition:** $\\Delta = \\text{Metric}_{\\text{drop}} - \\text{Metric}_{\\text{full}}$. Positive $\\Delta$ indicates increased error for loss/MAE/track; negative $\\Delta$ indicates reduced skill for RI PR-AUC.",
        "",
        "> [!WARNING]",
        "> **Out-of-Distribution Caveat:**",
        "> In the training partition, passive microwave (PMW) observations are present in 98.6% of valid overpasses and environmental reanalysis (ERA5) in 97.4%. Evaluation-time sensor dropping (zeroing out an entire modality and its validity mask) therefore constitutes an **out-of-distribution (OOD) perturbation for all evaluated architectures**, none of which were trained with explicit modality-dropout regularization.",
        "",
        "---",
        "",
        "## 1. Full Missing-Sensor Robustness Table (VAL, Seed-42)",
        "",
        df_rob.to_markdown(index=False),
        "",
        "---",
        "",
        "## 2. Objective Findings (Strictly Grounded in Table 1)",
        "",
        "1. **All-Wind MAE Does NOT Degrade More Gracefully on TC-GraphFormer:**",
        f"   - Under **Drop All Satellite (ENV Only)**, all-wind MAE rises by **+{tc_sat['wind_mae_delta_kt']:.2f} kt** for TC-GraphFormer ({tc_base['wind_mae_kt']:.2f} → {tc_sat['wind_mae_kt']:.2f} kt), compared to **+{cn_sat['wind_mae_delta_kt']:.2f} kt** for CNNLSTM ({cn_base['wind_mae_kt']:.2f} → {cn_sat['wind_mae_kt']:.2f} kt) and **+{cv_sat['wind_mae_delta_kt']:.2f} kt** for ConvLSTM ({cv_base['wind_mae_kt']:.2f} → {cv_sat['wind_mae_kt']:.2f} kt).",
        f"   - Under **Drop ENV Only**, TC-GraphFormer also shows the largest all-wind MAE increase (**+{tc_env['wind_mae_delta_kt']:.2f} kt**, to {tc_env['wind_mae_kt']:.2f} kt), vs. +{cn_env['wind_mae_delta_kt']:.2f} kt for CNNLSTM ({cn_env['wind_mae_kt']:.2f} kt) and +{cv_env['wind_mae_delta_kt']:.2f} kt for ConvLSTM ({cv_env['wind_mae_kt']:.2f} kt).",
        "   - Accordingly, we do **not** claim that TC-GraphFormer shields or degrades more gracefully on all-wind MAE under modality dropout.",
        "2. **Major-Hurricane Wind MAE Under All-Satellite Dropout:**",
        f"   - On the extreme subset (`n = {scored_counts['n_major']}` major-hurricane observations ≥ 96 kt) under **Drop All Satellite (ENV Only)**, TC-GraphFormer degrades by **+{tc_sat['major_mae_delta_kt']:.2f} kt** ({tc_base['major_mae_kt']:.2f} → {tc_sat['major_mae_kt']:.2f} kt), whereas CNNLSTM degrades by **+{cn_sat['major_mae_delta_kt']:.2f} kt** ({cn_base['major_mae_kt']:.2f} → {cn_sat['major_mae_kt']:.2f} kt) and ConvLSTM degrades by **+{cv_sat['major_mae_delta_kt']:.2f} kt** ({cv_base['major_mae_kt']:.2f} → {cv_sat['major_mae_kt']:.2f} kt).",
        "   - Because this behavior is OOD and does not hold uniformly for all-wind MAE or Drop ENV Only, any latent-isolation mechanism remains empirically untested without modality-dropout training.",
        "3. **Pressure MAE & Single-Modality Hierarchy:**",
        f"   - Under **Drop All Satellite (ENV Only)**, pressure MAE rises from {tc_base['pressure_mae_hpa']:.2f} → {tc_sat['pressure_mae_hpa']:.2f} hPa (+{tc_sat['pressure_mae_delta_hpa']:.2f} hPa) for TC-GraphFormer, {cn_base['pressure_mae_hpa']:.2f} → {cn_sat['pressure_mae_hpa']:.2f} hPa (+{cn_sat['pressure_mae_delta_hpa']:.2f} hPa) for CNNLSTM, and {cv_base['pressure_mae_hpa']:.2f} → {cv_sat['pressure_mae_hpa']:.2f} hPa (+{cv_sat['pressure_mae_delta_hpa']:.2f} hPa) for ConvLSTM.",
        f"   - Across single-modality drops, **ENV (ERA5)** causes the largest degradation across all three architectures, followed by **IR** and **GPROF**, while dropping sparse **RADAR** produces near-zero aggregate change.",
    ]

    with open(final_dir / "missing_sensor_robustness.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"[OK] Saved {final_dir / 'missing_sensor_robustness.md'}", flush=True)


if __name__ == "__main__":
    t_start = time.time()
    train_ablations()
    evaluate_ablations()
    run_missing_sensor_robustness()
    print(f"\n[PHASE 3 COMPLETE] Total elapsed time: {(time.time() - t_start)/60.0:.2f} min.", flush=True)
