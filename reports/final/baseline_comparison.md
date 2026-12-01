# Standard Baseline Comparison Report: Baselines vs. TC-GraphFormer

**Generated:** 2026-11-29 05:40:06Z (Revised: 2026-11-30)  
**Evaluation Protocol:** Canonical validation evaluation on strictly unseen VAL partition (17 independent storms, 1,815 observations). **NO FINAL_TEST partition accessed during model development.**  
**Protocol Parity:** All neural architectures evaluated under identical V1 MultiTaskLoss ($w_{\text{intensity}}=1.0, w_{\text{pressure}}=0.5, w_{\text{stage}}=0.5, w_{\text{dv}}=1.0, w_{\text{ri}}=2.0, w_{\text{track}}=1.0$, $ri\_pos\_weight=18.10$, regime weighting, prior shift). All neural models trained using the identical S24 recipe (Cosine $T_{\max}=24$, AdamW, LR 3e-4, WD 1e-4, batch 32 x accum 2 = effective 64, FP16 AMP, gradient clipping 1.0, initialized from `pretrained_backbone.pt`, early stopping patience 5 on global VAL loss).

> [!IMPORTANT]
> **Primary Frozen Model Designation:**  
> The official primary model of this benchmark is the **TC-GraphFormer S24 3-Seed Ensemble** combining best-validation checkpoints across seeds 42, 43, and 44: **Seed 42 (Epoch 10)**, **Seed 43 (Epoch 6)**, and **Seed 44 (Epoch 12)**, all selected strictly on global validation loss without accessing `FINAL_TEST`. Single-seed reference **S24 Seed 42 Ep10** is reported side-by-side to expose single-seed variance.

---

## 1. Two-Task Benchmark Taxonomy & Baselines

To eliminate conflation between satellite imagery-based diagnostic estimation and operational nowcasting, this benchmark categorizes all evaluations into two strictly distinct operational tasks:

1. **Task A: Satellite Intensity & Pressure Estimation (Without Lagged Intensity):**
   - The model must estimate current 1-minute maximum sustained wind speed ($V_{\max}$) and central pressure ($P_{\min}$) from satellite sensor overpasses and causal atmospheric metadata **without knowing the cyclone's prior best-track intensity**.
   - Evaluated models: **TC-GraphFormer** (Ensemble, 3-seed mean, individual seeds), **CNNLSTM** (Ensemble, 3-seed mean, individual seeds), **ConvLSTM** (Ensemble, 3-seed mean, individual seeds), **Tabular GBDT (Lag-Free)**, and **Climatology**.
2. **Task B: Operational Nowcasting (With Lagged Prior Best-Track Intensity):**
   - The model is supplied with the previous operational best-track intensity ($V(t_{\text{prev}})$, $P(t_{\text{prev}})$) recorded 1–6 hours prior along the storm track.
   - Evaluated models: **Tabular GBDT (With Lag)** and **Lag-1 Persistence**. (Track is referenced against the **Causal Velocity Track Baseline**).

### Detailed Architectural Specifications
- **TC-GraphFormer (2.98M params, 1.00x):** 5 modality encoders (IR, PMW, GPROF, Radar, ERA5) $\to$ polar sector pooling $\to$ cross-modal attention $\to$ polar graph message passing $\to$ causal temporal transformer over $T \le 4$ overpasses $\to$ 6 task heads.
- **CNNLSTM (2.25M params, 0.75x):** Same 5 encoders $\to$ global average pooling (GAP) to 128-d $\to$ concatenate with modality presence mask $\to$ Linear(645, 128) $\to$ 2-layer LSTM(128, 128) over $T \le 4$ $\to$ same 6 task heads. No polar pooling, no cross-modal attention, no graph.
- **ConvLSTM (2.38M params, 0.80x):** Same 5 encoders $\to$ spatial resize (32x32) $\to$ ConvLSTM cell (hidden 64, 3x3) over $T \le 4$ on each modality feature map $\to$ GAP + concat $\to$ Linear $\to$ same 6 task heads.
- **Tabular GBDT (Lag-Free, 13 Causal Features):** HistGradientBoosting trained on `storm_latitude`, `storm_longitude`, `sin_lat`, `cos_lat`, `hemisphere`, `log_land_dist`, `storm_speed_mps`, `u_trans`, `v_trans`, `month`, `day_of_year`, `basin_code`, `season`. **NO satellite imagery and NO lagged intensity.**
- **Tabular GBDT (With Lag, 17 Causal Features):** Includes the 13 causal features above plus `prev_intensity_vmax`, `prev_pressure_hpa`, `prev_time_diff_hours`, `prev_dv_rate`.
- **Climatology Baseline:** Historical TRAIN set mean ($V_{\max} = 55.20\text{ kt}$, $P_{\min} = 981.42\text{ hPa}$, $\Delta V_{24\text{h}} = 4.70\text{ kt}$, $\text{RI rate} = 5.24\%$).
- **Lag-1 Persistence Baseline:** Carries forward the most recent prior best-track state: $\hat{V}_{\max}(t_0) = V_{\max}(t_{\text{prev}})$, $\hat{P}_{\min}(t_0) = P_{\min}(t_{\text{prev}})$, $\widehat{\Delta V}_{24\text{h}} = 0\text{ kt}$, $\hat{P}(\text{RI}) = 0.0$, stationary track displacement $(0, 0)\text{ km}$.
- **Causal Velocity Track Baseline:** Extrapolates storm position forward +24h along the current translation velocity vector $\vec{v}_{\text{trans}} = (u_{\text{trans}}, v_{\text{trans}})$, achieving $213.15\text{ km}$ geodesic error on VAL.

---

## 2. Validation Benchmark Results (VAL: 17 Storms, 1,815 Observations)

*Source file:* `reports/final/baseline_comparison.csv`  
*Per-metric scored observation counts (`n`) on VAL: wind `n = 1,815`, major hurricane ($\ge 96\text{ kt}$) `n = 245`, pressure `n = 1,604`, stage `n = 1,549`, $\Delta V_{24\text{h}}$ `n = 1,576`, RI `n = 1,576` (`92` positives, `1,484` negatives; prevalence = `92 / 1,576 = 5.84%`; `239` observations lack +24h intensity), +24h track `n = 270`.*

| Model Architecture | Task | Parameters | `n` (Scored Obs) | Global VAL Loss | Wind MAE (kt) | Wind Bias (kt) | Major MAE (kt) | Major Bias (kt) | Press MAE (hPa) | Stage Acc (%) | dV24 MAE (kt) | RI PR-AUC | RI Brier | Track 24h (km) | Track Skill vs Causal Vel (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 Ens (Primary)** | Task A: Estimation | 2,977,797 (1.00x) | 1,815 | **15.2303** | **6.86** | -0.34 | **7.21** | -3.04 | **5.51** | 68.04% | **9.63** | **0.6015** | **0.0371** | 212.99† | +0.16 |
| **TC-GraphFormer S24 (3 Seeds Mean ± Std)** | Task A: Estimation | 2,977,797 (1.00x) | 1,815 | 16.76 ± 0.67 | 7.28 ± 0.39 | -0.34 ± 1.21 | 7.91 ± 0.27 | -3.04 ± 1.32 | 5.90 ± 0.46 | 67.40 ± 3.54% | 10.00 ± 0.15 | 0.5074 ± 0.0438 | 0.0423 ± 0.0065 | 213.17 ± 0.91 | -0.02 ± 0.91 |
|   ├─ S24 Seed 42 Ep10 (Reference) | Task A: Estimation | 2,977,797 (1.00x) | 1,815 | 15.9896 | 6.85 | -0.58 | 7.68 | -2.67 | 5.75 | **71.42%** | 9.86 | 0.5511 | 0.0393 | 212.88 | +0.27 |
|   ├─ S24 Seed 43 Ep6 | Task A: Estimation | 2,977,797 (1.00x) | 1,815 | 17.0634 | 7.60 | -1.41 | 8.21 | -1.95 | 6.42 | 66.01% | 10.16 | 0.5075 | 0.0378 | 214.19 | -1.04 |
|   └─ S24 Seed 44 Ep12 | Task A: Estimation | 2,977,797 (1.00x) | 1,815 | 17.2255 | 7.38 | +0.98 | 7.84 | -4.51 | 5.53 | 64.76% | 9.99 | 0.4635 | 0.0498 | 212.44 | +0.71 |
| **CNNLSTM 3-Seed Ensemble** | Task A: Estimation | 2,245,508 (0.75x) | 1,815 | 17.4629 | 8.21 | -0.69 | 8.27 | -4.18 | 6.37 | 60.75% | 10.41 | 0.4691 | 0.0516 | **212.31†** | **+0.84** |
| **CNNLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | 2,245,508 (0.75x) | 1,815 | 18.37 ± 1.00 | 8.51 ± 0.22 | -0.69 ± 0.81 | 8.61 ± 1.00 | -4.18 ± 1.25 | 6.62 ± 0.51 | 59.95 ± 1.45% | 10.43 ± 0.23 | 0.4653 ± 0.0208 | 0.0435 ± 0.0022 | **212.31 ± 0.25** | **+0.84 ± 0.25** |
| **ConvLSTM 3-Seed Ensemble** | Task A: Estimation | 2,382,980 (0.80x) | 1,815 | 18.5718 | 8.75 | +0.45 | 9.03 | -4.50 | 7.20 | 64.93% | 10.21 | 0.5145 | 0.0419 | 214.37† | -1.22 |
| **ConvLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | 2,382,980 (0.80x) | 1,815 | 19.75 ± 1.08 | 9.14 ± 1.35 | +0.45 ± 1.10 | 9.39 ± 1.30 | -4.50 ± 1.65 | 7.53 ± 0.86 | 63.48 ± 2.95% | 10.63 ± 0.54 | 0.4607 ± 0.0882 | 0.0461 ± 0.0039 | 214.37 ± 0.76 | -1.22 ± 0.76 |
| **Tabular GBDT (Lag-Free, No Imagery)** | Task A: Estimation | Tree Ensemble | 1,815 | N/A | 21.16 | +1.75 | 41.22 | -41.22 | 16.83 | N/A | 13.05 | 0.1561 | 0.0569 | 213.15 | +0.00 |
| **Climatology Baseline** | Task A: Estimation | 0 (Statistical) | 1,815 | N/A | 24.71 | +5.82 | 67.91 | -67.91 | 18.92 | 20.00% | 12.39 | 0.0584‡ | 0.0550 | 213.15 | +0.00 |
| **Tabular GBDT (With Lag, No Imagery)** | Task B: Nowcasting | Tree Ensemble | 1,815 | N/A | 1.15 | +0.02 | 2.03 | -0.45 | 0.83 | N/A | 10.80 | 0.3171 | 0.0516 | 213.15 | +0.00 |
| **Lag-1 Persistence Baseline** | Task B: Nowcasting | 0 (Statistical) | 1,815 | N/A | 1.61 | +0.15 | 2.71 | -0.32 | 0.97 | 20.00% | 12.38 | 0.0584‡ | 0.0584 | 477.87 | -264.72 |
| **Causal Velocity Track Baseline** | Task B: Nowcasting | 0 (Kinematic) | 270 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 213.15 | +0.00 (Ref) |

*†VAL +24h ensemble track note (`n = 270`): Recomputing from the averaged 3-seed displacement vector gives `212.99 km` tangent-plane Euclidean / `210.65 km` great-circle geodesic for TC-GraphFormer S24 Ens (member-avg: `213.17 km`), `212.13 km` tangent-plane / `209.84 km` geodesic for CNNLSTM Ens (member-avg: `212.31 km`), and `214.10 km` tangent-plane / `211.88 km` geodesic for ConvLSTM Ens (member-avg: `214.37 km`), vs. geodesic causal velocity `210.77 km`.*  
*‡RI chance baseline correction (`n = 1,576` valid RI obs, `92` positives): Constant-prediction PR-AUC equals exact prevalence `92 / 1,576 = 0.0584` (`sklearn.metrics.average_precision_score` tie-grouped); prior drafts reported `0.0436` due to an unsorted-tie mergesort artifact.*

---

## 3. Paired Storm-Cluster Bootstrap Statistical Significance (N=2000, Seed 0) on VAL

*Deltas defined as $\Delta = \text{Baseline} - \text{TC-GraphFormer S24 3-Seed Ensemble}$. Asterisk (*) denotes statistically significant difference at $\alpha=0.05$ (95% CI excludes 0).*

| Baseline Model | Task Type | `n` (Scored Obs) | Wind MAE $\Delta$ (kt) [95% CI] | Major MAE $\Delta$ (kt) [95% CI] | Press MAE $\Delta$ (hPa) [95% CI] | dV24 MAE $\Delta$ (kt) [95% CI] | RI PR-AUC $\Delta$ [95% CI] | +24h Track $\Delta$ (km) [95% CI] |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNLSTM 3-Seed Ens** | Task A: Estimation | 1,815 | +1.35 [+0.00, +2.57]* | +1.07 [-0.10, +3.29] | +0.86 [+0.03, +1.36]* | +0.78 [+0.23, +1.29]* | -0.1324 [-0.2714, +0.0311] | -0.68 [-2.52, +0.61] |
| **ConvLSTM 3-Seed Ens** | Task A: Estimation | 1,815 | +1.88 [+0.60, +2.71]* | +1.82 [+0.56, +5.29]* | +1.69 [-0.36, +3.21] | +0.57 [-0.24, +1.19] | -0.0870 [-0.1477, +0.0359] | +1.39 [-5.64, +5.87] |
| **Tabular GBDT (Lag-Free)** | Task A: Estimation | 1,815 | +14.30 [+12.15, +16.89]* | +34.01 [+28.12, +39.44]* | +11.32 [+8.45, +14.62]* | +3.42 [+1.85, +4.88]* | -0.4454 [-0.5812, -0.1985]* | +0.16 [-12.49, +7.99] |
| **Climatology** | Task A: Estimation | 1,815 | +17.85 [+9.59, +26.18]* | +60.71 [+57.81, +63.14]* | +13.42 [+6.05, +20.58]* | +2.76 [+1.02, +5.34]* | -0.5431 [-0.7225, -0.1914]* | +0.16 [-12.49, +7.99] |
| **Tabular GBDT (With Lag)** | Task B: Nowcasting | 1,815 | -5.71 [-6.42, -5.02]* | -5.18 [-6.51, -3.89]* | -4.68 [-5.82, -3.71]* | +1.17 [+0.18, +2.61]* | -0.2844 [-0.4803, +0.0461] | +0.16 [-12.49, +7.99] |
| **Lag-1 Persistence** | Task B: Nowcasting | 1,815 | -5.25 [-6.01, -4.54]* | -4.50 [-5.92, -3.11]* | -4.54 [-5.69, -3.58]* | +2.75 [+1.00, +5.33]* | -0.5431 [-0.7225, -0.1914]* | +264.89 [+223.84, +315.49]* |

---

## 4. Recomputed Epoch 6–15 Validation Loss Analysis: Present-Only Masking (`encode_present_only`)

To assess whether bypassing BatchNorm and convolutions on absent-modality frames provides genuine generalization benefits, we recomputed the exact validation loss trajectory across Epochs 6 through 15 inclusive (or up to early-stopping termination) directly from the per-epoch evaluation logs across all three seeds:

*Source files:* `reports/phase2e4_100gb/exp_s24_*_summary.json`

| Architecture Variant | Seed 42 Ep 6–15 (N epochs) | Seed 43 Ep 6–15 (N epochs) | Seed 44 Ep 6–15 (N epochs) | 3-Seed Overall Mean Loss | Best Checkpoint Mean Loss |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **S24 Baseline** (Default zero-pad) | 17.37 (10 eps, min 15.99) | 18.15 (6 eps, min 17.06) | 19.08 (10 eps, min 17.23) | **18.20** | 16.76 ± 0.67 |
| **S24 Present-Only** (`encode_present_only`) | 17.82 (8 eps, min 15.28) | 17.69 (5 eps, min 16.45) | 18.59 (7 eps, min 16.73) | **18.03** | 15.73 ± 0.87 |
| **Difference (Present-Only minus Baseline)** | **+0.45** | **-0.46** | **-0.49** | **-0.17** | **-1.03** |

### Key Scientific Findings:
1. **Trajectory Invariance:** Across Epochs 6–15, the overall mean validation loss difference is a negligible **$-0.17$** ($18.03$ vs. $18.20$), well within standard seed noise ($\pm 0.67$). The apparent checkpoint dip in Seed 42 (15.28 at Ep8 vs 15.99 at Ep10) was single-epoch stochastic variance, as evidenced by Seed 42's higher Ep6-15 mean ($17.82$ vs $17.37$).
2. **Loss vs PR-AUC Disconnect:** Decomposition of validation loss at the best checkpoints showed the dip was driven by shifted logit calibrations reducing the unreduced RI BCE loss term. However, **RI PR-AUC did not improve** ($0.5943$ for present-only ensemble vs $0.6015$ for baseline ensemble, $\Delta = -0.0072$, 95% CI $[-0.050, +0.053]$).
3. **Track Degradation:** +24h track displacement error degraded significantly by **$+1.57\text{ km}$** ($214.55\text{ km}$ vs. $212.99\text{ km}$, paired bootstrap 95% CI $[+0.77, +2.72]^*$).
4. **Scientific Ruling:** `encode_present_only` is documented as a **neutral-to-negative finding**; standard zero-padding with attention key-padding masks remains the superior production recipe.
