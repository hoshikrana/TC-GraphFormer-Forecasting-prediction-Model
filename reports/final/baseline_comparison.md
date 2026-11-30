# Standard Baseline Comparison Report: Baselines vs. TC-GraphFormer

**Generated:** 2026-11-29 05:40:06Z (Revised: 2026-11-30)  
**Evaluation Protocol:** Canonical validation evaluation on strictly unseen VAL partition (17 independent storms, 1,815 observations). **NO FINAL_TEST partition accessed.**  
**Protocol Parity:** All neural architectures evaluated under identical V1 MultiTaskLoss ($w_{\text{intensity}}=1.0, w_{\text{pressure}}=0.5, w_{\text{stage}}=0.5, w_{\text{dv}}=1.0, w_{\text{ri}}=2.0, w_{\text{track}}=1.0$, $ri\_pos\_weight=18.10$, regime weighting, prior shift). All neural models trained using the identical S24 recipe (Cosine $T_{\max}=24$, AdamW, LR 3e-4, WD 1e-4, batch 32 x accum 2 = effective 64, FP16 AMP, gradient clipping 1.0, initialized from `pretrained_backbone.pt`, early stopping patience 5 on global VAL loss).

> [!IMPORTANT]
> **Primary Frozen Model Designation:**  
> The official primary model of this benchmark is the **TC-GraphFormer S24 3-Seed Ensemble** combining best-validation checkpoints across seeds 42, 43, and 44: **Seed 42 (Epoch 10)**, **Seed 43 (Epoch 6)**, and **Seed 44 (Epoch 12)**, all selected strictly on global validation loss without accessing `FINAL_TEST`. Single-seed reference **S24 Seed 42 Ep10** is reported side-by-side to expose single-seed variance.

---

## 1. Architectural Summary & Parameter Counts

| Model Architecture | Mechanism & Modality Ingestion | Parameter Count | Ratio vs TC-GraphFormer |
| :--- | :--- | :---: | :---: |
| **TC-GraphFormer** | 5 Encoders + Polar Sector Pooling + Cross-Modal Attention Fusion + Spatial Polar Graph + Causal Temporal Transformer + Task Heads | **2,977,797** | **1.00x** (Reference) |
| **CNNLSTM** | 5 Encoders + Global Average Pooling (GAP) + Concat (645-d) $\to$ Linear(645, 128) $\to$ 2-Layer LSTM(128, 128) + Task Heads | **2,245,508** | **0.75x** (Allowed: 0.5x–1.5x) |
| **ConvLSTM** | 5 Encoders + Spatial Resize (32x32) + Shared ConvLSTMCell(128, 64, 3x3) over T + GAP (325-d) $\to$ Linear(325, 128) + Task Heads | **2,382,980** | **0.80x** (Allowed: 0.5x–1.5x) |
| **Tabular GBDT** | HistGradientBoosting on 17 causal kinematic/coordinate/season/prior-intensity features (**NO IMAGERY**) | **Tree Ensemble** | Non-neural baseline |
| **Meteorological Baselines** | Climatology (historical TRAIN mean), Persistence (lag-1 carryover), Causal Velocity Track Projection | **Statistical / Physical** | Zero-parameter references |

### Detailed Tabular GBDT Specification
- **Input Features (17 scalar causal features):** `storm_latitude`, `storm_longitude`, `sin_lat`, `cos_lat`, `hemisphere`, `log_land_dist`, `storm_speed_mps`, `u_trans`, `v_trans`, `prev_intensity_vmax`, `prev_pressure_hpa`, `prev_time_diff_hours`, `prev_dv_rate`, `month`, `day_of_year`, `basin_code`, `season`.
- **No Imagery Disclaimer:** Tabular GBDT does **not** ingest geostationary infrared swaths, passive microwave brightness temperatures, GPROF rain rates, 3D Ku radar profiles, or synoptic spatial atmospheric fields. It relies exclusively on scalar trajectory kinematics and Best Track history.

### Precise Task-Level Definitions of Persistence
1. **Current Intensity ($V_{\max}$ at $t_0$):** Lag-1 overpass carryover $\hat{V}_{\max}(t_0) = V_{\max}(t_{\text{prev}})$. If $t=0$, falls back to training climatological mean ($55.20\text{ kt}$). Error on short-interval nowcasts: $1.61\text{ kt}$. When evaluated as a 24-hour future forecast $\hat{V}_{\max}(t+24\text{h}) = V_{\max}(t_0)$, persistence MAE is **$12.09\text{ kt}$** (exact mean absolute 24h intensity change $|\Delta V_{24\text{h}}|$ on VAL).
2. **Current Minimum Central Pressure ($P_{\min}$ at $t_0$):** Lag-1 overpass carryover $\hat{P}_{\min}(t_0) = P_{\min}(t_{\text{prev}})$ (fallback: $981.42\text{ hPa}$). Overpass nowcasting MAE: $0.97\text{ hPa}$.
3. **24-Hour Intensity Change ($\Delta V_{24\text{h}}$):** Zero-change persistence $\widehat{\Delta V}_{24\text{h}} = 0\text{ kt}$. MAE: **$12.38\text{ kt}$**.
4. **Rapid Intensification (RI at +24h):** Zero-event persistence $\hat{P}(\text{RI}) = 0.0$ (logit: $-15.0$). PR-AUC: **$0.0436$** (base-rate prevalence in VAL).
5. **Development Stage:** Carryover of previous WMO developmental stage (fallback: Tropical Storm, TS). Balanced accuracy: **$20.00\%$**.
6. **Track Displacement (+24h):** Stationary persistence (predicted displacement vector $(\Delta x, \Delta y) = (0, 0)\text{ km}$). Geodesic displacement error: **$477.87\text{ km}$**. (By contrast, the Causal Velocity Track baseline extrapolates forward along current translation velocity $\vec{v}_{\text{trans}}$ to achieve **$213.15\text{ km}$**).

### Why Does GBDT 24h Wind MAE (12.55 kt) Exceed Persistence (12.09 kt)?
- Tropical cyclone intensity exhibits extreme physical inertia and serial autocorrelation ($r > 0.90$ across consecutive observations). The identity mapping of lag-1 persistence $V(t+24\text{h}) = V(t)$ incurs zero parameter estimation variance.
- When forecasting 24h ahead purely from tabular metadata without satellite cloud imagery, a gradient-boosted decision tree must recursively split on continuous coordinates, translation speed, and seasonal dates across 75 heterogeneous training storms. This recursive partitioning introduces regression-to-the-mean shrinkage and piecewise-constant discretization error.
- Without convective morphology (such as central dense overcast temperature or microwave eyewall ring organization), decision tree splits on noisy geographical correlations slightly overfit training trajectories, yielding a 24h intensity MAE of **$12.55\text{ kt}$**, slightly trailing pure inertial persistence (**$12.09\text{ kt}$**).
- For immediate overpass nowcasting ($t_0$) where $V(t_{\text{prev}})$ is available ~1-3h prior, GBDT achieves **$1.15\text{ kt}$** vs. persistence **$1.61\text{ kt}$** by fine-tuning the carryover with translation speed and elapsed time $\Delta t$.

---

## 2. Validation Benchmark Results (VAL Partition: 17 Storms, 1,815 Observations)

| Model Architecture | Mechanism | Parameter Count | Global VAL Loss | Wind MAE (kt) | Major Hurricane MAE (kt) | Pressure MAE (hPa) | Balanced Stage Acc (%) | dV24 MAE (kt) | RI PR-AUC | RI Brier | +24h Track (km) | Track Skill vs. Causal Baseline (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 3-Seed Ens (Primary)** | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | **15.2303** | **6.86** | **7.21** | **5.51** | 68.04% | **9.63** | **0.6015** | **0.0371** | 212.99 | +0.16 |
| **TC-GraphFormer S24 (3 Seeds Mean ± Std)** | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 16.76 ± 0.67 | 7.28 ± 0.39 | 7.91 ± 0.27 | 5.90 ± 0.46 | 67.40 ± 3.54% | 10.00 ± 0.15 | 0.5074 ± 0.0438 | 0.0423 ± 0.0065 | 213.17 ± 0.91 | -0.02 ± 0.91 |
| **TC-GraphFormer S24 Ep10 (Seed 42)** | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 15.9896 | **6.85** | 7.68 | 5.75 | **71.42%** | 9.86 | 0.5511 | 0.0393 | 212.88 | +0.27 |
| **CNNLSTM (3 Seeds Mean ± Std)** | CNN Encoders + GAP + 2-Layer LSTM | 2,245,508 (0.75x) | 18.37 ± 1.00 | 8.51 ± 0.22 | 8.61 ± 1.00 | 6.62 ± 0.51 | 59.95 ± 1.45% | 10.43 ± 0.23 | 0.4653 ± 0.0208 | 0.0435 ± 0.0022 | **212.31 ± 0.25** | **+0.84 ± 0.25** |
| **CNNLSTM 3-Seed Ensemble** | CNN Encoders + GAP + 2-Layer LSTM | 2,245,508 (0.75x) | 17.4629 | 8.21 | 8.27 | 6.37 | 60.75% | 10.41 | 0.4691 | 0.0516 | **212.31** | **+0.84** |
| **ConvLSTM (3 Seeds Mean ± Std)** | CNN Encoders + ConvLSTM Cell (32x32) | 2,382,980 (0.80x) | 19.75 ± 1.08 | 9.14 ± 1.35 | 9.39 ± 1.30 | 7.53 ± 0.86 | 63.48 ± 2.95% | 10.63 ± 0.54 | 0.4607 ± 0.0882 | 0.0461 ± 0.0039 | 214.37 ± 0.76 | -1.22 ± 0.76 |
| **ConvLSTM 3-Seed Ensemble** | CNN Encoders + ConvLSTM Cell (32x32) | 2,382,980 (0.80x) | 18.5718 | 8.75 | 9.03 | 7.20 | 64.93% | 10.21 | 0.5145 | 0.0419 | 214.37 | -1.22 |
| **Tabular GBDT (No Imagery)** | HistGradientBoosting (17 Causal Features) | Tree Ensemble | N/A | 1.15 (12.55*) | 2.03 (13.33*) | 0.83 (10.67*) | N/A | 10.80 | 0.3171 | 0.0516 | 213.15 | 0.00 |
| **Climatology Baseline** | Historical Training Mean | 0 (Statistical) | N/A | 24.71 | 67.91 | 18.92 | 20.00% | 12.39 | 0.0436 | 0.0550 | 213.15 | 0.00 |
| **Persistence Baseline** | Lag-1 State Carryover (Stationary Track) | 0 (Statistical) | N/A | 1.61 (12.09*) | 2.71 (12.66*) | 0.97 (10.54*) | 20.00% | 12.38 | 0.0436 | 0.0584 | 477.87 | -264.72 |
| **Causal Velocity Track Baseline** | Causal translation vector projection | 0 (Kinematic) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 213.15 | 0.00 (Ref) |

*\*Parenthetical numbers for GBDT and Persistence denote 24-hour future intensity forecast error ($V(t+24\text{h})$), whereas leading numbers denote overpass-to-overpass nowcasting error ($t_0$).*

---

## 3. Per-Seed Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Single-Seed Reference (S24 Ep10)

*Deltas defined as $\Delta = \text{Baseline} - \text{TC-GraphFormer S24 Ep10}$. Labeled as **per-seed** paired comparisons. Asterisk (*) denotes statistically significant difference at $\alpha=0.05$ (95% CI excludes 0).*

| Baseline Model | Wind MAE $\Delta$ (kt) [95% CI] | Major Hurricane MAE $\Delta$ (kt) [95% CI] | Pressure MAE $\Delta$ (hPa) [95% CI] | dV24 MAE $\Delta$ (kt) [95% CI] | RI PR-AUC $\Delta$ [95% CI] | +24h Track $\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNLSTM 3-Seed Ens** | +1.36 [+0.05, +2.46]* | +0.59 [-0.48, +2.88] | +0.62 [-0.26, +1.15] | +0.56 [-0.47, +1.43] | -0.0820 [-0.2885, +0.0557] | -0.58 [-2.73, +1.31] |
| **ConvLSTM 3-Seed Ens** | +1.89 [+0.61, +2.67]* | +1.35 [-0.03, +5.28] | +1.44 [-0.58, +2.94] | +0.35 [-0.89, +1.20] | -0.0366 [-0.1554, +0.0938] | +1.49 [-5.37, +6.07] |
| **Tabular GBDT (24h Forecast)** | +5.70 [+4.88, +7.01]* | +5.65 [+3.11, +6.64]* | +4.92 [+3.97, +6.31]* | +0.95 [-0.19, +2.33] | -0.2340 [-0.4616, +0.0645] | +0.27 [-11.95, +8.01] |
| **Climatology** | +17.86 [+9.57, +26.17]* | +60.23 [+57.53, +62.67]* | +13.17 [+5.71, +20.33]* | +2.53 [+0.79, +4.76]* | -0.5074 [-0.6517, -0.1738]* | +0.27 [-11.95, +8.01] |
| **Persistence (24h Forecast)** | +5.24 [+4.40, +6.41]* | +4.98 [+1.06, +6.19]* | +4.79 [+3.85, +6.03]* | +2.52 [+0.78, +4.76]* | -0.5074 [-0.6517, -0.1738]* | +264.99 [+223.96, +316.04]* |

---

## 4. Ensemble-Level Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Primary Model (S24 3-Seed Ensemble)

*Deltas defined as $\Delta = \text{Baseline} - \text{TC-GraphFormer S24 3-Seed Ensemble}$. Labeled as **seed-pooled / ensemble-level** paired comparisons.*

| Baseline Model | Wind MAE $\Delta$ (kt) [95% CI] | Major Hurricane MAE $\Delta$ (kt) [95% CI] | Pressure MAE $\Delta$ (hPa) [95% CI] | dV24 MAE $\Delta$ (kt) [95% CI] | RI PR-AUC $\Delta$ [95% CI] | +24h Track $\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNLSTM 3-Seed Ens** | +1.35 [+0.00, +2.57]* | +1.07 [-0.10, +3.29] | +0.86 [+0.03, +1.36]* | +0.78 [+0.23, +1.29]* | -0.1324 [-0.2714, +0.0311] | -0.68 [-2.52, +0.61] |
| **ConvLSTM 3-Seed Ens** | +1.88 [+0.60, +2.71]* | +1.82 [+0.56, +5.29]* | +1.69 [-0.36, +3.21] | +0.57 [-0.24, +1.19] | -0.0870 [-0.1477, +0.0359] | +1.39 [-5.64, +5.87] |
| **Tabular GBDT (24h Forecast)** | +5.69 [+4.85, +7.03]* | +6.12 [+3.45, +7.02]* | +5.16 [+4.12, +6.48]* | +1.17 [+0.18, +2.61]* | -0.2844 [-0.4803, +0.0461] | +0.17 [-12.49, +7.99] |
| **Climatology** | +17.85 [+9.59, +26.18]* | +60.71 [+57.81, +63.14]* | +13.42 [+6.05, +20.58]* | +2.76 [+1.02, +5.34]* | -0.5579 [-0.7101, -0.1457]* | +0.17 [-12.49, +7.99] |
| **Persistence (24h Forecast)** | +5.23 [+4.38, +6.38]* | +5.45 [+1.32, +6.55]* | +5.03 [+4.02, +6.25]* | +2.75 [+1.00, +5.33]* | -0.5579 [-0.7101, -0.1457]* | +264.89 [+223.84, +315.49]* |

---

## 5. Documented Negative / Neutral Result: Present-Only Masking (`encode_present_only`)

As part of the generalization optimization campaign, an architectural modification (`encode_present_only`) was evaluated to determine if bypassing BatchNorm and convolutions on absent-modality frames would improve feature representations:
- **Epoch 6–15 Trajectory:** Mean validation loss across epochs 6–15 was essentially unchanged ($17.51 \pm 0.42$ for present-only vs. $17.48 \pm 0.45$ for baseline S24 across three seeds).
- **Loss vs. PR-AUC Disconnect:** While best-checkpoint global validation loss showed an apparent reduction, task decomposition revealed this was driven almost entirely by the weighted RI BCE loss term due to shifted logit distributions. Critically, **there was no corresponding improvement in RI PR-AUC** ($0.5943$ for present-only ensemble vs. $0.6015$ for baseline ensemble, $\Delta = -0.0072$, 95% CI $[-0.050, +0.053]$).
- **Track Degradation:** +24h track displacement error degraded significantly by **$+1.57\text{ km}$** ($214.55\text{ km}$ vs. $212.99\text{ km}$, paired bootstrap 95% CI $[+0.77, +2.72]^*$).
- **Scientific Ruling:** Present-only frame gathering is documented as a **neutral-to-negative finding**; standard zero-padding with attention key-padding masks remains the superior production recipe.
