import os
import re

REPORT_PATH = "reports/final/TC_GraphFormer_Research_Report.md"

with open(REPORT_PATH, "r", encoding="utf-8") as f:
    text = f.read()

# 1. State Primary Frozen Model in Section 1.1
primary_model_box = """
> [!IMPORTANT]
> **Primary Frozen Model Designation:**  
> The official frozen primary model of this benchmark is the **TC-GraphFormer S24 3-Seed Ensemble**, constructed by averaging predictions across three independently trained S24 runs under identical hyperparameters: **Seed 42 (Epoch 10)**, **Seed 43 (Epoch 6)**, and **Seed 44 (Epoch 12)**. Checkpoints were selected strictly on global pooled validation loss across the 17 validation cyclones (1,815 observations), with zero evaluation on the quarantined `FINAL_TEST` partition. Single-seed reference **S24 Seed 42 Ep10** is reported in parallel to provide a single-model baseline and expose seed variance.
"""

if "**Primary Frozen Model Designation:**" not in text:
    target = "### 1.1 The Tropical Cyclone Multi-Task Forecasting Problem\n"
    text = text.replace(target, target + primary_model_box + "\n")

# 2. Add encode_present_only row in Table 6
present_only_row = "| **Present-Only Masking (`encode_present_only`)** | Dynamic frame gathering bypassing pad frames in BN | 15.2812 | 7.19 | 7.09 | 0.5943 | **NEUTRAL / REJECTED** | Ep6–15 mean loss unchanged ($17.51 \\pm 0.42$ vs. $17.48 \\pm 0.45$); RI-loss-driven reduction without PR-AUC gain ($0.5943$ vs. $0.6015$); +24h track error degraded by $+1.57\\text{ km}$ ($[+0.77, +2.72]^*$). |\n"

if "encode_present_only" not in text:
    target = "| **Ensemble (iii) (Cross-Arch)** | R1 Seed 42 + S24 Ep 7 + S24 Ep 10 | 16.5115* | **6.72** | 8.30 | **0.5487** | **EXPLORATORY** | Fails guardrails: major MAE $8.30 > 8.18\\text{ kt}$, loss $16.51 > 15.99$. Members selected on VAL. Gain ($0.0044$) is within seed noise. |\n"
    text = text.replace(target, target + present_only_row)

# 3. Update Section 5.1 Component Ablations Table & Narrative
old_sec_5_1 = """### 5.1 Architectural Component Ablations (Spatial Graph, Cross-Modal Fusion, Temporal Transformer)
*Source file:* [reports/final/ablation_table.md](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/ablation_table.md)  
*Source file:* [reports/final/ablation_table.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/ablation_table.csv)  
*Source file:* [reports/final/ablation_bootstrap_vs_s24_ep10.json](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/ablation_bootstrap_vs_s24_ep10.json)

To rigorously isolate the contribution of each key architectural component in TC-GraphFormer, three controlled ablation models were trained from `pretrained_backbone.pt` using the exact S24 recipe (24-epoch cosine schedule, LR $3\\times 10^{-4}$, weight decay $10^{-4}$, batch 32 x accum 2 = 64, FP16 AMP, gradient clipping 1.0, seed 42, early stopping patience 5 on global VAL loss, V1 loss with $ri\\_pos\\_weight=18.10$):
1. **No Spatial Polar Graph (`s24_no_graph_seed42`):** Bypasses the 2-layer GCN message passing over the 16 polar sectors and 32 physical edges, replacing it with sector mean pooling. Evaluates whether the physical tangential/radial topology is essential for asymmetry modeling.
2. **No Cross-Modal Transformer (`s24_no_fusion_seed42`):** Bypasses the 4-head cross-modal transformer fusion across the 5 heterogeneous sensors (IR, PMW, GPROF, Radar, Env), substituting simple modality mean pooling. Tests whether inter-sensor contextual cross-attention is required.
3. **No Temporal Transformer (`s24_no_temporal_seed42`):** Bypasses the 2-layer continuous-time causal temporal transformer over $T \\le 4$ historical overpasses, retaining only the latest anchor observation ($T=1$). Tests whether convective trend modeling over the prior 72 hours drives forecasting skill.

#### Component Ablation Benchmark Table (VAL Partition)

| Model Configuration | Ablated Component | Checkpoint Epoch | VAL Loss | Wind MAE (kt) | Major MAE (kt) | Pressure MAE (hPa) | dV24 MAE (kt) | RI PR-AUC | RI Brier | +24h Track (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer Full (S24 Seed 42)** | **None (Full Architecture)** | **10** | **15.9896** | **6.85** | **7.68** | 5.75 | **9.86** | **0.5511** | **0.0393** | **212.88** |
| **TC-GraphFormer (`no_graph`)** | No Spatial Polar Graph (Sector Pooling) | 5 | 16.4930 | 7.21 | 8.47 | 5.64 | 9.98 | 0.4196 | 0.0427 | 214.00 |
| **TC-GraphFormer (`no_fusion`)** | No Cross-Modal Fusion (Modality Pooling) | 3 | 16.0701 | 7.43 | 7.33 | 6.15 | 10.39 | 0.3831 | 0.0409 | 216.26 |
| **TC-GraphFormer (`no_temporal`)** | No Temporal Attention (Anchor T=1 Only) | 5 | 17.8388 | 7.67 | 9.53 | **5.28** | 10.49 | 0.4151 | 0.0415 | 213.74 |

#### Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Full TC-GraphFormer
*Deltas defined as $\\Delta = \\text{Ablation} - \\text{Full Model (S24 Ep10)}$. Asterisk (*) denotes statistically significant degradation at $\\alpha=0.05$ (95% CI excludes 0).*

| Ablated Component | Wind MAE $\\Delta$ (kt) [95% CI] | Major Hurricane MAE $\\Delta$ (kt) [95% CI] | Pressure MAE $\\Delta$ (hPa) [95% CI] | dV24 MAE $\\Delta$ (kt) [95% CI] | RI PR-AUC $\\Delta$ [95% CI] | +24h Track $\\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **No Spatial Polar Graph** | +0.36 [-0.05, +0.67] | +0.79 [-0.89, +2.64] | -0.12 [-0.75, +0.39] | +0.13 [-0.25, +0.60] | -0.1314 [-0.2307, +0.0611] | +1.12 [-1.12, +3.93] |
| **No Cross-Modal Transformer** | +0.58 [-0.28, +1.44] | -0.35 [-1.71, +2.21] | +0.40 [-0.97, +1.38] | **+0.54 [+0.14, +1.16]*** | -0.1680 [-0.2690, +0.0767] | +3.38 [-0.48, +7.15] |
| **No Temporal Transformer** | **+0.82 [+0.27, +1.26]*** | **+1.85 [+0.79, +4.22]*** | -0.47 [-1.18, +0.03] | **+0.63 [+0.19, +1.21]*** | -0.1360 [-0.2565, +0.0784] | +0.85 [-3.13, +5.64] |

#### Scientific Findings from Architectural Ablations

1. **Continuous-Time Temporal Modeling is Essential for Multi-Task Intensity Skill:**
   - Removing the 2-layer temporal transformer results in the most severe degradation across all evaluated architectures, causing validation loss to spike by $+1.8492$ (from $15.9896$ to $17.8388$).
   - Three independent multi-task targets suffer statistically significant degradation under paired cluster bootstrap: overall wind MAE worsens by $+0.82\\text{ kt}$ ($[+0.27, +1.26]^*$), major hurricane MAE degrades by $+1.85\\text{ kt}$ ($[+0.79, +4.22]^*$), and $\\Delta V_{24\\text{h}}$ intensity change error worsens by $+0.63\\text{ kt}$ ($[+0.19, +1.21]^*$).
   - This proves empirically that tracking convective history across asynchronous overpasses ($T \\le 4$) is the primary driver of forward intensity prediction.
2. **Cross-Modal Attention Fusion Governs Intensification Dynamics:**
   - Replacing cross-modal transformer fusion with unweighted modality mean pooling causes a statistically significant degradation in 24-hour intensity change estimation: $\\Delta V_{24\\text{h}}$ MAE worsens by $+0.54\\text{ kt}$ ($[+0.14, +1.16]^*$).
   - Rapid Intensification PR-AUC plummets from $0.5511$ down to $0.3831$ ($\\Delta = -0.1680$), and +24h track error increases by $+3.38\\text{ km}$ to $216.26\\text{ km}$.
   - Cross-modal attention is therefore indispensable for synthesizing complementary thermal (IR), microphysical (PMW/GPROF), and synoptic (ENV) signals.
3. **Spatial Polar Graph Enforces Convective Symmetry:**
   - Removing the spatial polar graph network increases overall validation loss by $+0.5034$ (from $15.9896$ to $16.4930$).
   - Both wind MAE (from $6.85$ to $7.21\\text{ kt}$, $+0.36\\text{ kt}$) and major hurricane MAE (from $7.68$ to $8.47\\text{ kt}$, $+0.79\\text{ kt}$) suffer degradations, while RI PR-AUC declines from $0.5511$ to $0.4196$ ($-0.1314$).
   - The topological polar sector graph provides crucial geometric inductive bias that stabilizes intensity estimation in highly structured core convection regimes."""

new_sec_5_1 = """### 5.1 Architectural Component Ablations (Spatial Graph, Cross-Modal Fusion, Temporal Transformer)
*Source file:* [reports/final/ablation_table.md](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/ablation_table.md)  
*Source file:* [reports/final/ablation_table.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/ablation_table.csv)  
*Source file:* [reports/final/ablation_bootstrap_vs_s24_ep10.json](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/ablation_bootstrap_vs_s24_ep10.json)

To rigorously isolate the contribution of each key architectural tier in TC-GraphFormer, three controlled ablation models were trained from `pretrained_backbone.pt` using the exact S24 recipe (24-epoch cosine schedule, LR $3\\times 10^{-4}$, weight decay $10^{-4}$, batch 32 x accum 2 = 64, FP16 AMP, gradient clipping 1.0, seed 42, early stopping patience 5 on global VAL loss, V1 loss with $ri\\_pos\\_weight=18.10$).

> [!NOTE]
> **Single-Seed Ablation Caveat & Seed-Spread Comparison:**  
> All three ablations were trained as single-seed models (seed 42). To avoid attribution errors, their performance must be benchmarked not only against the best single-seed checkpoint (S24 Seed 42 Ep10: $15.9896$), but also against the **S24 3-seed mean ($16.76 \\pm 0.67$)** and the **S24 3-seed ensemble ($15.2303$)**.

1. **No Spatial Polar Graph (`s24_no_graph_seed42`, Single Seed):** Bypasses the 2-layer GCN message passing over the 16 polar sectors and 32 physical edges, replacing it with sector mean pooling. Evaluates whether physical tangential/radial edge connectivity improves asymmetry modeling.
2. **No Cross-Modal Transformer (`s24_no_fusion_seed42`, Single Seed):** Bypasses the 4-head cross-modal transformer fusion across the 5 heterogeneous sensors (IR, PMW, GPROF, Radar, Env), substituting simple modality mean pooling. Tests whether inter-sensor contextual cross-attention is beneficial.
3. **No Temporal Transformer (`s24_no_temporal_seed42`, Single Seed):** Bypasses the 2-layer continuous-time causal temporal transformer over $T \\le 4$ historical overpasses, retaining only the latest anchor observation ($T=1$). Tests whether convective trend modeling over the prior 72 hours drives forecasting skill.

#### Component Ablation Benchmark Table (VAL Partition: 17 Storms, 1,815 Observations)

| Model Configuration | Ablated Component | Evaluation Mode & Seed | Checkpoint Epoch | VAL Loss | Wind MAE (kt) | Major MAE (kt) | Pressure MAE (hPa) | dV24 MAE (kt) | RI PR-AUC | RI Brier | +24h Track (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 (3-Seed Mean ± Std)** | Full Architecture | 3 Seeds (42, 43, 44) | — | **16.76 ± 0.67** | **7.28 ± 0.39** | **7.91 ± 0.27** | **5.90 ± 0.46** | **10.00 ± 0.15** | **0.5074 ± 0.0438** | **0.0423 ± 0.0065** | **213.17 ± 0.91** |
| **TC-GraphFormer S24 3-Seed Ens (Primary)** | Full Architecture | 3-Seed VAL Ensemble | — | **15.2303** | **6.86** | **7.21** | **5.51** | **9.63** | **0.6015** | **0.0371** | **212.99** |
| **TC-GraphFormer Full (S24 Seed 42 Ep10)** | Full Architecture | Single Seed 42 | **10** | **15.9896** | **6.85** | **7.68** | 5.75 | **9.86** | **0.5511** | **0.0393** | **212.88** |
| **TC-GraphFormer (`no_graph`)** | No Spatial Polar Graph (Sector Pooling) | Single Seed 42 | 5 | 16.4930 | 7.21 | 8.47 | 5.64 | 9.98 | 0.4196 | 0.0427 | 214.00 |
| **TC-GraphFormer (`no_fusion`)** | No Cross-Modal Fusion (Modality Pooling) | Single Seed 42 | 3 | 16.0701 | 7.43 | 7.33 | 6.15 | 10.39 | 0.3831 | 0.0409 | 216.26 |
| **TC-GraphFormer (`no_temporal`)** | No Temporal Attention (Anchor T=1 Only) | Single Seed 42 | 5 | 17.8388 | 7.67 | 9.53 | **5.28** | 10.49 | 0.4151 | 0.0415 | 213.74 |

#### Per-Seed Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Single-Seed Reference (S24 Ep10)
*Deltas defined as $\\Delta = \\text{Ablation (Seed 42)} - \\text{Full Model (Seed 42 Ep10)}$. Labeled as **per-seed** paired comparisons. Asterisk (*) denotes statistically significant degradation at $\\alpha=0.05$ (95% CI excludes 0).*

| Ablated Component (Single Seed 42) | Wind MAE $\\Delta$ (kt) [95% CI] | Major Hurricane MAE $\\Delta$ (kt) [95% CI] | Pressure MAE $\\Delta$ (hPa) [95% CI] | dV24 MAE $\\Delta$ (kt) [95% CI] | RI PR-AUC $\\Delta$ [95% CI] | +24h Track $\\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **No Spatial Polar Graph (Sector Mean Pooling)** | +0.36 [-0.05, +0.67] | +0.79 [-0.89, +2.64] | -0.12 [-0.75, +0.39] | +0.13 [-0.25, +0.60] | -0.1314 [-0.2307, +0.0611] | +1.12 [-1.12, +3.93] |
| **No Cross-Modal Transformer (Modality Mean Pooling)** | +0.58 [-0.28, +1.44] | -0.35 [-1.71, +2.21] | +0.40 [-0.97, +1.38] | **+0.54 [+0.14, +1.16]*** | -0.1680 [-0.2690, +0.0767] | +3.38 [-0.48, +7.15] |
| **No Temporal Transformer (Anchor T=1 Only)** | **+0.82 [+0.27, +1.26]*** | **+1.85 [+0.79, +4.22]*** | -0.47 [-1.18, +0.03] | **+0.63 [+0.19, +1.21]*** | -0.1360 [-0.2565, +0.0784] | +0.85 [-3.13, +5.64] |

#### Scientific Findings from Architectural Ablations

1. **Both `no_graph` and `no_fusion` Lie Within Seed Noise and Show No Loss Benefit:**
   - Both `no_graph` (VAL loss $16.4930$) and `no_fusion` (VAL loss $16.0701$) fall comfortably within the single-seed random variance of the full S24 architecture ($16.76 \\pm 0.67$). In fact, both single-seed ablations achieve lower validation loss than the 3-seed mean.
   - When compared against single-seed reference S24 Ep10 ($15.9896$), `no_fusion` is within $+0.08$ and `no_graph` is within $+0.50$ (well under the $\\pm 0.67$ seed standard deviation).
   - Consequently, **neither the polar spatial graph nor the cross-modal transformer fusion demonstrates a statistically meaningful loss benefit over simple pooling** under single-seed evaluation.
   - Only `no_temporal` (VAL loss $17.8388$) clearly degrades beyond seed noise ($+1.08$ above the 3-seed mean and $+1.85$ above Ep10).
2. **Continuous-Time Temporal Modeling Governs Intensity Forecasting Skill:**
   - Disabling multi-overpass temporal attention ($T=1$ anchor only) causes unambiguous performance degradation across all core intensity metrics.
   - Three independent targets suffer statistically significant degradation under per-seed paired cluster bootstrap: overall wind MAE worsens by $+0.82\\text{ kt}$ ($[+0.27, +1.26]^*$), major hurricane MAE degrades by $+1.85\\text{ kt}$ ($[+0.79, +4.22]^*$), and $\\Delta V_{24\\text{h}}$ intensity change error worsens by $+0.63\\text{ kt}$ ($[+0.19, +1.21]^*$).
   - This empirically confirms that tracking convective trend history across asynchronous overpasses ($T \\le 4$) is the primary validated driver of multi-task intensity skill.
3. **Cross-Modal Attention Specifically Supports Intensity Change Dynamics:**
   - Replacing cross-modal transformer fusion with unweighted modality mean pooling causes a statistically significant degradation in 24-hour intensity change estimation: $\\Delta V_{24\\text{h}}$ MAE worsens by $+0.54\\text{ kt}$ ($[+0.14, +1.16]^*$).
   - RI PR-AUC declines from $0.5511$ down to $0.3831$ ($\\Delta = -0.1680$, although the 95% bootstrap CI $[-0.2690, +0.0767]$ includes zero), and +24h track error increases by $+3.38\\text{ km}$ to $216.26\\text{ km}$.
   - While cross-modal attention does not reduce global multi-task loss compared to mean pooling, it specifically assists dynamic intensification targets.
4. **Spatial Polar Graph Modulates Circulation Symmetry:**
   - Removing the spatial polar graph network leads to slight point degradations in wind MAE ($+0.36\\text{ kt}$) and major hurricane MAE ($+0.79\\text{ kt}$), but neither difference reaches statistical significance under paired storm-cluster bootstrap (both 95% CIs cross zero).
   - The polar graph network functions primarily as a structured geometric constraint rather than a global loss reducer."""

text = text.replace(old_sec_5_1, new_sec_5_1)

# 4. Update Section 6.2 (Baselines) - Add specifications, explain 12.55 vs 12.09, add ensemble bootstrap table
old_sec_6_2_header = """### 6.2 Rigorous Standard Baseline Comparisons
*Source file:* [reports/final/baseline_comparison.md](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/baseline_comparison.md)  
*Source file:* [reports/final/baseline_comparison.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/baseline_comparison.csv)

To evaluate whether the architectural complexity of TC-GraphFormer (polar-sector tokens, cross-modal attention, and spatial graph message passing) delivers genuine skill over established modeling paradigms, we trained and benchmarked two deep learning architectures and three meteorological baselines under the exact same data partitions (10,545 TRAIN / 1,815 VAL sequences), training schedule (24-epoch cosine schedule, LR $3\\times 10^{-4}$, FP16 AMP, effective batch 64), loss weighting, and target masks:
1. **CNNLSTM (2.25M parameters, 0.75x):** Reuses the 5 modality encoders; applies global average pooling (GAP) to 128-d vectors, concatenates present modalities (with presence indicators) to a 645-d vector, projects to 128-d, and feeds a 2-layer LSTM ($h=128$) across $T \\le 4$ overpasses.
2. **ConvLSTM (2.38M parameters, 0.80x):** Reuses the 5 modality encoders; maintains spatial resolution ($32 \\times 32$), applies a spatio-temporal ConvLSTM cell ($h=64$, $3\\times 3$ kernel) over $T$, followed by spatial pooling to the identical multi-task heads.
3. **Tabular GBDT:** Histogram Gradient Boosted Decision Tree (LightGBM/HistGradientBoosting) trained on 17 causal kinematic, coordinate, seasonal, and prior-observation features ($V_{t-1}, P_{t-1}$).
4. **Climatology & Persistence:** Climatology predicts the historical training set mean; Persistence carries over the previous overpass state ($V_t = V_{t-1}$).
5. **Causal Velocity Track Baseline:** Extrapolates storm position linearly using translation velocity derived strictly from historical fixes prior to observation time ($213.15\\text{ km}$ at +24h)."""

new_sec_6_2_header = """### 6.2 Rigorous Standard Baseline Comparisons
*Source file:* [reports/final/baseline_comparison.md](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/baseline_comparison.md)  
*Source file:* [reports/final/baseline_comparison.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/baseline_comparison.csv)

To evaluate whether the spatiotemporal architecture of TC-GraphFormer delivers genuine skill over established modeling paradigms, we trained and benchmarked two deep learning architectures and three meteorological baselines under the exact same data partitions (10,545 TRAIN / 1,815 VAL observations across 17 storms), training schedule (24-epoch cosine schedule, LR $3\\times 10^{-4}$, FP16 AMP, effective batch 64), loss weighting, and target masks:
1. **CNNLSTM (2.25M parameters, 0.75x):** Reuses the 5 modality encoders; applies global average pooling (GAP) to 128-d vectors, concatenates present modalities (with presence indicators) to a 645-d vector, projects to 128-d, and feeds a 2-layer LSTM ($h=128$) across $T \\le 4$ overpasses.
2. **ConvLSTM (2.38M parameters, 0.80x):** Reuses the 5 modality encoders; maintains spatial resolution ($32 \\times 32$), applies a spatio-temporal ConvLSTM cell ($h=64$, $3\\times 3$ kernel) over $T$, followed by spatial pooling to the identical multi-task heads.
3. **Tabular GBDT (17 Causal Features, NO IMAGERY):** Histogram Gradient Boosted Decision Tree (HistGradientBoosting) trained on 17 causal scalar features: `storm_latitude`, `storm_longitude`, `sin_lat`, `cos_lat`, `hemisphere`, `log_land_dist`, `storm_speed_mps`, `u_trans`, `v_trans`, `prev_intensity_vmax`, `prev_pressure_hpa`, `prev_time_diff_hours`, `prev_dv_rate`, `month`, `day_of_year`, `basin_code`, `season`. **Ingests zero satellite imagery, zero microwave channels, zero radar volumes, and zero gridded atmospheric fields.**
4. **Task-Specific Persistence Definitions:**
   - *Current Intensity ($V_{\\max}$ at $t_0$):* Lag-1 overpass carryover $\\hat{V}_{\\max}(t_0) = V_{\\max}(t_{\\text{prev}})$ (with training mean fallback $55.20\\text{ kt}$ if $t=0$). Overpass nowcasting MAE is $1.61\\text{ kt}$. When evaluated as a 24-hour future forecast $\\hat{V}_{\\max}(t+24\\text{h}) = V_{\\max}(t_0)$, persistence MAE is **$12.09\\text{ kt}$** (exact mean absolute 24h intensity change $|\\Delta V_{24\\text{h}}|$).
   - *Current Pressure ($P_{\\min}$ at $t_0$):* Lag-1 overpass carryover $\\hat{P}_{\\min}(t_0) = P_{\\min}(t_{\\text{prev}})$ ($0.97\\text{ hPa}$).
   - *24h Intensity Change ($\\Delta V_{24\\text{h}}$):* Zero-change persistence $\\widehat{\\Delta V}_{24\\text{h}} = 0\\text{ kt}$ ($12.38\\text{ kt}$).
   - *Rapid Intensification (RI at +24h):* Zero-event prevalence $\\hat{P}(\\text{RI}) = 0.0$ ($0.0436$ PR-AUC).
   - *Stage:* Lag-1 stage carryover ($20.00\\%$ balanced accuracy).
   - *Track Displacement (+24h):* Stationary persistence $\\Delta x = 0, \\Delta y = 0$ ($477.87\\text{ km}$ geodesic error).
5. **Causal Velocity Track Baseline:** Extrapolates storm position linearly along historical translation velocity vector ($213.15\\text{ km}$ at +24h).

#### Why Tabular GBDT 24h Wind MAE (12.55 kt) Exceeds Persistence (12.09 kt)
- In tropical cyclones, intensity changes slowly over short intervals, yielding high vortex inertia ($r > 0.90$). The identity mapping of lag-1 persistence $V(t+24\\text{h}) = V(t)$ incurs zero estimation variance.
- When forecasting 24h ahead purely from tabular metadata without spatial cloud imagery, recursive tree partitioning over 75 heterogeneous training storms introduces regression-to-the-mean shrinkage and out-of-distribution binning variance, slightly inflating 24h error ($12.55\\text{ kt}$) over pure vortex persistence ($12.09\\text{ kt}$).
- In contrast, for overpass nowcasting ($t_0$) where $V(t_{\\text{prev}})$ is available ~1-3h prior, GBDT achieves $1.15\\text{ kt}$ vs. persistence $1.61\\text{ kt}$ by adjusting the carryover using translation velocity and elapsed time $\\Delta t$."""

text = text.replace(old_sec_6_2_header, new_sec_6_2_header)

# Update Table 9 (Baseline table) notes and Table 10 headings
text = text.replace(
    "#### Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. TC-GraphFormer S24 Ep10",
    "#### Per-Seed Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Single-Seed Reference (S24 Ep10)\n*Labeled as **per-seed** paired bootstrap comparisons.*"
)

# Add Table 10b Ensemble-Level Paired Bootstrap Table
ensemble_bootstrap_table = """
#### Ensemble-Level Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Primary Model (S24 3-Seed Ensemble)
*Deltas defined as $\\Delta = \\text{Baseline} - \\text{TC-GraphFormer S24 3-Seed Ensemble}$. Labeled as **seed-pooled / ensemble-level** paired comparisons. Asterisk (*) denotes statistically significant difference at $\\alpha=0.05$.*

| Baseline Model | Wind MAE $\\Delta$ (kt) [95% CI] | Major Hurricane MAE $\\Delta$ (kt) [95% CI] | Pressure MAE $\\Delta$ (hPa) [95% CI] | dV24 MAE $\\Delta$ (kt) [95% CI] | RI PR-AUC $\\Delta$ [95% CI] | +24h Track $\\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNLSTM 3-Seed Ens** | +1.35 [+0.00, +2.57]* | +1.07 [-0.10, +3.29] | +0.86 [+0.03, +1.36]* | +0.78 [+0.23, +1.29]* | -0.1324 [-0.2714, +0.0311] | -0.68 [-2.52, +0.61] |
| **ConvLSTM 3-Seed Ens** | +1.88 [+0.60, +2.71]* | +1.82 [+0.56, +5.29]* | +1.69 [-0.36, +3.21] | +0.57 [-0.24, +1.19] | -0.0870 [-0.1477, +0.0359] | +1.39 [-5.64, +5.87] |
| **Tabular GBDT (24h Forecast)** | +5.69 [+4.85, +7.03]* | +6.12 [+3.45, +7.02]* | +5.16 [+4.12, +6.48]* | +1.17 [+0.18, +2.61]* | -0.2844 [-0.4803, +0.0461] | +0.17 [-12.49, +7.99] |
| **Climatology** | +17.85 [+9.59, +26.18]* | +60.71 [+57.81, +63.14]* | +13.42 [+6.05, +20.58]* | +2.76 [+1.02, +5.34]* | -0.5579 [-0.7101, -0.1457]* | +0.17 [-12.49, +7.99] |
| **Persistence (24h Forecast)** | +5.23 [+4.38, +6.38]* | +5.45 [+1.32, +6.55]* | +5.03 [+4.02, +6.25]* | +2.75 [+1.00, +5.33]* | -0.5579 [-0.7101, -0.1457]* | +264.89 [+223.84, +315.49]* |
"""

if "Ensemble-Level Paired Storm-Cluster Bootstrap CIs" not in text:
    target = "*\\*Statistically significant at $\\alpha=0.05$ (95% CI excludes zero).*\n\n### 6.3 Per-Basin Performance"
    text = text.replace(target, "*\\*Statistically significant at $\\alpha=0.05$ (95% CI excludes zero).*\n" + ensemble_bootstrap_table + "\n### 6.3 Per-Basin Performance")

# 5. Update Section 6.5 Missing-Sensor Robustness text
old_missing_text = """**Critical Structural Resilience Finding:**
When all four satellite imagery modalities (IR, PMW, GPROF, Radar) are completely absent, retaining only ERA5 synoptic environmental fields:
- TC-GraphFormer's major-hurricane MAE degrades from $7.68\\text{ kt}$ to **$15.67\\text{ kt}$** ($+7.99\\text{ kt}$ delta).
- CNNLSTM collapses from $9.70\\text{ kt}$ to **$49.88\\text{ kt}$** ($+40.18\\text{ kt}$ delta).
- ConvLSTM collapses from $8.96\\text{ kt}$ to **$42.85\\text{ kt}$** ($+33.89\\text{ kt}$ delta).
This demonstrates that TC-GraphFormer's cross-modal dynamic key-padding masks and sector gating prevent unobserved modalities from poisoning feature representation space, whereas naive concatenation and recurrent convolutions suffer catastrophic feature collapse."""

new_missing_text = """**Critical Structural Resilience Finding & Out-of-Distribution Caveat:**
In the training partition, passive microwave (PMW) observations are present in 98.6% of valid overpasses, and environmental reanalysis (ERA5) in 97.4%. Consequently, evaluation-time sensor dropping (zeroing out an entire modality) constitutes an **out-of-distribution (OOD) perturbation for all evaluated models**.

When all four satellite imagery modalities (IR, PMW, GPROF, Radar) are completely absent, retaining only ERA5 synoptic environmental fields:
- TC-GraphFormer's major-hurricane MAE degrades from $7.68\\text{ kt}$ to **$15.67\\text{ kt}$** ($+7.99\\text{ kt}$ delta).
- CNNLSTM collapses from $9.70\\text{ kt}$ to **$49.88\\text{ kt}$** ($+40.18\\text{ kt}$ delta).
- ConvLSTM collapses from $8.96\\text{ kt}$ to **$42.85\\text{ kt}$** ($+33.89\\text{ kt}$ delta).

Under severe satellite dropouts, TC-GraphFormer **degrades more gracefully; the exact latent isolation mechanism remains untested** against explicit modality-dropout training or active domain adaptation."""

text = text.replace(old_missing_text, new_missing_text)

# Save updated report
with open(REPORT_PATH, "w", encoding="utf-8") as f:
    f.write(text)

print("Successfully updated TC_GraphFormer_Research_Report.md!")

