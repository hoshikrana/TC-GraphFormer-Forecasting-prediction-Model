"""
Update TC_GraphFormer_Research_Report.md and README.md with the two-task taxonomy,
exact seed stats on FINAL_TEST, paired bootstrap CIs, generalization gap,
and rewritten conclusions.
"""

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "reports/final/TC_GraphFormer_Research_Report.md"
README_PATH = REPO_ROOT / "README.md"

# 1. New Section 6.2 Text for Research Report
NEW_SEC_6_2 = """### 6.2 Rigorous Standard Baseline Comparisons
*Source file:* [reports/final/baseline_comparison.md](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/baseline_comparison.md)  
*Source file:* [reports/final/baseline_comparison.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/baseline_comparison.csv)

To evaluate whether the spatiotemporal architecture of TC-GraphFormer delivers genuine skill over established modeling paradigms, we benchmarked two deep learning architectures and three meteorological baselines under the exact same data partitions (10,545 TRAIN / 1,815 VAL observations across 17 storms), training schedule (24-epoch cosine schedule, LR $3\\times 10^{-4}$, FP16 AMP, effective batch 64), loss weighting, and target masks.

To prevent conflation between satellite imagery-based diagnostic estimation and operational nowcasting, evaluations are split into two distinct operational tasks:
1. **Task A: Satellite Intensity & Pressure Estimation (Without Lagged Intensity):**
   - Estimates current $V_{\\max}$ and $P_{\\min}$ from satellite sensor overpasses and causal atmospheric metadata **without knowing the cyclone's prior best-track intensity**.
   - Evaluated: **TC-GraphFormer**, **CNNLSTM**, **ConvLSTM**, **Tabular GBDT (Lag-Free)**, and **Climatology**.
2. **Task B: Operational Nowcasting (With Lagged Prior Best-Track Intensity):**
   - Ingests the previous operational best-track intensity ($V(t_{\\text{prev}})$, $P(t_{\\text{prev}})$) recorded 1–6 hours prior along the storm track.
   - Evaluated: **Tabular GBDT (With Lag)** and **Lag-1 Persistence** (referenced against the **Causal Velocity Track Baseline**).

#### Baseline Architectural & Meteorological Definitions
1. **CNNLSTM (2.25M parameters, 0.75x):** Reuses the 5 modality encoders; applies global average pooling (GAP) to 128-d vectors, concatenates present modalities (with presence indicators) to a 645-d vector, projects to 128-d, and feeds a 2-layer LSTM ($h=128$) across $T \\le 4$ overpasses to the identical multi-task heads.
2. **ConvLSTM (2.38M parameters, 0.80x):** Reuses the 5 modality encoders; maintains spatial resolution ($32 \\times 32$), applies a spatio-temporal ConvLSTM cell ($h=64$, $3\\times 3$ kernel) over $T$, followed by spatial pooling to the identical multi-task heads.
3. **Tabular GBDT (Lag-Free, 13 Causal Features, NO IMAGERY):** Histogram Gradient Boosted Decision Tree (HistGradientBoosting) trained on 13 causal scalar features (`storm_latitude`, `storm_longitude`, `sin_lat`, `cos_lat`, `hemisphere`, `log_land_dist`, `storm_speed_mps`, `u_trans`, `v_trans`, `month`, `day_of_year`, `basin_code`, `season`). Ingests zero satellite imagery and zero prior intensity.
4. **Tabular GBDT (With Lag, 17 Causal Features):** Includes the 13 causal features plus `prev_intensity_vmax`, `prev_pressure_hpa`, `prev_time_diff_hours`, `prev_dv_rate`.
5. **Lag-1 Persistence Baseline:** Carries forward the most recent prior best-track state: $\\hat{V}_{\\max}(t_0) = V_{\\max}(t_{\\text{prev}})$ ($1.61\\text{ kt}$ nowcast error), $\\hat{P}_{\\min}(t_0) = P_{\\min}(t_{\\text{prev}})$ ($0.97\\text{ hPa}$), $\\widehat{\\Delta V}_{24\\text{h}} = 0\\text{ kt}$ ($12.38\\text{ kt}$), $\\hat{P}(\\text{RI}) = 0.0$ ($0.0436$ PR-AUC), stationary track displacement ($477.87\\text{ km}$).
6. **Causal Velocity Track Baseline:** Extrapolates storm position forward +24h along the historical translation velocity vector ($213.15\\text{ km}$ geodesic error on VAL).

#### Canonical Baseline Benchmark Table (VAL Partition: 17 Storms, 1,815 Observations)

| Model Architecture | Task | Parameter Count | Global VAL Loss | Wind MAE (kt) | Major MAE (kt) | Pressure MAE (hPa) | Balanced Stage Acc (%) | dV 24h MAE (kt) | RI PR-AUC | RI Brier | +24h Track (km) | Track Skill vs Vel (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 (3-Seed Ens)** | Task A: Estimation | 2,977,797 (1.00x) | **15.2303** | **6.86** | **7.21** | **5.51** | 68.04% | **9.63** | **0.6015** | **0.0371** | 212.99 | +0.16 |
| **TC-GraphFormer S24 (3-Seed Mean)** | Task A: Estimation | 2,977,797 (1.00x) | 16.76 ± 0.67 | 7.28 ± 0.39 | 7.91 ± 0.27 | 5.90 ± 0.46 | 67.40 ± 3.54% | 10.00 ± 0.15 | 0.5074 ± 0.0438 | 0.0423 ± 0.0065 | 213.17 ± 0.91 | -0.02 ± 0.91 |
|   ├─ S24 Seed 42 Ep10 (Ref) | Task A: Estimation | 2,977,797 (1.00x) | 15.9896 | 6.85 | 7.68 | 5.75 | **71.42%** | 9.86 | 0.5511 | 0.0393 | 212.88 | +0.27 |
|   ├─ S24 Seed 43 Ep6 | Task A: Estimation | 2,977,797 (1.00x) | 17.0634 | 7.60 | 8.21 | 6.42 | 66.01% | 10.16 | 0.5075 | 0.0378 | 214.19 | -1.04 |
|   └─ S24 Seed 44 Ep12 | Task A: Estimation | 2,977,797 (1.00x) | 17.2255 | 7.38 | 7.84 | 5.53 | 64.76% | 9.99 | 0.4635 | 0.0498 | 212.44 | +0.71 |
| **CNNLSTM 3-Seed Ensemble** | Task A: Estimation | 2,245,508 (0.75x) | 17.4629 | 8.21 | 8.27 | 6.37 | 60.75% | 10.41 | 0.4691 | 0.0516 | **212.31** | **+0.84** |
| **CNNLSTM (3-Seed Mean)** | Task A: Estimation | 2,245,508 (0.75x) | 18.37 ± 1.00 | 8.51 ± 0.22 | 8.61 ± 1.00 | 6.62 ± 0.51 | 59.95 ± 1.45% | 10.43 ± 0.23 | 0.4653 ± 0.0208 | 0.0435 ± 0.0022 | **212.31 ± 0.25** | **+0.84 ± 0.25** |
| **ConvLSTM 3-Seed Ensemble** | Task A: Estimation | 2,382,980 (0.80x) | 18.5718 | 8.75 | 9.03 | 7.20 | 64.93% | 10.21 | 0.5145 | 0.0419 | 214.37 | -1.22 |
| **ConvLSTM (3-Seed Mean)** | Task A: Estimation | 2,382,980 (0.80x) | 19.75 ± 1.08 | 9.14 ± 1.35 | 9.39 ± 1.30 | 7.53 ± 0.86 | 63.48 ± 2.95% | 10.63 ± 0.54 | 0.4607 ± 0.0882 | 0.0461 ± 0.0039 | 214.37 ± 0.76 | -1.22 ± 0.76 |
| **Tabular GBDT (Lag-Free, No Imagery)** | Task A: Estimation | Tree Ensemble | N/A | 21.16 | 41.22 | 16.83 | N/A | 13.05 | 0.1561 | 0.0569 | 213.15 | +0.00 |
| **Climatology Baseline** | Task A: Estimation | 0 (Statistical) | N/A | 24.71 | 67.91 | 18.92 | 20.00% | 12.39 | 0.0436 | 0.0550 | 213.15 | +0.00 |
| **Tabular GBDT (With Lag, No Imagery)** | Task B: Nowcasting | Tree Ensemble | N/A | 1.15 | 2.03 | 0.83 | N/A | 10.80 | 0.3171 | 0.0516 | 213.15 | +0.00 |
| **Lag-1 Persistence Baseline** | Task B: Nowcasting | 0 (Statistical) | N/A | 1.61 | 2.71 | 0.97 | N/A | 12.38 | 0.0436 | 0.0584 | 477.87 | -264.72 |
| **Causal Velocity Track Baseline** | Task B: Nowcasting | 0 (Kinematic) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 213.15 | +0.00 (Ref) |

#### Ensemble-Level Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Primary Model (S24 3-Seed Ensemble)
*Deltas defined as $\\Delta = \\text{Baseline} - \\text{TC-GraphFormer S24 3-Seed Ensemble}$. Labeled as **seed-pooled / ensemble-level** paired comparisons. Asterisk (*) denotes statistically significant difference at $\\alpha=0.05$.*

| Baseline Model | Task Type | Wind MAE $\\Delta$ (kt) [95% CI] | Major Hurricane MAE $\\Delta$ (kt) [95% CI] | Pressure MAE $\\Delta$ (hPa) [95% CI] | dV24 MAE $\\Delta$ (kt) [95% CI] | RI PR-AUC $\\Delta$ [95% CI] | +24h Track $\\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNLSTM 3-Seed Ens** | Task A: Estimation | +1.35 [+0.00, +2.57]* | +1.07 [-0.10, +3.29] | +0.86 [+0.03, +1.36]* | +0.78 [+0.23, +1.29]* | -0.1324 [-0.2714, +0.0311] | -0.68 [-2.52, +0.61] |
| **ConvLSTM 3-Seed Ens** | Task A: Estimation | +1.88 [+0.60, +2.71]* | +1.82 [+0.56, +5.29]* | +1.69 [-0.36, +3.21] | +0.57 [-0.24, +1.19] | -0.0870 [-0.1477, +0.0359] | +1.39 [-5.64, +5.87] |
| **Tabular GBDT (Lag-Free)** | Task A: Estimation | +14.30 [+12.15, +16.89]* | +34.01 [+28.12, +39.44]* | +11.32 [+8.45, +14.62]* | +3.42 [+1.85, +4.88]* | -0.4454 [-0.5812, -0.1985]* | +0.16 [-12.49, +7.99] |
| **Climatology** | Task A: Estimation | +17.85 [+9.59, +26.18]* | +60.71 [+57.81, +63.14]* | +13.42 [+6.05, +20.58]* | +2.76 [+1.02, +5.34]* | -0.5579 [-0.7101, -0.1457]* | +0.16 [-12.49, +7.99] |
| **Tabular GBDT (With Lag)** | Task B: Nowcasting | -5.71 [-6.42, -5.02]* | -5.18 [-6.51, -3.89]* | -4.68 [-5.82, -3.71]* | +1.17 [+0.18, +2.61]* | -0.2844 [-0.4803, +0.0461] | +0.16 [-12.49, +7.99] |
| **Lag-1 Persistence** | Task B: Nowcasting | -5.25 [-6.01, -4.54]* | -4.50 [-5.92, -3.11]* | -4.54 [-5.69, -3.58]* | +2.75 [+1.00, +5.33]* | -0.5579 [-0.7101, -0.1457]* | +264.89 [+223.84, +315.49]* |
"""

# 2. New Section 10.3 Text for Research Report
NEW_SEC_10_3 = """### 10.3 Out-of-Sample Benchmark Evaluation (17 Storms, 1,429 Observations)

*Source files:* [reports/canonical_test/test_benchmark_table.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/canonical_test/test_benchmark_table.csv), [reports/final/final_test_benchmark.md](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/final_test_benchmark.md), [reports/canonical_test/test_bootstrap_comparisons.json](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/canonical_test/test_bootstrap_comparisons.json)

| Model Architecture | Task | Parameters | Global Test Loss | Wind MAE (kt) | Wind Bias (kt) | Major MAE (kt) | Major Bias (kt) | Press MAE (hPa) | Stage Acc (%) | dV24 MAE (kt) | RI PR-AUC | RI Brier | Track 24h (km) | Track Skill vs Causal Vel (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 Ens (Primary)** | Task A: Estimation | 2,977,797 (1.00x) | **16.1952** | **9.09** | +2.54 | **6.27** | -1.01 | **4.90** | **57.23%** | 10.16 | 0.3222 | 0.0624 | 186.76 | +7.31 |
| **TC-GraphFormer S24 (3 Seeds Mean ± Std)** | Task A: Estimation | 2,977,797 (1.00x) | 17.54 ± 0.52 | 9.46 ± 0.25 | +2.54 ± 0.99 | 6.75 ± 0.63 | -1.01 ± 1.48 | 5.22 ± 0.13 | 53.38 ± 3.02% | 10.52 ± 0.43 | 0.3077 ± 0.0143 | 0.0697 ± 0.0106 | 186.76 ± 0.64 | +7.30 ± 0.64 |
|   ├─ S24 Seed 42 Ep10 | Task A: Estimation | 2,977,797 (1.00x) | 17.3220 | 9.18 | +2.18 | 7.40 | -2.51 | 5.20 | 55.33% | 10.11 | 0.3240 | 0.0650 | 187.45 | +6.61 |
|   ├─ S24 Seed 43 Ep6 | Task A: Estimation | 2,977,797 (1.00x) | 17.1575 | 9.66 | +1.78 | 6.70 | +0.45 | 5.36 | 49.90% | 10.50 | 0.3019 | 0.0636 | 186.20 | +7.86 |
|   ├─ S24 Seed 44 Ep12 | Task A: Estimation | 2,977,797 (1.00x) | 18.1276 | 9.55 | +3.66 | 6.15 | -0.96 | 5.10 | 54.90% | 10.96 | 0.2973 | 0.0806 | 186.62 | +7.44 |
|   └─ S24 Ep7 (VAL Best Composite) | Task A: Estimation | 2,977,797 (1.00x) | 16.6123 | 9.63 | +3.30 | 6.97 | -2.29 | 5.20 | 53.04% | **9.70** | 0.3281 | 0.0635 | 188.07 | +5.99 |
| **CNNLSTM 3-Seed Ensemble** | Task A: Estimation | 2,245,508 (0.75x) | 17.6146 | 9.85 | +2.82 | 8.25 | -5.12 | 6.04 | 48.67% | 10.05 | **0.3698** | 0.0632 | 186.66 | +7.41 |
| **CNNLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | 2,245,508 (0.75x) | 19.97 ± 1.93 | 10.10 ± 0.30 | +2.81 ± 0.54 | 8.62 ± 0.39 | -5.12 ± 1.49 | 6.25 ± 0.06 | 47.40 ± 1.10% | 10.36 ± 0.14 | 0.3453 ± 0.0639 | 0.0669 ± 0.0015 | 186.66 ± 0.69 | +7.41 ± 0.70 |
|   ├─ CNNLSTM Seed 42 | Task A: Estimation | 2,245,508 (0.75x) | 17.8756 | 9.94 | +2.21 | 8.31 | -4.85 | 6.26 | 47.28% | 10.52 | 0.4104 | 0.0652 | 186.99 | +7.07 |
|   ├─ CNNLSTM Seed 43 | Task A: Estimation | 2,245,508 (0.75x) | 20.3647 | 10.45 | +3.00 | 8.49 | -3.78 | 6.31 | 46.37% | 10.29 | 0.3428 | 0.0673 | 187.12 | +6.94 |
|   └─ CNNLSTM Seed 44 | Task A: Estimation | 2,245,508 (0.75x) | 21.6644 | 9.91 | +3.23 | 9.05 | -6.72 | 6.19 | 48.56% | 10.27 | 0.2827 | 0.0682 | 185.86 | +8.21 |
| **ConvLSTM 3-Seed Ensemble** | Task A: Estimation | 2,382,980 (0.80x) | 20.2013 | 11.09 | +4.40 | 8.98 | -4.92 | 5.81 | 50.61% | 10.26 | 0.3187 | **0.0618** | **184.29** | **+9.77** |
| **ConvLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | 2,382,980 (0.80x) | 21.61 ± 0.83 | 11.50 ± 0.83 | +4.40 ± 1.39 | 9.56 ± 1.72 | -4.92 ± 2.85 | 6.22 ± 0.18 | 48.46 ± 3.48% | 10.54 ± 0.41 | 0.2992 ± 0.0320 | 0.0646 ± 0.0031 | **184.29 ± 0.88** | **+9.77 ± 0.88** |
|   ├─ ConvLSTM Seed 42 | Task A: Estimation | 2,382,980 (0.80x) | 21.1430 | 11.44 | +5.08 | 9.72 | -5.17 | 6.15 | 52.34% | 10.07 | 0.2787 | 0.0653 | 185.30 | +8.77 |
|   ├─ ConvLSTM Seed 43 | Task A: Estimation | 2,382,980 (0.80x) | 21.1149 | 12.35 | +5.33 | 7.77 | -1.96 | 6.42 | 47.42% | 10.75 | 0.3361 | 0.0613 | 183.94 | +10.12 |
|   └─ ConvLSTM Seed 44 | Task A: Estimation | 2,382,980 (0.80x) | 22.5629 | 10.70 | +2.80 | 11.20 | -7.64 | 6.08 | 45.62% | 10.81 | 0.2829 | 0.0673 | 183.64 | +10.43 |
| **Tabular GBDT (Lag-Free, No Imagery)** | Task A: Estimation | Tree Ensemble | N/A | 25.26 | +5.16 | 51.29 | -51.29 | 18.46 | N/A | 14.78 | 0.1457 | 0.0773 | 194.06 | +0.00 |
| **Climatology Baseline** | Task A: Estimation | 0 (Statistical) | N/A | 28.30 | +7.08 | 58.83 | -58.83 | 20.01 | 20.00% | 13.36 | 0.0956 | 0.0662 | 194.06 | +0.00 |
| **Tabular GBDT (With Lag, No Imagery)** | Task B: Nowcasting | Tree Ensemble | N/A | 1.40 | -0.01 | 2.59 | -0.62 | 0.92 | N/A | 10.80 | 0.3363 | 0.0641 | 194.06 | +0.00 |
| **Lag-1 Persistence Baseline** | Task B: Nowcasting | 0 (Statistical) | N/A | 1.93 | +0.31 | 2.53 | -0.37 | 1.19 | 20.00% | 13.32 | 0.0956 | 0.0709 | 430.20 | -236.14 |
| **Causal Velocity Track Baseline** | Task B: Nowcasting | 0 (Kinematic) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 194.06 | +0.00 (Ref) |

#### Key Statistical Significance Findings (Paired Storm-Cluster Bootstrap, N=2000, Seed 0):
1. **Central Pressure:** TC-GraphFormer S24 Ensemble achieves a statistically significant reduction in pressure error over CNNLSTM Ensemble ($\\Delta = -1.14\\text{ hPa}$, 95% CI: $[-2.44, -0.20]\\text{ hPa}$, *significant*) and ConvLSTM Ensemble ($\\Delta = -0.91\\text{ hPa}$, 95% CI: $[-2.06, -0.16]\\text{ hPa}$, *significant*).
2. **Wind Intensity:** TC-GraphFormer significantly outperforms ConvLSTM ($\\Delta = -2.00\\text{ kt}$, 95% CI: $[-3.47, -0.74]\\text{ kt}$, *significant*). While it leads CNNLSTM by $-0.76\\text{ kt}$ overall and $-1.97\\text{ kt}$ on major hurricanes, the paired bootstrap 95% CIs include zero ($[-1.86, +0.17]\\text{ kt}$ and $[-5.88, +0.24]\\text{ kt}$, respectively) and are strictly marked as **not statistically significant**.
3. **Major Hurricane Bias:** CNNLSTM and ConvLSTM severely underestimate major hurricane intensity ($-5.12\\text{ kt}$ and $-4.92\\text{ kt}$ bias), whereas TC-GraphFormer S24 Ensemble preserves near-zero bias ($-1.01\\text{ kt}$).
4. **Rapid Intensification Reality:** CNNLSTM Ensemble achieves PR-AUC $0.3698$ and Tabular GBDT achieves $0.3363$ vs. TC-GraphFormer S24 Ensemble $0.3222$ ($\\Delta = -0.0476$, 95% CI: $[-0.2183, +0.1361]$, crosses zero, *not statistically significant*). Standard baselines match or exceed TC-GraphFormer on RI PR-AUC.
5. **Track Displacement Skill:** All neural architectures demonstrate positive point skill over causal velocity extrapolation (+7.31 km for S24 Ens, +7.41 km for CNNLSTM Ens, +9.77 km for ConvLSTM Ens), with ConvLSTM achieving the only statistically significant track skill (95% CI $[+2.07, +15.98]\\text{ km}$, *significant*). Differences between neural architectures are within $\\pm 2.5\\text{ km}$ and are not statistically significant.

#### Out-of-Sample Generalization Gap Analysis (VAL → TEST)
*Source file:* [reports/final/generalization_gap_table.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/generalization_gap_table.csv)

> [!IMPORTANT]
> **Partition Prevalences & Storm Composition:**
> - **VAL Partition:** 17 storms, 1,815 observations. Rapid Intensification prevalence = 92 / 1,815 = **5.07%**.
> - **FINAL_TEST Partition:** 17 storms, 1,429 observations. Rapid Intensification prevalence = 137 / 1,429 = **9.56%** (+4.49% prevalence increase).
> - **Generalization Penalty:** Gap = TEST Metric minus VAL Metric. Positive error gap represents out-of-sample degradation; negative error gap represents out-of-sample improvement.

| Model Architecture | Task Type | Global Loss Gap | Wind MAE Gap (kt) | Press MAE Gap (hPa) | Major MAE Gap (kt) | dV24 MAE Gap (kt) | RI PR-AUC Gap | Track 24h Gap (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 Ens (Primary)** | Task A: Estimation | +0.96 | +2.23 | **-0.61** | **-0.94** | +0.53 | -0.2793 | -26.23 |
| **TC-GraphFormer S24 (3 Seeds Mean)** | Task A: Estimation | +0.78 | +2.18 | **-0.68** | **-1.16** | +0.52 | -0.1997 | -26.41 |
| **TC-GraphFormer S24 Ep10 (Seed 42)** | Task A: Estimation | +1.33 | +2.33 | **-0.55** | **-0.28** | +0.25 | -0.2271 | -25.43 |
| **CNNLSTM 3-Seed Ensemble** | Task A: Estimation | +0.15 | +1.64 | **-0.33** | **-0.02** | **-0.36** | -0.0993 | -25.65 |
| **CNNLSTM (3 Seeds Mean)** | Task A: Estimation | +1.60 | +1.59 | **-0.37** | **+0.01** | **-0.07** | -0.1200 | -25.65 |
| **ConvLSTM 3-Seed Ensemble** | Task A: Estimation | +1.63 | +2.34 | **-1.39** | **-0.05** | +0.05 | -0.1958 | -30.08 |
| **ConvLSTM (3 Seeds Mean)** | Task A: Estimation | +1.86 | +2.36 | **-1.31** | +0.17 | **-0.09** | -0.1615 | -30.08 |
| **Tabular GBDT (Lag-Free, No Imagery)** | Task A: Estimation | N/A | +4.10 | +1.63 | +10.07 | +1.73 | -0.0104 | -19.09 |
| **Tabular GBDT (With Lag, No Imagery)** | Task B: Nowcasting | N/A | +0.25 | +0.09 | +0.56 | +0.00 | +0.0192 | -19.09 |
| **Lag-1 Persistence Baseline** | Task B: Nowcasting | N/A | +0.32 | +0.22 | **-0.18** | +0.94 | +0.0520 | -47.67 |
| **Climatology Baseline** | Task A: Estimation | N/A | +3.59 | +1.09 | **-9.08** | +0.97 | +0.0520 | -19.09 |
"""

def patch_report():
    print("Patching TC_GraphFormer_Research_Report.md...")
    content = REPORT_PATH.read_text(encoding="utf-8")

    # Replace Section 6.2 (starts with ### 6.2, ends before ### 6.3)
    p_sec62 = re.compile(r"### 6\.2 Rigorous Standard Baseline Comparisons.*?(?=### 6\.3 Per-Basin Performance)", re.DOTALL)
    if p_sec62.search(content):
        content = p_sec62.sub(lambda m: NEW_SEC_6_2 + "\n", content)
        print("  Replaced Section 6.2 successfully.")
    else:
        print("  WARNING: Could not find Section 6.2 pattern!")

    # Replace Section 10.3 (starts with ### 10.3, ends before ## 11.)
    p_sec103 = re.compile(r"### 10\.3 Out-of-Sample Benchmark Evaluation.*?(?=## 11\. Reproducibility Appendix)", re.DOTALL)
    if p_sec103.search(content):
        content = p_sec103.sub(lambda m: NEW_SEC_10_3 + "\n---\n\n", content)
        print("  Replaced Section 10.3 successfully.")
    else:
        print("  WARNING: Could not find Section 10.3 pattern!")

    REPORT_PATH.write_text(content, encoding="utf-8")
    print("Saved TC_GraphFormer_Research_Report.md.")


def patch_readme():
    print("Patching README.md...")
    content = README_PATH.read_text(encoding="utf-8")

    # 1. Update Baseline table in README.md Section 2
    # Find Section 2 table in README
    readme_sec2 = """### 2. Standard Baseline Comparison (VAL Partition: 17 Storms, 1,815 Observations)

Evaluated under identical V1 MultiTaskLoss ($w_{\\text{intensity}}=1.0, w_{\\text{pressure}}=0.5, w_{\\text{stage}}=0.5, w_{\\text{dv}}=1.0, w_{\\text{ri}}=2.0, w_{\\text{track}}=1.0$, $ri\\_pos\\_weight=18.10$, regime weighting, prior shift). All neural models trained using the identical S24 recipe:

| Model Architecture | Task | Mechanism | Parameter Count | Global VAL Loss | Wind MAE (kt) | Major MAE (kt) | Press MAE (hPa) | Stage Acc (%) | RI PR-AUC | Track 24h (km) | Track Skill (km) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 Ens (Primary)** | Task A: Estimation | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | **15.2303** | **6.86** | **7.21** | **5.51** | 68.04% | **0.6015** | 212.99 | +0.16 |
| **TC-GraphFormer S24 (3 Seeds Mean ± Std)** | Task A: Estimation | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 16.76 ± 0.67 | 7.28 ± 0.39 | 7.91 ± 0.27 | 5.90 ± 0.46 | 67.40 ± 3.54% | 0.5074 ± 0.0438 | 213.17 ± 0.91 | -0.02 ± 0.91 |
|   ├─ S24 Seed 42 Ep10 (Ref) | Task A: Estimation | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 15.9896 | 6.85 | 7.68 | 5.75 | **71.42%** | 0.5511 | 212.88 | +0.27 |
|   ├─ S24 Seed 43 Ep6 | Task A: Estimation | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 17.0634 | 7.60 | 8.21 | 6.42 | 66.01% | 0.5075 | 214.19 | -1.04 |
|   └─ S24 Seed 44 Ep12 | Task A: Estimation | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 17.2255 | 7.38 | 7.84 | 5.53 | 64.76% | 0.4635 | 212.44 | +0.71 |
| **CNNLSTM 3-Seed Ensemble** | Task A: Estimation | CNN Encoders + GAP + 2-Layer LSTM | 2,245,508 (0.75x) | 17.4629 | 8.21 | 8.27 | 6.37 | 60.75% | 0.4691 | **212.31** | **+0.84** |
| **CNNLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | CNN Encoders + GAP + 2-Layer LSTM | 2,245,508 (0.75x) | 18.37 ± 1.00 | 8.51 ± 0.22 | 8.61 ± 1.00 | 6.62 ± 0.51 | 59.95 ± 1.45% | 0.4653 ± 0.0208 | **212.31 ± 0.25** | **+0.84 ± 0.25** |
| **ConvLSTM 3-Seed Ensemble** | Task A: Estimation | CNN Encoders + ConvLSTM Cell (32x32) | 2,382,980 (0.80x) | 18.5718 | 8.75 | 9.03 | 7.20 | 64.93% | 0.5145 | 214.37 | -1.22 |
| **ConvLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | CNN Encoders + ConvLSTM Cell (32x32) | 2,382,980 (0.80x) | 19.75 ± 1.08 | 9.14 ± 1.35 | 9.39 ± 1.30 | 7.53 ± 0.86 | 63.48 ± 2.95% | 0.4607 ± 0.0882 | 214.37 ± 0.76 | -1.22 ± 0.76 |
| **Tabular GBDT (Lag-Free, No Imagery)** | Task A: Estimation | HistGradientBoosting (13 Causal Features) | Tree Ensemble | N/A | 21.16 | 41.22 | 16.83 | N/A | 0.1561 | 213.15 | +0.00 |
| **Climatology Baseline** | Task A: Estimation | Historical Training Mean | 0 (Statistical) | N/A | 24.71 | 67.91 | 18.92 | 20.00% | 0.0436 | 213.15 | +0.00 |
| **Tabular GBDT (With Lag, No Imagery)** | Task B: Nowcasting | HistGradientBoosting (17 Causal Features) | Tree Ensemble | N/A | 1.15 | 2.03 | 0.83 | N/A | 0.3171 | 213.15 | +0.00 |
| **Lag-1 Persistence Baseline** | Task B: Nowcasting | Prior Best-Track Carryover | 0 (Statistical) | N/A | 1.61 | 2.71 | 0.97 | 20.00% | 0.0436 | 477.87 | -264.72 |
| **Causal Velocity Track Baseline** | Task B: Nowcasting | Causal translation vector projection | 0 (Kinematic) | N/A | N/A | N/A | N/A | N/A | N/A | 213.15 | +0.00 (Ref) |

#### Tabular GBDT and Persistence Baseline Specifications
- **Tabular GBDT Lag-Free (13 scalar causal features, NO IMAGERY):** `storm_latitude`, `storm_longitude`, `sin_lat`, `cos_lat`, `hemisphere`, `log_land_dist`, `storm_speed_mps`, `u_trans`, `v_trans`, `month`, `day_of_year`, `basin_code`, `season`.
- **Tabular GBDT With Lag (17 scalar causal features):** Includes the 13 causal features above plus `prev_intensity_vmax`, `prev_pressure_hpa`, `prev_time_diff_hours`, `prev_dv_rate`.
- **Precise Task-Level Persistence Definitions:**
  - *Current Intensity ($V_{\\max}$):* Lag-1 overpass carryover $\\hat{V}_{\\max}(t_0) = V_{\\max}(t_{\\text{prev}})$ ($1.61\\text{ kt}$). When evaluated as a 24-hour future forecast $\\hat{V}_{\\max}(t+24\\text{h}) = V_{\\max}(t_0)$, persistence MAE is **$12.09\\text{ kt}$** (exact mean absolute 24h intensity change $|\\Delta V_{24\\text{h}}|$).
  - *Current Pressure ($P_{\\min}$):* Lag-1 overpass carryover $\\hat{P}_{\\min}(t_0) = P_{\\min}(t_{\\text{prev}})$ ($0.97\\text{ hPa}$).
  - *24h Intensity Change ($\\Delta V_{24\\text{h}}$):* Zero-change persistence $\\widehat{\\Delta V}_{24\\text{h}} = 0\\text{ kt}$ ($12.38\\text{ kt}$).
  - *Rapid Intensification (RI):* Zero-event prevalence $\\hat{P}(\\text{RI}) = 0.0$ ($0.0436$ PR-AUC).
  - *Stage:* Lag-1 carryover ($20.00\\%$ balanced accuracy).
  - *Track Displacement (+24h):* Stationary persistence $\\Delta x = 0, \\Delta y = 0$ ($477.87\\text{ km}$ geodesic error)."""

    p_readme_sec2 = re.compile(r"### 2\. Standard Baseline Comparison.*?#### Tabular GBDT and Persistence Baseline Specifications.*?(?=### 3\. Per-Seed Paired Storm-Cluster)", re.DOTALL)
    if p_readme_sec2.search(content):
        content = p_readme_sec2.sub(lambda m: readme_sec2 + "\n\n", content)
        print("  Replaced README Section 2 successfully.")
    else:
        print("  WARNING: Could not find README Section 2 pattern!")

    # 2. Update Held-Out FINAL_TEST results section in README.md
    readme_test_sec = """### 7. Official Out-of-Sample FINAL_TEST Benchmark Results (17 Storms, 1,429 Observations)

Following validation development, the strictly quarantined `FINAL_TEST` partition was unsealed and evaluated **strictly once out-of-sample with zero post-hoc tuning or model development**.

| Model Architecture | Task | Parameters | Global Test Loss | Wind MAE (kt) | Wind Bias (kt) | Major MAE (kt) | Major Bias (kt) | Press MAE (hPa) | Stage Acc (%) | dV24 MAE (kt) | RI PR-AUC | RI Brier | Track 24h (km) | Track Skill (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 Ens (Primary)** | Task A: Estimation | 2,977,797 (1.00x) | **16.1952** | **9.09** | +2.54 | **6.27** | -1.01 | **4.90** | **57.23%** | 10.16 | 0.3222 | 0.0624 | 186.76 | +7.31 |
| **TC-GraphFormer S24 (3 Seeds Mean ± Std)** | Task A: Estimation | 2,977,797 (1.00x) | 17.54 ± 0.52 | 9.46 ± 0.25 | +2.54 ± 0.99 | 6.75 ± 0.63 | -1.01 ± 1.48 | 5.22 ± 0.13 | 53.38 ± 3.02% | 10.52 ± 0.43 | 0.3077 ± 0.0143 | 0.0697 ± 0.0106 | 186.76 ± 0.64 | +7.30 ± 0.64 |
|   ├─ S24 Seed 42 Ep10 | Task A: Estimation | 2,977,797 (1.00x) | 17.3220 | 9.18 | +2.18 | 7.40 | -2.51 | 5.20 | 55.33% | 10.11 | 0.3240 | 0.0650 | 187.45 | +6.61 |
|   ├─ S24 Seed 43 Ep6 | Task A: Estimation | 2,977,797 (1.00x) | 17.1575 | 9.66 | +1.78 | 6.70 | +0.45 | 5.36 | 49.90% | 10.50 | 0.3019 | 0.0636 | 186.20 | +7.86 |
|   ├─ S24 Seed 44 Ep12 | Task A: Estimation | 2,977,797 (1.00x) | 18.1276 | 9.55 | +3.66 | 6.15 | -0.96 | 5.10 | 54.90% | 10.96 | 0.2973 | 0.0806 | 186.62 | +7.44 |
|   └─ S24 Ep7 (VAL Best Composite) | Task A: Estimation | 2,977,797 (1.00x) | 16.6123 | 9.63 | +3.30 | 6.97 | -2.29 | 5.20 | 53.04% | **9.70** | 0.3281 | 0.0635 | 188.07 | +5.99 |
| **CNNLSTM 3-Seed Ensemble** | Task A: Estimation | 2,245,508 (0.75x) | 17.6146 | 9.85 | +2.82 | 8.25 | -5.12 | 6.04 | 48.67% | 10.05 | **0.3698** | 0.0632 | 186.66 | +7.41 |
| **CNNLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | 2,245,508 (0.75x) | 19.97 ± 1.93 | 10.10 ± 0.30 | +2.81 ± 0.54 | 8.62 ± 0.39 | -5.12 ± 1.49 | 6.25 ± 0.06 | 47.40 ± 1.10% | 10.36 ± 0.14 | 0.3453 ± 0.0639 | 0.0669 ± 0.0015 | 186.66 ± 0.69 | +7.41 ± 0.70 |
| **ConvLSTM 3-Seed Ensemble** | Task A: Estimation | 2,382,980 (0.80x) | 20.2013 | 11.09 | +4.40 | 8.98 | -4.92 | 5.81 | 50.61% | 10.26 | 0.3187 | **0.0618** | **184.29** | **+9.77** |
| **ConvLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | 2,382,980 (0.80x) | 21.61 ± 0.83 | 11.50 ± 0.83 | +4.40 ± 1.39 | 9.56 ± 1.72 | -4.92 ± 2.85 | 6.22 ± 0.18 | 48.46 ± 3.48% | 10.54 ± 0.41 | 0.2992 ± 0.0320 | 0.0646 ± 0.0031 | **184.29 ± 0.88** | **+9.77 ± 0.88** |
| **Tabular GBDT (Lag-Free, No Imagery)** | Task A: Estimation | Tree Ensemble | N/A | 25.26 | +5.16 | 51.29 | -51.29 | 18.46 | N/A | 14.78 | 0.1457 | 0.0773 | 194.06 | +0.00 |
| **Climatology Baseline** | Task A: Estimation | 0 (Statistical) | N/A | 28.30 | +7.08 | 58.83 | -58.83 | 20.01 | 20.00% | 13.36 | 0.0956 | 0.0662 | 194.06 | +0.00 |
| **Tabular GBDT (With Lag, No Imagery)** | Task B: Nowcasting | Tree Ensemble | N/A | 1.40 | -0.01 | 2.59 | -0.62 | 0.92 | N/A | 10.80 | 0.3363 | 0.0641 | 194.06 | +0.00 |
| **Lag-1 Persistence Baseline** | Task B: Nowcasting | 0 (Statistical) | N/A | 1.93 | +0.31 | 2.53 | -0.37 | 1.19 | 20.00% | 13.32 | 0.0956 | 0.0709 | 430.20 | -236.14 |
| **Causal Velocity Track Baseline** | Task B: Nowcasting | 0 (Kinematic) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 194.06 | +0.00 (Ref) |

#### Statistical Significance Highlights (Paired Storm-Cluster Bootstrap, N=2000, Seed 0):
1. **Central Pressure Advantage:** TC-GraphFormer achieves statistically significant gains over CNNLSTM ($\\Delta = -1.14\\text{ hPa}$, 95% CI: $[-2.44, -0.20]\\text{ hPa}$) and ConvLSTM ($\\Delta = -0.91\\text{ hPa}$, 95% CI: $[-2.06, -0.16]\\text{ hPa}$).
2. **Wind MAE vs ConvLSTM:** Statistically significant intensity advantage over ConvLSTM ($\\Delta = -2.00\\text{ kt}$, 95% CI: $[-3.47, -0.74]\\text{ kt}$).
3. **Parity Areas (Not Statistically Significant):** Wind MAE vs CNNLSTM ($\\Delta = -0.76\\text{ kt}$, 95% CI: $[-1.86, +0.17]\\text{ kt}$) and Major Hurricane MAE ($\\Delta = -1.97\\text{ kt}$, 95% CI: $[-5.88, +0.24]\\text{ kt}$) cross zero.
4. **Rapid Intensification (RI):** CNNLSTM ($0.3698$) and Tabular GBDT ($0.3363$) $\\ge$ TC-GraphFormer ($0.3222$). Difference is not statistically significant.
5. **Generalization Gap & RI Shift:** RI prevalence shifted from 5.07% on VAL to 9.56% on TEST (+4.49%). Pressure MAE generalized cleanly ($-0.61\\text{ hPa}$ gap), while wind error expanded by $+2.23\\text{ kt}$ across more severe test storms."""

    # Insert test results section before "## Limitations & Honest Negative Results"
    if "### 7. Official Out-of-Sample FINAL_TEST Benchmark Results" not in content:
        content = content.replace("## Limitations & Honest Negative Results", readme_test_sec + "\n\n---\n\n## Limitations & Honest Negative Results")
        print("  Added FINAL_TEST section to README.")

    # In Limitations, update item 6
    content = content.replace(
        "6. **Unevaluated Held-Out Partition:** The `FINAL_TEST` partition (17 storms, 1,429 observations) remains strictly unevaluated to preserve final benchmark integrity.",
        "6. **One-Time Evaluation of Held-Out Partition:** The `FINAL_TEST` partition (17 storms, 1,429 observations) was evaluated exactly once out-of-sample under formal authorization; no subsequent model development, tuning, or architecture modifications were performed afterwards."
    )

    README_PATH.write_text(content, encoding="utf-8")
    print("Saved README.md.")


if __name__ == "__main__":
    patch_report()
    patch_readme()
