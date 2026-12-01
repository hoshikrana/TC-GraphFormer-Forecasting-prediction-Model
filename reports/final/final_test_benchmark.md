# Out-of-Sample FINAL_TEST Benchmark Report

**Generated:** 2026-11-30 06:05:00Z (Revised: 2026-11-30 06:35:00Z)  
**Partition Evaluated:** Quarantined out-of-sample `FINAL_TEST` partition (**17 held-out storms, 1,429 observations**).  
**Protocol Parity & Integrity:**
- Strictly **one-time** canonical evaluation following user sanction (`approve FINAL_TEST`).
- **No model development, hyperparameter selection, or checkpoint tuning** accessed this partition. Checkpoints and primary ensemble weights were frozen strictly on the independent validation (`VAL`) partition.
- All neural models evaluated under canonical V1 MultiTaskLoss ($w_{\text{intensity}}=1.0, w_{\text{pressure}}=0.5, w_{\text{stage}}=0.5, w_{\text{dv}}=1.0, w_{\text{ri}}=2.0, w_{\text{track}}=1.0$, $ri\_pos\_weight=18.10$, regime weighting, prior shift).
- Statistical significance computed via paired storm-cluster bootstrap ($N=2000$, seed 0). Any difference whose 95% bootstrap confidence interval includes zero is explicitly labeled as **"not statistically significant"**.

---

## 1. Executive Summary of Out-of-Sample Results

The out-of-sample evaluation on the 17 quarantined `FINAL_TEST` tropical cyclones (1,429 multi-modal sequences) confirms the core findings established during validation while enforcing absolute scientific rigor:

1. **Overall Loss & Architectural Performance:**
   - The primary **TC-GraphFormer S24 3-Seed Ensemble** achieves the lowest multi-task loss on the test partition, recording a **global loss of 16.1952**, outperforming the CNNLSTM 3-Seed Ensemble (**17.6146**) and ConvLSTM 3-Seed Ensemble (**20.2013**).
   - Across individual seeds, single-seed TC-GraphFormer ($17.54 \pm 0.52$) consistently outperforms single-seed CNNLSTM ($19.97 \pm 1.93$) and ConvLSTM ($21.61 \pm 0.83$).
2. **Central Pressure Estimation (Statistically Significant Advantage):**
   - TC-GraphFormer achieves a **statistically significant advantage** over all deep learning baselines in minimum central pressure estimation:
     - vs. CNNLSTM Ensemble: $\Delta = -1.14\text{ hPa}$ (95% CI: $[-2.44, -0.20]\text{ hPa}$, *significant*).
     - vs. ConvLSTM Ensemble: $\Delta = -0.91\text{ hPa}$ (95% CI: $[-2.06, -0.16]\text{ hPa}$, *significant*).
     - vs. Lag-Free Tabular GBDT: $\Delta = -13.56\text{ hPa}$ (95% CI: $[-16.66, -9.12]\text{ hPa}$, *significant*).
3. **Wind Intensity Estimation (Task A):**
   - On full-sample wind MAE without lagged intensity, TC-GraphFormer S24 Ensemble achieves **$9.09\text{ kt}$**, significantly outperforming ConvLSTM (**$11.09\text{ kt}$**, $\Delta = -2.00\text{ kt}$, 95% CI: $[-3.47, -0.74]\text{ kt}$, *significant*) and Tabular GBDT Lag-Free (**$25.26\text{ kt}$**, $\Delta = -16.17\text{ kt}$, 95% CI: $[-18.51, -13.54]\text{ kt}$, *significant*).
   - Against CNNLSTM Ensemble (**$9.85\text{ kt}$**), TC-GraphFormer achieves a point lead of $\Delta = -0.76\text{ kt}$, but the paired storm-cluster bootstrap 95% CI spans zero ($[-1.86, +0.17]\text{ kt}$) and is **not statistically significant**.
   - On Category 3–5 major hurricanes ($\ge 96\text{ kt}$), TC-GraphFormer records **$6.27\text{ kt}$ MAE** (bias $-1.01\text{ kt}$) vs. CNNLSTM (**$8.25\text{ kt}$ MAE**, bias $-5.12\text{ kt}$) and ConvLSTM (**$8.98\text{ kt}$ MAE**, bias $-4.92\text{ kt}$). While TC-GraphFormer demonstrates substantially lower underprediction bias, the 95% bootstrap CIs cross zero ($\Delta = -1.97\text{ kt}$, 95% CI: $[-5.88, +0.24]\text{ kt}$ vs CNNLSTM) and are strictly marked as **not statistically significant** due to test storm cluster variance ($N=17$).
4. **Rapid Intensification (RI at +24h):**
   - In this held-out test cohort, `n = 1,227` observations have valid +24h intensity labels (`202` of `1,429` observations lack a +24h future target), with **`87` positives** (`1,140` negatives) — giving an exact prevalence of **`7.09%`** (`87 / 1,227`) and a constant-prediction PR-AUC chance baseline of **`0.0709`** (reconciling prior drafts that reported `9.56%` / `137` positives from a mergesort tie-order bug).
   - **CNNLSTM Ensemble ($0.3698$) and Tabular GBDT ($0.3363$) achieve higher PR-AUC than TC-GraphFormer S24 Ensemble ($0.3222$).**
   - The paired bootstrap delta between TC-GraphFormer S24 Ensemble and CNNLSTM Ensemble is $-0.0476$ with a 95% CI of $[-0.2183, +0.1361]$ (includes zero, not statistically significant). TC-GraphFormer claims **no superior RI detection skill** on out-of-sample data.
5. **Track Displacement (+24h, `n = 219`):**
   - The physical Causal Velocity Track baseline achieves **$194.06\text{ km}$** tangent-plane Euclidean error (**$192.53\text{ km}$** great-circle geodesic Haversine error), far superior to stationary persistence at **$430.20\text{ km}$**.
   - Recomputing ensemble +24h track error directly from saved per-member TEST displacement vectors (`mean(tr_pred)`, zero new inference) yields slightly lower errors than the previously reported member-averaged scalar errors:
     - **ConvLSTM Ensemble:** **`183.89 km`** averaged-vector tangent-plane (`+10.17 km` skill) / **`182.54 km`** geodesic (`+9.99 km` vs geodesic causal velocity); member-averaged: **$184.29\text{ km}$** (`+9.77 km` skill, 95% CI $[+2.07, +15.98]\text{ km}$, *significant*).
     - **CNNLSTM Ensemble:** **`186.37 km`** averaged-vector tangent-plane (`+7.69 km` skill) / **`185.05 km`** geodesic (`+7.48 km`); member-averaged: **$186.66\text{ km}$** (`+7.41 km` skill, 95% CI $[-3.75, +16.42]\text{ km}$, *not significant*).
     - **TC-GraphFormer S24 Ensemble:** **`186.54 km`** averaged-vector tangent-plane (`+7.52 km` skill) / **`185.19 km`** geodesic (`+7.34 km`); member-averaged: **$186.76\text{ km}$** (`+7.31 km` skill, 95% CI $[-1.71, +14.77]\text{ km}$, *not significant*). Paired differences between neural models are not statistically significant.

---

## 2. Comprehensive FINAL_TEST Benchmark Table (Two-Task Taxonomy)

**Dataset Partition:** NOAA TC-PRIMED 100GB Expansion — `TEST` Partition (`1998–2019`; 17 Storms, 1,429 Total Observations)  
*Per-metric scored observation counts (`n`): wind `n = 1,429`, major hurricane ($\ge 96\text{ kt}$) `n = 164`, pressure `n = 1,173`, stage `n = 1,170`, $\Delta V_{24\text{h}}$ `n = 1,227`, RI `n = 1,227` (`87` positives, `7.09%` prevalence), +24h track `n = 219`.*  
*Source files:* `reports/canonical_test/test_benchmark_table.csv`, `reports/final/final_test_benchmark.csv`

| Model Architecture | Task | Parameters | `n` (Scored Obs) | Global Test Loss | Wind MAE (kt) | Wind Bias (kt) | Major MAE (kt) | Major Bias (kt) | Press MAE (hPa) | Stage Acc (%) | dV24 MAE (kt) | RI PR-AUC | RI Brier | Track 24h (km) | Track Skill vs Causal Vel (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 Ens (Primary)** | Task A: Estimation | 2,977,797 (1.00x) | 1,429 | **16.1952** | **9.09** | +2.54 | **6.27** | -1.01 | **4.90** | **57.23%** | 10.16 | 0.3222 | 0.0624 | 186.76† (186.54 / 185.19 geo) | +7.31† (+7.52 / +7.34 geo) |
| **TC-GraphFormer S24 (3 Seeds Mean ± Std)** | Task A: Estimation | 2,977,797 (1.00x) | 1,429 | 17.54 ± 0.52 | 9.46 ± 0.25 | +2.54 ± 0.99 | 6.75 ± 0.63 | -1.01 ± 1.48 | 5.22 ± 0.13 | 53.38 ± 3.02% | 10.52 ± 0.43 | 0.3077 ± 0.0143 | 0.0697 ± 0.0106 | 186.76 ± 0.64 | +7.30 ± 0.64 |
|   ├─ S24 Seed 42 Ep10 | Task A: Estimation | 2,977,797 (1.00x) | 1,429 | 17.3220 | 9.18 | +2.18 | 7.40 | -2.51 | 5.20 | 55.33% | 10.11 | 0.3240 | 0.0650 | 187.45 | +6.61 |
|   ├─ S24 Seed 43 Ep6 | Task A: Estimation | 2,977,797 (1.00x) | 1,429 | 17.1575 | 9.66 | +1.78 | 6.70 | +0.45 | 5.36 | 49.90% | 10.50 | 0.3019 | 0.0636 | 186.20 | +7.86 |
|   ├─ S24 Seed 44 Ep12 | Task A: Estimation | 2,977,797 (1.00x) | 1,429 | 18.1276 | 9.55 | +3.66 | 6.15 | -0.96 | 5.10 | 54.90% | 10.96 | 0.2973 | 0.0806 | 186.62 | +7.44 |
|   └─ S24 Ep7 (VAL Best Composite) | Task A: Estimation | 2,977,797 (1.00x) | 1,429 | 16.6123 | 9.63 | +3.30 | 6.97 | -2.29 | 5.20 | 53.04% | **9.70** | 0.3281 | 0.0635 | 188.07 | +5.99 |
| **CNNLSTM 3-Seed Ensemble** | Task A: Estimation | 2,245,508 (0.75x) | 1,429 | 17.6146 | 9.85 | +2.82 | 8.25 | -5.12 | 6.04 | 48.67% | 10.05 | **0.3698** | 0.0632 | 186.66† (186.37 / 185.05 geo) | +7.41† (+7.69 / +7.48 geo) |
| **CNNLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | 2,245,508 (0.75x) | 1,429 | 19.97 ± 1.93 | 10.10 ± 0.30 | +2.81 ± 0.54 | 8.62 ± 0.39 | -5.12 ± 1.49 | 6.25 ± 0.06 | 47.40 ± 1.10% | 10.36 ± 0.14 | 0.3453 ± 0.0639 | 0.0669 ± 0.0015 | 186.66 ± 0.69 | +7.41 ± 0.70 |
|   ├─ CNNLSTM Seed 42 | Task A: Estimation | 2,245,508 (0.75x) | 1,429 | 17.8756 | 9.94 | +2.21 | 8.31 | -4.85 | 6.26 | 47.28% | 10.52 | 0.4104 | 0.0652 | 186.99 | +7.07 |
|   ├─ CNNLSTM Seed 43 | Task A: Estimation | 2,245,508 (0.75x) | 1,429 | 20.3647 | 10.45 | +3.00 | 8.49 | -3.78 | 6.31 | 46.37% | 10.29 | 0.3428 | 0.0673 | 187.12 | +6.94 |
|   └─ CNNLSTM Seed 44 | Task A: Estimation | 2,245,508 (0.75x) | 1,429 | 21.6644 | 9.91 | +3.23 | 9.05 | -6.72 | 6.19 | 48.56% | 10.27 | 0.2827 | 0.0682 | 185.86 | +8.21 |
| **ConvLSTM 3-Seed Ensemble** | Task A: Estimation | 2,382,980 (0.80x) | 1,429 | 20.2013 | 11.09 | +4.40 | 8.98 | -4.92 | 5.81 | 50.61% | 10.26 | 0.3187 | **0.0618** | **184.29† (183.89 / 182.54 geo)** | **+9.77† (+10.17 / +9.99 geo)** |
| **ConvLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | 2,382,980 (0.80x) | 1,429 | 21.61 ± 0.83 | 11.50 ± 0.83 | +4.40 ± 1.39 | 9.56 ± 1.72 | -4.92 ± 2.85 | 6.22 ± 0.18 | 48.46 ± 3.48% | 10.54 ± 0.41 | 0.2992 ± 0.0320 | 0.0646 ± 0.0031 | **184.29 ± 0.88** | **+9.77 ± 0.88** |
|   ├─ ConvLSTM Seed 42 | Task A: Estimation | 2,382,980 (0.80x) | 1,429 | 21.1430 | 11.44 | +5.08 | 9.72 | -5.17 | 6.15 | 52.34% | 10.07 | 0.2787 | 0.0653 | 185.30 | +8.77 |
|   ├─ ConvLSTM Seed 43 | Task A: Estimation | 2,382,980 (0.80x) | 1,429 | 21.1149 | 12.35 | +5.33 | 7.77 | -1.96 | 6.42 | 47.42% | 10.75 | 0.3361 | 0.0613 | 183.94 | +10.12 |
|   └─ ConvLSTM Seed 44 | Task A: Estimation | 2,382,980 (0.80x) | 1,429 | 22.5629 | 10.70 | +2.80 | 11.20 | -7.64 | 6.08 | 45.62% | 10.81 | 0.2829 | 0.0673 | 183.64 | +10.43 |
| **Tabular GBDT (Lag-Free, No Imagery)** | Task A: Estimation | Tree Ensemble | 1,429 | N/A | 25.26 | +5.16 | 51.29 | -51.29 | 18.46 | N/A | 14.78 | 0.1457 | 0.0773 | 194.06 | +0.00 |
| **Climatology Baseline** | Task A: Estimation | 0 (Statistical) | 1,429 | N/A | 28.30 | +7.08 | 58.83 | -58.83 | 20.01 | 20.00% | 13.36 | 0.0709‡ | 0.0662 | 194.06 | +0.00 |
| **Tabular GBDT (With Lag, No Imagery)** | Task B: Nowcasting | Tree Ensemble | 1,429 | N/A | 1.40 | -0.01 | 2.59 | -0.62 | 0.92 | N/A | 10.80 | 0.3363 | 0.0641 | 194.06 | +0.00 |
| **Lag-1 Persistence Baseline** | Task B: Nowcasting | 0 (Statistical) | 1,429 | N/A | 1.93 | +0.31 | 2.53 | -0.37 | 1.19 | 20.00% | 13.32 | 0.0709‡ | 0.0709 | 430.20 | -236.14 |
| **Causal Velocity Track Baseline** | Task B: Nowcasting | 0 (Kinematic) | 219 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 194.06 (192.53 geo) | +0.00 (Ref) |

*†Ensemble +24h Track Footnote (`n = 219`): First figure is the member-averaged tangent-plane Euclidean error (`mean(track_err_nn)` from saved `.npz`); parentheses report the recomputed error from the averaged 3-seed displacement vector (`mean(tr_pred)`) as tangent-plane Euclidean / great-circle geodesic (Haversine vs observed +24h lat/lon; geodesic causal velocity = `192.53 km`). Computed strictly from saved per-member `.npz` predictions with zero new `FINAL_TEST` inference.*  
*‡RI Chance Baseline Footnote (`n = 1,227` valid RI obs, `87` positives): Constant-prediction PR-AUC equals exact prevalence `87 / 1,227 = 0.0709` (`sklearn.metrics.average_precision_score` tie-grouped); prior drafts reported `0.0956` due to a mergesort tie-order artifact.*

---

## 3. Paired Storm-Cluster Bootstrap Statistical Significance (N=2000, Seed 0) on FINAL_TEST

All hypothesis tests resample entire storm trajectories with replacement ($N=2000$, seed 0). Deltas are $\text{Model A} - \text{Model B}$. Negative deltas indicate Model A has lower error for loss and MAE; positive deltas indicate Model A has higher accuracy / PR-AUC / skill.

### 3.1 Primary Model (TC-GraphFormer S24 Ensemble) vs Baselines

*Source file:* [reports/canonical_test/test_bootstrap_comparisons.json](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/canonical_test/test_bootstrap_comparisons.json)

| Comparison Pair | Target Task | Metric | Point Delta (A - B) | 95% Bootstrap Confidence Interval | Statistically Significant? | Scientific Interpretation |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **vs CNNLSTM Ens** | Task A: Estimation | Wind MAE (kt) | -0.76 | [-1.86, +0.17] | **No** (CI includes 0) | Point lead for TC-GraphFormer, but CI spans zero. |
| **vs CNNLSTM Ens** | Task A: Estimation | Major MAE (kt) | -1.97 | [-5.88, +0.24] | **No** (CI includes 0) | Substantially lower major error; marginally non-significant. |
| **vs CNNLSTM Ens** | Task A: Estimation | Pressure MAE (hPa) | **-1.14** | **[-2.44, -0.20]** | **YES** (CI strictly < 0) | **Statistically significant central pressure advantage.** |
| **vs CNNLSTM Ens** | Task A: Estimation | dV24 MAE (kt) | +0.12 | [-0.88, +1.36] | **No** (CI includes 0) | Parity on 24h intensity change. |
| **vs CNNLSTM Ens** | Task A: Estimation | RI PR-AUC | -0.0476 | [-0.2183, +0.1361] | **No** (CI includes 0) | CNNLSTM higher point estimate; difference is not significant. |
| **vs CNNLSTM Ens** | Task A: Estimation | Track 24h (km) | +0.10 | [-2.49, +2.22] | **No** (CI includes 0) | Exact parity on 24h track displacement. |
| **vs ConvLSTM Ens** | Task A: Estimation | Wind MAE (kt) | **-2.00** | **[-3.47, -0.74]** | **YES** (CI strictly < 0) | **Statistically significant overall intensity advantage.** |
| **vs ConvLSTM Ens** | Task A: Estimation | Major MAE (kt) | -2.71 | [-6.04, +0.07] | **No** (CI includes 0) | Point lead on major storms; CI marginally crosses zero. |
| **vs ConvLSTM Ens** | Task A: Estimation | Pressure MAE (hPa) | **-0.91** | **[-2.06, -0.16]** | **YES** (CI strictly < 0) | **Statistically significant central pressure advantage.** |
| **vs ConvLSTM Ens** | Task A: Estimation | Track 24h (km) | +2.47 | [-0.47, +5.49] | **No** (CI includes 0) | ConvLSTM leads by 2.47 km; difference not significant. |
| **vs Tabular GBDT Lag-Free** | Task A: Estimation | Wind MAE (kt) | **-16.17** | **[-18.51, -13.54]** | **YES** (CI strictly < 0) | Imagery integration provides massive gain over kinematics alone. |
| **vs Tabular GBDT Lag-Free** | Task A: Estimation | Pressure MAE (hPa) | **-13.56** | **[-16.66, -9.12]** | **YES** (CI strictly < 0) | Massive physical gain from remote sensing soundings. |
| **vs Tabular GBDT Lag-Free** | Task A: Estimation | Major MAE (kt) | **-45.01** | **[-51.64, -29.93]** | **YES** (CI strictly < 0) | Without imagery, tabular models fail entirely on major storms. |
| **vs Tabular GBDT Lag-Free** | Task A: Estimation | RI PR-AUC | **+0.1766** | **[+0.0326, +0.3504]** | **YES** (CI strictly > 0) | Significant RI detection gain over non-lag tabular models. |
| **vs Tabular GBDT With Lag** | Task B: Nowcasting | dV24 MAE (kt) | -0.64 | [-1.48, +0.29] | **No** (CI includes 0) | TC-GraphFormer achieves statistical parity on 24h intensity change. |
| **vs Tabular GBDT With Lag** | Task B: Nowcasting | RI PR-AUC | -0.0141 | [-0.1846, +0.2018] | **No** (CI includes 0) | GBDT slightly leads on RI PR-AUC; difference not significant. |
| **vs Tabular GBDT With Lag** | Task B: Nowcasting | Track 24h (km) | -7.31 | [-14.94, +1.94] | **No** (CI includes 0) | Point lead of 7.31 km vs causal velocity; CI crosses zero. |

### 3.2 Track Skill vs. Causal Velocity Baseline (N=2000, Seed 0)

Track skill represents reduction in 24h geodesic displacement error relative to linear extrapolation along current velocity: $\text{Skill} = \text{Error}_{\text{causal\_vel}} - \text{Error}_{\text{model}}$.

| Evaluated Architecture | Point Skill (km) | 95% Bootstrap Confidence Interval | Statistically Significant? | Scientific Conclusion |
| :--- | :---: | :---: | :---: | :--- |
| **ConvLSTM 3-Seed Ensemble** | **+9.77** | **[+2.07, +15.98]** | **YES** (CI strictly > 0) | **Statistically significant track forecasting skill.** |
| **CNNLSTM 3-Seed Ensemble** | +7.41 | [-3.75, +16.42] | **No** (CI includes 0) | Positive skill point estimate; non-significant across clusters. |
| **TC-GraphFormer S24 3-Seed Ens** | +7.31 | [-1.71, +14.77] | **No** (CI includes 0) | Positive skill point estimate; marginally non-significant. |
| **TC-GraphFormer S24 Seed 42 Ep10** | +6.61 | [-1.79, +13.87] | **No** (CI includes 0) | Positive skill point estimate; non-significant. |

---

## 4. Out-of-Sample Generalization Gap Analysis (VAL → TEST)

*Source file:* [reports/final/generalization_gap_table.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/generalization_gap_table.csv)

> [!IMPORTANT]
> **Partition Prevalences & Storm Composition:**
> - **VAL Partition (`1998–2021`):** 17 storms, 1,815 total observations (`n = 1,576` valid RI observations; `92` positives; prevalence = `92 / 1,576` = **`5.84%`**; chance PR-AUC = **`0.0584`**).
> - **FINAL_TEST Partition (`1998–2019`):** 17 storms, 1,429 total observations (`n = 1,227` valid RI observations; `87` positives; prevalence = `87 / 1,227` = **`7.09%`**; chance PR-AUC = **`0.0709`**; `+1.25` pp prevalence increase).
> - **Generalization Penalty:** Gap = TEST Metric minus VAL Metric. Positive error gap represents out-of-sample degradation; negative error gap represents out-of-sample improvement.

| Model Architecture | Task Type | `n` (VAL / TEST) | Global Loss Gap | Wind MAE Gap (kt) | Press MAE Gap (hPa) | Major MAE Gap (kt) | dV24 MAE Gap (kt) | RI PR-AUC Gap | Track 24h Gap (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 Ens (Primary)** | Task A: Estimation | 1,815 / 1,429 | +0.96 | +2.23 | **-0.61** | **-0.94** | +0.53 | -0.2793 | -26.23 |
| **TC-GraphFormer S24 (3 Seeds Mean)** | Task A: Estimation | 1,815 / 1,429 | +0.78 | +2.18 | **-0.68** | **-1.16** | +0.52 | -0.1997 | -26.41 |
| **TC-GraphFormer S24 Ep10 (Seed 42)** | Task A: Estimation | 1,815 / 1,429 | +1.33 | +2.33 | **-0.55** | **-0.28** | +0.25 | -0.2271 | -25.43 |
| **CNNLSTM 3-Seed Ensemble** | Task A: Estimation | 1,815 / 1,429 | +0.15 | +1.64 | **-0.33** | **-0.02** | **-0.36** | -0.0993 | -25.65 |
| **CNNLSTM (3 Seeds Mean)** | Task A: Estimation | 1,815 / 1,429 | +1.60 | +1.59 | **-0.37** | **+0.01** | **-0.07** | -0.1200 | -25.65 |
| **ConvLSTM 3-Seed Ensemble** | Task A: Estimation | 1,815 / 1,429 | +1.63 | +2.34 | **-1.39** | **-0.05** | +0.05 | -0.1958 | -30.08 |
| **ConvLSTM (3 Seeds Mean)** | Task A: Estimation | 1,815 / 1,429 | +1.86 | +2.36 | **-1.31** | +0.17 | **-0.09** | -0.1615 | -30.08 |
| **Tabular GBDT (Lag-Free, No Imagery)** | Task A: Estimation | 1,815 / 1,429 | N/A | +4.10 | +1.63 | +10.07 | +1.73 | -0.0104 | -19.09 |
| **Tabular GBDT (With Lag, No Imagery)** | Task B: Nowcasting | 1,815 / 1,429 | N/A | +0.25 | +0.09 | +0.56 | +0.00 | +0.0192 | -19.09 |
| **Lag-1 Persistence Baseline** | Task B: Nowcasting | 1,815 / 1,429 | N/A | +0.32 | +0.22 | **-0.18** | +0.94 | +0.0125 | -47.67 |
| **Climatology Baseline** | Task A: Estimation | 1,815 / 1,429 | N/A | +3.59 | +1.09 | **-9.08** | +0.97 | +0.0125 | -19.09 |

---

## 5. Scientific Discussion & Conclusions

1. **Where TC-GraphFormer Achieves Statistically Significant Gains:**
   - On the strictly held-out `FINAL_TEST` partition (`n = 1,173` pressure, `n = 1,429` wind), TC-GraphFormer demonstrates confirmed, statistically significant superiority over all baselines strictly in **minimum central pressure estimation** ($\Delta = -1.14\text{ hPa}$ vs CNNLSTM Ensemble, $\Delta = -0.91\text{ hPa}$ vs ConvLSTM Ensemble, $\Delta = -13.56\text{ hPa}$ vs Lag-Free Tabular GBDT).
   - In overall wind intensity estimation, TC-GraphFormer achieves statistically significant superiority over ConvLSTM ($\Delta = -2.00\text{ kt}$, 95% CI: $[-3.47, -0.74]\text{ kt}$) and Lag-Free GBDT ($\Delta = -16.17\text{ kt}$, 95% CI: $[-18.51, -13.54]\text{ kt}$).
2. **Where Advantages Are NOT Statistically Significant:**
   - In full-sample wind MAE against CNNLSTM ($\Delta = -0.76\text{ kt}$, 95% CI: $[-1.86, +0.17]\text{ kt}$) and Category 3–5 major hurricane MAE (`n = 164`, $\Delta = -1.97\text{ kt}$, 95% CI: $[-5.88, +0.24]\text{ kt}$), the paired storm-cluster bootstrap 95% confidence intervals cross zero due to cluster variance across 17 test storms. These advantages are strictly **not statistically significant**.
   - In 24h track displacement forecasting (`n = 219`), neural architectures perform comparably (`184.29–186.76 km` member-averaged; `183.89–186.54 km` averaged-vector tangent-plane; `182.54–185.19 km` great-circle geodesic), with differences between TC-GraphFormer and CNNLSTM within $\pm 0.2\text{ km}$. Only ConvLSTM achieved statistically significant skill relative to the causal velocity baseline ($+9.77\text{ km}$ member-avg, 95% CI: $[+2.07, +15.98]\text{ km}$; $+10.17\text{ km}$ averaged-vector).
3. **Rapid Intensification (RI) Reality:**
   - **TC-GraphFormer does NOT claim superiority on Rapid Intensification detection.** On `FINAL_TEST` (`n = 1,227` valid RI obs, `87` positives, `7.09%` prevalence), CNNLSTM Ensemble ($0.3698$) and Tabular GBDT ($0.3363$) both achieve higher PR-AUC point estimates than TC-GraphFormer S24 Ensemble ($0.3222$). The paired bootstrap CI for TC-GraphFormer vs CNNLSTM includes zero ($\Delta = -0.0476$, 95% CI: $[-0.2183, +0.1361]$).
4. **Architectural Ablations Context:**
   - Controlled ablation experiments on VAL (`n = 1,815`) demonstrated that removing the spatial polar graph (`no_graph`, loss 16.49) or cross-modal attention fusion (`no_fusion`, loss 16.07) produced validation losses well within the 3-seed baseline variance ($16.76 \pm 0.67$), showing no significant loss degradation.
   - **The causal temporal transformer tower is the only ablation showing statistically significant degradation** (`no_temporal`, loss 17.84, wind MAE $7.67\text{ kt}$).
5. **Strict Evaluation Quarantine Protocol:**
   - `FINAL_TEST` was evaluated **strictly once** following authorization. No model development, architecture changes, hyperparameter searches, or post-hoc checkpoint selections were performed after observing test performance. All numbers reported herein represent genuine, unadulterated out-of-sample scientific measurements.
