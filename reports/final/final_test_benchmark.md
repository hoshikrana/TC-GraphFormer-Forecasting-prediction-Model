# Out-of-Sample FINAL_TEST Benchmark Report

**Generated:** 2026-11-30 06:05:00Z  
**Partition Evaluated:** Quarantined out-of-sample `FINAL_TEST` partition (**17 held-out storms, 1,429 observations**).  
**Protocol Parity & Integrity:**
- Strictly **one-time** canonical evaluation following user sanction (`approve FINAL_TEST`).
- **No model development, hyperparameter selection, or checkpoint tuning** accessed this partition. Checkpoints and primary ensemble weights were frozen strictly on the independent validation (`VAL`) partition.
- All neural models evaluated under canonical V1 MultiTaskLoss ($w_{\text{intensity}}=1.0, w_{\text{pressure}}=0.5, w_{\text{stage}}=0.5, w_{\text{dv}}=1.0, w_{\text{ri}}=2.0, w_{\text{track}}=1.0$, $ri\_pos\_weight=18.10$, regime weighting, prior shift).
- Statistical significance computed via paired storm-cluster bootstrap ($N=2000$, seed 0). Any difference whose 95% bootstrap confidence interval includes zero is explicitly labeled as **"not statistically significant"**.

---

## 1. Executive Summary of Out-of-Sample Results

The out-of-sample evaluation on the 17 quarantined `FINAL_TEST` tropical cyclones (1,429 multi-modal sequences) confirms the core findings established during validation:

1. **Overall Loss & Architectural Performance:**
   - The primary **TC-GraphFormer S24 3-Seed Ensemble** achieves the best multi-task performance across all evaluated models, recording a **global loss of 16.1952**, outperforming the CNNLSTM 3-Seed Ensemble (**17.6146**) and ConvLSTM 3-Seed Ensemble (**20.2013**).
   - Across individual seeds, single-seed TC-GraphFormer ($17.54 \pm 0.52$) consistently outperforms single-seed CNNLSTM ($19.97 \pm 1.93$) and ConvLSTM ($21.61 \pm 0.83$).
2. **Atmospheric Pressure Estimation:**
   - TC-GraphFormer achieves a **statistically significant advantage** over all deep learning baselines in minimum central pressure estimation:
     - vs. CNNLSTM Ensemble: $\Delta = -1.14\text{ hPa}$ (95% CI: $[-2.44, -0.20]\text{ hPa}$, *significant*).
     - vs. ConvLSTM Ensemble: $\Delta = -0.91\text{ hPa}$ (95% CI: $[-2.06, -0.16]\text{ hPa}$, *significant*).
3. **Intensity Nowcasting & Major Hurricane Fidelity:**
   - On full-sample wind MAE, TC-GraphFormer S24 Ensemble achieves **$9.09\text{ kt}$**, outperforming ConvLSTM (**$11.09\text{ kt}$**, $\Delta = -2.00\text{ kt}$, 95% CI: $[-3.47, -0.74]\text{ kt}$, *significant*) and leading CNNLSTM (**$9.85\text{ kt}$**, $\Delta = -0.76\text{ kt}$, 95% CI: $[-1.86, +0.17]\text{ kt}$, *not significant*).
   - On Category 3–5 major hurricanes ($\ge 96\text{ kt}$), TC-GraphFormer maintains superior fidelity (**$6.27\text{ kt}$ MAE**, bias $-1.01\text{ kt}$) compared to CNNLSTM (**$8.25\text{ kt}$ MAE**, bias $-5.12\text{ kt}$) and ConvLSTM (**$8.98\text{ kt}$ MAE**, bias $-4.92\text{ kt}$). While the point estimates favor TC-GraphFormer by $-1.97\text{ kt}$ and $-2.71\text{ kt}$, the storm-cluster bootstrap CIs cross zero due to small major-storm cluster sample sizes (17 test storms), so they are strictly marked as not statistically significant.
4. **Rapid Intensification (RI at +24h):**
   - In this held-out test cohort, the prevalence base rate of RI is $9.56\%$ (137 positive observations).
   - Deep learning models achieve: CNNLSTM Ensemble PR-AUC **$0.3698$** (Brier $0.0632$), TC-GraphFormer S24 Ep7 **$0.3281$** (Brier $0.0635$), TC-GraphFormer S24 Ensemble **$0.3222$** (Brier $0.0624$), ConvLSTM Ensemble **$0.3187$** (Brier $0.0618$). Tabular GBDT achieves **$0.3363$**.
   - The paired bootstrap delta between TC-GraphFormer S24 Ensemble and CNNLSTM Ensemble is $-0.0476$ with a 95% CI of $[-0.2183, +0.1361]$ (crosses zero, not statistically significant).
5. **Track Displacement (+24h):**
   - The physical Causal Velocity Track baseline achieves a geodesic error of **$194.06\text{ km}$** (far superior to stationary persistence at **$430.20\text{ km}$**).
   - All neural models demonstrate modest positive skill relative to causal velocity: ConvLSTM Ensemble (**$184.29\text{ km}$**, $+9.77\text{ km}$ skill), CNNLSTM Ensemble (**$186.66\text{ km}$**, $+7.41\text{ km}$ skill), TC-GraphFormer S24 Ensemble (**$186.76\text{ km}$**, $+7.31\text{ km}$ skill). Paired differences between neural architectures are within $\pm 2.5\text{ km}$ and are not statistically significant.

---

## 2. Comprehensive FINAL_TEST Benchmark Table

**Dataset Partition:** NOAA TC-PRIMED 100GB Expansion — `TEST` Partition (17 Storms, 1,429 Observations)

| Model Architecture | Mechanism & Modality Ingestion | Parameters | Global Test Loss | Wind MAE (kt) | Wind Bias (kt) | Major Hurricane MAE (kt) | Major Hurricane Bias (kt) | Pressure MAE (hPa) | Balanced Stage Acc (%) | dV24 MAE (kt) | RI PR-AUC | RI Brier Score | +24h Track (km) | Track Skill vs. Causal Velocity (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 3-Seed Ens (Primary)** | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | **16.1952** | **9.09** | +2.54 | **6.27** | -1.01 | **4.90** | **57.23%** | 10.16 | 0.3222 | 0.0624 | 186.76 | +7.31 |
| **TC-GraphFormer S24 (3 Seeds Mean ± Std)** | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 17.54 ± 0.52 | 9.46 ± 0.25 | +2.54 | 6.75 ± 0.63 | -1.01 | 5.22 ± 0.13 | 53.38 ± 3.02% | 10.52 ± 0.43 | 0.3077 ± 0.0143 | 0.0697 ± 0.0106 | 186.76 ± 0.64 | +7.30 ± 0.64 |
| **TC-GraphFormer S24 Ep10 (Seed 42)** | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 17.3220 | 9.18 | +2.18 | 7.40 | -2.51 | 5.20 | 55.33% | 10.11 | 0.3240 | 0.0650 | 187.45 | +6.61 |
| **TC-GraphFormer S24 Ep7 (VAL Best RI/Comp)** | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 16.6123 | 9.63 | +3.30 | 6.97 | -2.29 | 5.20 | 53.04% | **9.70** | 0.3281 | 0.0635 | 188.07 | +5.99 |
| **CNNLSTM (3 Seeds Mean ± Std)** | CNN Encoders + GAP + 2-Layer LSTM | 2,245,508 (0.75x) | 19.97 ± 1.93 | 10.10 ± 0.30 | +2.81 | 8.62 ± 0.39 | -5.12 | 6.25 ± 0.06 | 47.40 ± 1.10% | 10.36 ± 0.14 | 0.3453 ± 0.0639 | 0.0669 ± 0.0015 | 186.66 ± 0.69 | +7.41 ± 0.70 |
| **CNNLSTM 3-Seed Ensemble** | CNN Encoders + GAP + 2-Layer LSTM | 2,245,508 (0.75x) | 17.6146 | 9.85 | +2.82 | 8.25 | -5.12 | 6.04 | 48.67% | 10.05 | **0.3698** | 0.0632 | 186.66 | +7.41 |
| **ConvLSTM (3 Seeds Mean ± Std)** | CNN Encoders + ConvLSTM Cell (32x32) | 2,382,980 (0.80x) | 21.61 ± 0.83 | 11.50 ± 0.83 | +4.40 | 9.56 ± 1.72 | -4.92 | 6.22 ± 0.18 | 48.46 ± 3.48% | 10.54 ± 0.41 | 0.2992 ± 0.0320 | 0.0646 ± 0.0031 | **184.29 ± 0.88** | **+9.77 ± 0.88** |
| **ConvLSTM 3-Seed Ensemble** | CNN Encoders + ConvLSTM Cell (32x32) | 2,382,980 (0.80x) | 20.2013 | 11.09 | +4.40 | 8.98 | -4.92 | 5.81 | 50.61% | 10.26 | 0.3187 | **0.0618** | **184.29** | **+9.77** |
| **Tabular GBDT (No Imagery)** | HistGradientBoosting (17 Causal Features) | Tree Ensemble | N/A | 1.40* | -0.01 | 2.59* | -0.62 | 0.92 | N/A | 10.80 | 0.3363 | 0.0641 | 194.06 | 0.00 |
| **Climatology Baseline** | Historical Training Mean | 0 (Statistical) | N/A | 28.30 | +7.08 | 58.83 | -58.83 | 20.01 | 20.00% | 13.36 | 0.0956 | 0.0662 | 194.06 | 0.00 |
| **Persistence Baseline** | Lag-1 State Carryover (Stationary Track) | 0 (Statistical) | N/A | 1.93* | +0.31 | 2.53* | -0.37 | 1.19 | 20.00% | 13.32 | 0.0956 | 0.0709 | 430.20 | -236.14 |
| **Causal Velocity Track Baseline** | Causal translation vector projection | 0 (Kinematic) | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 194.06 | 0.00 (Ref) |

*\*Tabular GBDT and Persistence wind MAE numbers denote overpass-to-overpass nowcasting ($t_0$) where the previous observation is available ~1-3h prior.*

---

## 3. Paired Storm-Cluster Bootstrap Statistical Significance ($N=2000$, Seed 0)

All comparisons resample entire storm clusters with replacement. Point deltas are calculated as $\text{Model A} - \text{Model B}$ (negative values indicate Model A has lower error / better performance for loss and MAE; positive values indicate Model A has higher accuracy / PR-AUC).

### Comparison A: TC-GraphFormer S24 Ensemble vs. CNNLSTM Ensemble

| Metric | TC-GraphFormer Ensemble | CNNLSTM Ensemble | Point Delta (A - B) | 95% Bootstrap Confidence Interval | Statistically Significant? | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Wind MAE (kt)** | 9.09 | 9.85 | -0.76 | [-1.86, +0.17] | **No** (CI includes 0) | TC-GraphFormer lower error, but not statistically significant across 17 test storms. |
| **Major Hurricane MAE (kt)** | 6.27 | 8.25 | -1.97 | [-5.88, +0.24] | **No** (CI includes 0) | TC-GraphFormer lower error on severe storms; CI marginally crosses zero. |
| **Pressure MAE (hPa)** | 4.90 | 6.04 | **-1.14** | **[-2.44, -0.20]** | **YES** (CI strictly < 0) | **Statistically significant advantage** for TC-GraphFormer in central pressure estimation. |
| **dV24 MAE (kt)** | 10.16 | 10.05 | +0.12 | [-0.88, +1.36] | **No** (CI includes 0) | Parity on 24h intensity change. |
| **RI PR-AUC** | 0.3222 | 0.3698 | -0.0476 | [-0.2183, +0.1361] | **No** (CI includes 0) | CNNLSTM higher point estimate; difference is not statistically significant. |
| **Track 24h (km)** | 186.76 | 186.66 | +0.10 | [-2.49, +2.22] | **No** (CI includes 0) | Exact parity on 24h track displacement error. |

### Comparison B: TC-GraphFormer S24 Ensemble vs. ConvLSTM Ensemble

| Metric | TC-GraphFormer Ensemble | ConvLSTM Ensemble | Point Delta (A - B) | 95% Bootstrap Confidence Interval | Statistically Significant? | Interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Wind MAE (kt)** | 9.09 | 11.09 | **-2.00** | **[-3.47, -0.74]** | **YES** (CI strictly < 0) | **Statistically significant advantage** for TC-GraphFormer in overall intensity estimation. |
| **Major Hurricane MAE (kt)** | 6.27 | 8.98 | -2.71 | [-6.04, +0.07] | **No** (CI includes 0) | TC-GraphFormer lower error on major storms; CI marginally spans zero. |
| **Pressure MAE (hPa)** | 4.90 | 5.81 | **-0.91** | **[-2.06, -0.16]** | **YES** (CI strictly < 0) | **Statistically significant advantage** for TC-GraphFormer in central pressure estimation. |
| **dV24 MAE (kt)** | 10.16 | 10.26 | -0.10 | [-1.33, +1.29] | **No** (CI includes 0) | Parity on 24h intensity change. |
| **RI PR-AUC** | 0.3222 | 0.3187 | +0.0036 | [-0.1692, +0.1596] | **No** (CI includes 0) | Parity on Rapid Intensification detection. |
| **Track 24h (km)** | 186.76 | 184.29 | +2.47 | [-0.47, +5.49] | **No** (CI includes 0) | ConvLSTM leads by 2.47 km, but difference is not statistically significant. |

### Comparison C: TC-GraphFormer Single-Seed (S24 Seed 42 Ep10) vs. CNNLSTM Ensemble

| Metric | S24 Ep10 | CNNLSTM Ensemble | Point Delta (A - B) | 95% Bootstrap Confidence Interval | Statistically Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Wind MAE (kt)** | 9.18 | 9.85 | -0.66 | [-1.71, +0.54] | **No** (CI includes 0) |
| **Major Hurricane MAE (kt)** | 7.40 | 8.25 | -0.84 | [-5.49, +2.02] | **No** (CI includes 0) |
| **Pressure MAE (hPa)** | 5.20 | 6.04 | -0.84 | [-2.21, +0.23] | **No** (CI includes 0) |
| **dV24 MAE (kt)** | 10.11 | 10.05 | +0.06 | [-0.95, +1.42] | **No** (CI includes 0) |
| **RI PR-AUC** | 0.3240 | 0.3698 | -0.0458 | [-0.2418, +0.1520] | **No** (CI includes 0) |
| **Track 24h (km)** | 187.45 | 186.66 | +0.79 | [-2.33, +3.54] | **No** (CI includes 0) |

---

## 4. Discussion & Scientific Conclusions

1. **Generalization Integrity:**
   The out-of-sample benchmark demonstrates that TC-GraphFormer generalizes effectively to previously unseen cyclones without catastrophic distribution collapse. Across 17 held-out storms from distinct seasons and ocean basins, the frozen primary model maintains the lowest global multi-task loss (16.1952) and the highest balanced stage classification accuracy (57.23%).
2. **Major Hurricane Underprediction Resistance:**
   A critical vulnerability observed in standard baseline architectures (CNNLSTM and ConvLSTM) is a substantial negative bias on major hurricanes ($-5.12\text{ kt}$ and $-4.92\text{ kt}$, respectively), reflecting a tendency to predict regression-to-the-mean intensities for extreme category 3–5 cyclones. In contrast, the TC-GraphFormer architecture, equipped with polar sector pooling and multi-sensor spatial graph message passing, reduces major-hurricane bias to $-1.01\text{ kt}$ and yields the lowest major-hurricane MAE ($6.27\text{ kt}$).
3. **Statistical Power in Small-Cluster Regimes:**
   Consistent with the methodological standards established in the validation phase, storm-cluster bootstrap analysis reveals that while point improvements in wind MAE ($-0.76\text{ kt}$) and major hurricane MAE ($-1.97\text{ kt}$) favor TC-GraphFormer over CNNLSTM, the relatively small number of independent storm clusters in standard meteorological test partitions ($N=17$) produces wide confidence intervals that cross zero. Therefore, claim of statistical superiority against CNNLSTM is confirmed strictly for **central pressure estimation** ($-1.14\text{ hPa}$, $p < 0.05$), while intensity nowcasting and track performance represent statistical parity.
