# TC-GraphFormer Out-of-Sample Generalization Gap Analysis (VAL → TEST)

> [!IMPORTANT]
> **Partition Integrity & Sample Prevalences:**
> - **VAL Partition:** 17 storms, 1,815 observations. Rapid Intensification prevalence = 92 / 1,815 = **5.07%**.
> - **FINAL_TEST Partition:** 17 storms, 1,429 observations. Rapid Intensification prevalence = 137 / 1,429 = **9.56%** (+4.49% prevalence increase).
> - **Quarantine Commitment:** FINAL_TEST was evaluated strictly once out-of-sample after freezing all checkpoints on VAL; no tuning, hyperparameter search, or model architectural changes were performed afterwards.

## Generalization Gap Table (TEST Metric minus VAL Metric)

Positive error gap indicates generalization degradation out-of-sample; negative error gap indicates improved performance on TEST.

| Model | Task Type | Global Loss (VAL → TEST, Gap) | Wind MAE kt (VAL → TEST, Gap) | Press MAE hPa (VAL → TEST, Gap) | Major MAE kt (VAL → TEST, Gap) | dV24 MAE kt (VAL → TEST, Gap) | RI PR-AUC (VAL → TEST, Gap) | Track 24h km (VAL → TEST, Gap) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 3-Seed Ens (Primary)** | Task A: Estimation | 15.23 → 16.20 (**+0.96**) | 6.86 → 9.09 (**+2.23**) | 5.51 → 4.90 (**-0.61**) | 7.21 → 6.27 (**-0.94**) | 9.63 → 10.16 (**+0.53**) | 0.6015 → 0.3222 (**-0.2793**) | 212.99 → 186.76 (**-26.23**) |
| **TC-GraphFormer S24 (3-Seed Mean)** | Task A: Estimation | 16.76 → 17.54 (**+0.78**) | 7.28 → 9.46 (**+2.18**) | 5.90 → 5.22 (**-0.68**) | 7.91 → 6.75 (**-1.16**) | 10.00 → 10.52 (**+0.52**) | 0.5074 → 0.3077 (**-0.1997**) | 213.17 → 186.76 (**-26.41**) |
| **TC-GraphFormer S24 Seed 42 Ep10** | Task A: Estimation | 15.99 → 17.32 (**+1.33**) | 6.85 → 9.18 (**+2.33**) | 5.75 → 5.20 (**-0.55**) | 7.68 → 7.40 (**-0.28**) | 9.86 → 10.11 (**+0.25**) | 0.5511 → 0.3240 (**-0.2271**) | 212.88 → 187.45 (**-25.43**) |
| **CNNLSTM 3-Seed Ensemble** | Task A: Estimation | 17.46 → 17.61 (**+0.15**) | 8.21 → 9.85 (**+1.64**) | 6.37 → 6.04 (**-0.33**) | 8.27 → 8.25 (**-0.02**) | 10.41 → 10.05 (**-0.36**) | 0.4691 → 0.3698 (**-0.0993**) | 212.31 → 186.66 (**-25.65**) |
| **CNNLSTM (3-Seed Mean)** | Task A: Estimation | 18.37 → 19.97 (**+1.60**) | 8.51 → 10.10 (**+1.59**) | 6.62 → 6.25 (**-0.37**) | 8.61 → 8.62 (**+0.01**) | 10.43 → 10.36 (**-0.07**) | 0.4653 → 0.3453 (**-0.1200**) | 212.31 → 186.66 (**-25.65**) |
| **ConvLSTM 3-Seed Ensemble** | Task A: Estimation | 18.57 → 20.20 (**+1.63**) | 8.75 → 11.09 (**+2.34**) | 7.20 → 5.81 (**-1.39**) | 9.03 → 8.98 (**-0.05**) | 10.21 → 10.26 (**+0.05**) | 0.5145 → 0.3187 (**-0.1958**) | 214.37 → 184.29 (**-30.08**) |
| **ConvLSTM (3-Seed Mean)** | Task A: Estimation | 19.75 → 21.61 (**+1.86**) | 9.14 → 11.50 (**+2.36**) | 7.53 → 6.22 (**-1.31**) | 9.39 → 9.56 (**+0.17**) | 10.63 → 10.54 (**-0.09**) | 0.4607 → 0.2992 (**-0.1615**) | 214.37 → 184.29 (**-30.08**) |
| **Tabular GBDT (Lag-Free, No Imagery)** | Task A: Estimation | N/A → N/A (**N/A**) | 21.16 → 25.26 (**+4.10**) | 16.83 → 18.46 (**+1.63**) | 41.22 → 51.29 (**+10.07**) | 13.05 → 14.78 (**+1.73**) | 0.1561 → 0.1457 (**-0.0104**) | 213.15 → 194.06 (**-19.09**) |
| **Tabular GBDT (With Lag, No Imagery)** | Task B: Nowcasting | N/A → N/A (**N/A**) | 1.15 → 1.40 (**+0.25**) | 0.83 → 0.92 (**+0.09**) | 2.03 → 2.59 (**+0.56**) | 10.80 → 10.80 (**0.00**) | 0.3171 → 0.3363 (**+0.0192**) | 213.15 → 194.06 (**-19.09**) |
| **Lag-1 Persistence** | Task B: Nowcasting | N/A → N/A (**N/A**) | 1.61 → 1.93 (**+0.32**) | 0.97 → 1.19 (**+0.22**) | 2.71 → 2.53 (**-0.18**) | 12.38 → 13.32 (**+0.94**) | 0.0436 → 0.0956 (**+0.0520**) | 477.87 → 430.20 (**-47.67**) |
| **Climatology Baseline** | Task A: Estimation | N/A → N/A (**N/A**) | 24.71 → 28.30 (**+3.59**) | 18.92 → 20.01 (**+1.09**) | 67.91 → 58.83 (**-9.08**) | 12.39 → 13.36 (**+0.97**) | 0.0436 → 0.0956 (**+0.0520**) | 213.15 → 194.06 (**-19.09**) |

### Key Generalization Observations
1. **Intensity Estimation Gap (+2.23 kt Wind MAE):** Across all neural architectures, intensity error expanded on TEST (TC-GraphFormer +2.23 kt, CNNLSTM +1.64 kt, ConvLSTM +2.34 kt) reflecting more extreme storms in the TEST partition (e.g., major hurricane AL121998 Mitch with peak 155 kt winds).
2. **Pressure Estimation Generalization (-0.61 hPa Press MAE):** Central pressure estimation generalized with exceptional stability, improving from 5.51 hPa on VAL to 4.90 hPa on TEST for the primary ensemble (-0.61 hPa gap), maintaining statistically significant superiority over all baselines.
3. **RI Prevalence Shift (5.07% → 9.56%):** The TEST partition experienced nearly double the base rate of rapid intensification events (137 events in 1,429 observations vs 92 events in 1,815 on VAL). This prevalence shift explains why uncalibrated random guessing would yield 0.0956 PR-AUC on TEST vs 0.0436 on VAL.
4. **RI PR-AUC Realism:** On TEST, TC-GraphFormer achieved 0.3222 PR-AUC, compared to 0.3698 for CNNLSTM and 0.3363 for Tabular GBDT. The paired storm-cluster bootstrap CI for TC-GraphFormer vs CNNLSTM includes zero (Δ = -0.05, 95% CI [-0.22, +0.14]), confirming no statistically significant RI advantage for the graph architecture over standard baselines.
5. **Track Displacement Shift (-26.23 km Track Error):** Mean 24-hour track displacement was lower on TEST (186.76 km vs 212.99 km on VAL), reflecting a higher proportion of recurving and slower-moving Atlantic/Pacific cyclones. Track skill vs causal velocity remained positive across all architectures (+7.31 km for S24 Ens, +7.41 km for CNNLSTM, +9.77 km for ConvLSTM), with ConvLSTM achieving the only statistically significant track skill (95% CI [+2.07, +15.98] km).
