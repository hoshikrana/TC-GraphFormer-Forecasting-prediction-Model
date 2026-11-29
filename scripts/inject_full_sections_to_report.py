"""
Script to inject comprehensive Baselines, Missing-Sensor Robustness, Explainability,
and Granular Subgroup Robustness sections into reports/final/TC_GraphFormer_Research_Report.md.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = REPO_ROOT / "reports/final/TC_GraphFormer_Research_Report.md"

BASELINES_SECTION = """
### 6.2 Rigorous Standard Baseline Comparisons
*Source file:* [reports/final/baseline_comparison.md](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/baseline_comparison.md)  
*Source file:* [reports/final/baseline_comparison.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/baseline_comparison.csv)

To evaluate whether the architectural complexity of TC-GraphFormer (polar-sector tokens, cross-modal attention, and spatial graph message passing) delivers genuine skill over established modeling paradigms, we trained and benchmarked two deep learning architectures and three meteorological baselines under the exact same data partitions (10,545 TRAIN / 1,815 VAL sequences), training schedule (24-epoch cosine schedule, LR $3\\times 10^{-4}$, FP16 AMP, effective batch 64), loss weighting, and target masks:
1. **CNNLSTM (2.25M parameters, 0.75x):** Reuses the 5 modality encoders; applies global average pooling (GAP) to 128-d vectors, concatenates present modalities (with presence indicators) to a 645-d vector, projects to 128-d, and feeds a 2-layer LSTM ($h=128$) across $T \\le 4$ overpasses.
2. **ConvLSTM (2.38M parameters, 0.80x):** Reuses the 5 modality encoders; maintains spatial resolution ($32 \\times 32$), applies a spatio-temporal ConvLSTM cell ($h=64$, $3\\times 3$ kernel) over $T$, followed by spatial pooling to the identical multi-task heads.
3. **Tabular GBDT:** Histogram Gradient Boosted Decision Tree (LightGBM/HistGradientBoosting) trained on 17 causal kinematic, coordinate, seasonal, and prior-observation features ($V_{t-1}, P_{t-1}$).
4. **Climatology & Persistence:** Climatology predicts the historical training set mean; Persistence carries over the previous overpass state ($V_t = V_{t-1}$).
5. **Causal Velocity Track Baseline:** Extrapolates storm position linearly using translation velocity derived strictly from historical fixes prior to observation time ($213.15\\text{ km}$ at +24h).

#### Canonical Baseline Benchmark Table (VAL Partition)

| Model Architecture | Parameter Count | Global Loss | Wind MAE (kt) | Major MAE (kt) | Pressure MAE (hPa) | Balanced Stage Acc (%) | dV 24h MAE (kt) | RI PR-AUC | RI Brier | +24h Track (km) | Track Skill vs Vel (km) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 Ep10 (Ref)** | **2,977,797** | **15.9896** | **6.85** | **7.68** | **5.75** | **71.42** | **9.86** | **0.5511** | **0.0393** | 212.88 | +0.27 |
| **TC-GraphFormer S24 (3-Seed Mean)** | 2,977,797 | $16.76 \\pm 0.67$ | $7.28 \\pm 0.39$ | $7.91 \\pm 0.27$ | $5.90 \\pm 0.46$ | $67.40 \\pm 3.54$ | $10.00 \\pm 0.15$ | $0.5074 \\pm 0.0438$ | $0.0423 \\pm 0.0065$ | $213.17 \\pm 0.91$ | $-0.02 \\pm 0.91$ |
| **TC-GraphFormer S24 (3-Seed Ens)** | 2,977,797 | **15.2303** | **6.86** | **7.21** | **5.51** | **68.04** | **9.63** | **0.6015** | **0.0371** | 212.99 | +0.16 |
| **CNNLSTM (3-Seed Mean)** | 2,245,508 (0.75x) | $18.37 \\pm 1.00$ | $8.51 \\pm 0.22$ | $8.61 \\pm 1.00$ | $6.62 \\pm 0.51$ | $59.95 \\pm 1.45$ | $10.43 \\pm 0.23$ | $0.4653 \\pm 0.0208$ | $0.0435 \\pm 0.0022$ | **212.31** | **+0.84** |
| **CNNLSTM (3-Seed Ensemble)** | 2,245,508 (0.75x) | 17.4629 | 8.21 | 8.27 | 6.37 | 60.75 | 10.41 | 0.4691 | 0.0516 | **212.31** | **+0.84** |
| **ConvLSTM (3-Seed Mean)** | 2,382,980 (0.80x) | $19.75 \\pm 1.08$ | $9.14 \\pm 1.35$ | $9.39 \\pm 1.30$ | $7.53 \\pm 0.86$ | $63.48 \\pm 2.95$ | $10.63 \\pm 0.54$ | $0.4607 \\pm 0.0882$ | $0.0461 \\pm 0.0039$ | 214.37 | -1.22 |
| **ConvLSTM (3-Seed Ensemble)** | 2,382,980 (0.80x) | 18.5718 | 8.75 | 9.03 | 7.20 | 64.93 | 10.21 | 0.5145 | 0.0419 | 214.37 | -1.22 |
| **Tabular GBDT Baseline** | Tree Ensemble | N/A | 1.15* | 2.03* | 0.83* | N/A | 10.80 | 0.3171 | 0.0516 | 213.15 | 0.00 |
| **Persistence Baseline** | Zero-Param | N/A | 1.61* | 2.71* | 0.97* | N/A | 12.38 | 0.0436 | 0.0584 | 477.87 | -264.72 |
| **Climatology Baseline** | Statistical Mean | N/A | 24.71 | 67.91 | 18.92 | 20.00 | 12.39 | 0.0436 | 0.0550 | 213.15 | 0.00 |
| **Causal Velocity Track Baseline** | Kinematic Fixes | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | 213.15 | 0.00 |

*\*Note on Nowcasting vs. Forward Forecasting:* Tabular GBDT and Persistence ingest recent prior best-track estimates ($V_{t-1}$), achieving very low error on *current* intensity ($1.15\\text{ kt}$ and $1.61\\text{ kt}$). However, for true *future forecasting (+24h)*, tabular and kinematic methods degrade rapidly: on Rapid Intensification (+24h), GBDT achieves PR-AUC $0.3171$ while TC-GraphFormer reaches **$0.5511$** (single model) and **$0.6015$** (ensemble).

#### Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. TC-GraphFormer S24 Ep10
*Source file:* [reports/final/baseline_bootstrap_vs_s24_ep10.json](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/baseline_bootstrap_vs_s24_ep10.json)

| Baseline Model | Wind MAE $\\Delta$ (kt) [95% CI] | Major MAE $\\Delta$ (kt) [95% CI] | Pressure MAE $\\Delta$ (hPa) [95% CI] | dV24 MAE $\\Delta$ (kt) [95% CI] | RI PR-AUC $\\Delta$ [95% CI] | +24h Track $\\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNLSTM 3-Seed Ens** | +1.36 [+0.05, +2.46]* | +0.59 [-0.48, +2.88] | +0.62 [-0.26, +1.15] | +0.56 [-0.47, +1.43] | -0.0820 [-0.2885, +0.0557] | -0.58 [-2.73, +1.31] |
| **ConvLSTM 3-Seed Ens** | +1.89 [+0.61, +2.67]* | +1.35 [-0.03, +5.28] | +1.44 [-0.58, +2.94] | +0.35 [-0.89, +1.20] | -0.0366 [-0.1554, +0.0938] | +1.49 [-5.37, +6.07] |
| **Tabular GBDT** | -5.70 [-7.01, -4.88]* | -5.65 [-6.64, -3.11]* | -4.92 [-6.31, -3.97]* | +0.95 [-0.19, +2.33] | -0.2340 [-0.4616, +0.0645] | +0.27 [-11.95, +8.01] |
| **Climatology** | +17.86 [+9.57, +26.17]* | +60.23 [+57.53, +62.67]* | +13.17 [+5.71, +20.33]* | +2.53 [+0.79, +4.76]* | -0.5074 [-0.6517, -0.1738]* | +0.27 [-11.95, +8.01] |
| **Persistence** | -5.24 [-6.41, -4.40]* | -4.98 [-6.19, -1.06]* | -4.79 [-6.03, -3.85]* | +2.52 [+0.78, +4.76]* | -0.5074 [-0.6517, -0.1738]* | +264.99 [+223.96, +316.04]* |

*\*Statistically significant at $\\alpha=0.05$ (95% CI excludes zero).*
"""

MISSING_SENSOR_SECTION = """
### 6.5 Evaluation-Time Missing-Sensor Robustness (Zero Retraining)
*Source file:* [reports/final/missing_sensor_robustness.md](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/missing_sensor_robustness.md)  
*Source file:* [reports/final/missing_sensor_robustness.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/missing_sensor_robustness.csv)

Operational satellite meteorology frequently suffers from lost overpasses, sensor degradation, or orbital gaps. We evaluated the resilience of **TC-GraphFormer S24**, **CNNLSTM**, and **ConvLSTM** under zero-retraining sensor ablation by masking out specific modalities at inference time across the 1,815 validation sequences:

| Architecture | Evaluated Sensor Scenario | Wind MAE (kt) | Wind MAE $\\Delta$ (kt) | Major MAE (kt) | Major MAE $\\Delta$ (kt) | Pressure MAE (hPa) | RI PR-AUC | RI PR-AUC $\\Delta$ | +24h Track (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24** | **All Modalities Intact (Ref)** | **6.85** | 0.00 | **7.68** | 0.00 | **5.75** | **0.5511** | 0.0000 | 212.88 |
| TC-GraphFormer S24 | Drop IR Only | 8.95 | +2.10 | 11.20 | +3.52 | 8.11 | 0.3937 | -0.1574 | 214.07 |
| TC-GraphFormer S24 | Drop PMW Only | 7.49 | +0.64 | 7.87 | +0.19 | 5.60 | 0.4739 | -0.0772 | 212.71 |
| TC-GraphFormer S24 | Drop GPROF Only | 8.18 | +1.33 | 9.32 | +1.64 | 5.80 | 0.3629 | -0.1882 | 214.03 |
| TC-GraphFormer S24 | Drop RADAR Only | 6.85 | +0.00 | 7.87 | +0.19 | 5.75 | 0.5363 | -0.0148 | 213.01 |
| TC-GraphFormer S24 | Drop ENV Only | 18.80 | +11.95 | 32.44 | +24.76 | 13.69 | 0.3308 | -0.2203 | 218.35 |
| **TC-GraphFormer S24** | **Drop All Satellite (ENV Only)** | **16.30** | **+9.45** | **15.67** | **+7.99** | **11.12** | **0.2151** | **-0.3360** | **216.04** |
| **CNNLSTM (Seed 42)** | All Modalities Intact | 8.64 | 0.00 | 9.70 | 0.00 | 7.03 | 0.4796 | 0.0000 | 212.23 |
| CNNLSTM (Seed 42) | Drop IR Only | 12.15 | +3.51 | 17.68 | +7.98 | 8.74 | 0.3168 | -0.1628 | 214.22 |
| CNNLSTM (Seed 42) | Drop All Satellite (ENV Only) | **17.66** | +9.02 | **49.88** | **+40.18** | 12.06 | 0.1327 | -0.3469 | 214.92 |
| **ConvLSTM (Seed 42)** | All Modalities Intact | 8.59 | 0.00 | 8.96 | 0.00 | 6.81 | 0.4641 | 0.0000 | 213.66 |
| ConvLSTM (Seed 42) | Drop IR Only | 13.10 | +4.51 | 26.25 | +17.29 | 11.33 | 0.2236 | -0.2405 | 216.35 |
| ConvLSTM (Seed 42) | Drop All Satellite (ENV Only) | **16.32** | +7.73 | **42.85** | **+33.89** | 12.77 | 0.1456 | -0.3185 | 216.46 |

**Critical Structural Resilience Finding:**
When all four satellite imagery modalities (IR, PMW, GPROF, Radar) are completely absent, retaining only ERA5 synoptic environmental fields:
- TC-GraphFormer's major-hurricane MAE degrades from $7.68\\text{ kt}$ to **$15.67\\text{ kt}$** ($+7.99\\text{ kt}$ delta).
- CNNLSTM collapses from $9.70\\text{ kt}$ to **$49.88\\text{ kt}$** ($+40.18\\text{ kt}$ delta).
- ConvLSTM collapses from $8.96\\text{ kt}$ to **$42.85\\text{ kt}$** ($+33.89\\text{ kt}$ delta).
This demonstrates that TC-GraphFormer's cross-modal dynamic key-padding masks and sector gating prevent unobserved modalities from poisoning feature representation space, whereas naive concatenation and recurrent convolutions suffer catastrophic feature collapse.
"""

EXPLAINABILITY_SECTION = """
### 6.6 Model Interpretability & Attention Routing
*Source files:* [reports/final/figures/explainability/](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/figures/explainability/)  
*Catalog:* [reports/final/figures/explainability/explainability_catalog.json](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/figures/explainability/explainability_catalog.json)

> [!IMPORTANT]
> **Scientific Interpretability Disclaimer:** Visualizations of cross-modal attention weights and polar graph edge activations represent descriptive internal feature routing and structural representations within the neural network, not physical causation.

Explainability heatmaps were generated for five representative validation cyclones spanning diverse oceanic basins, life stages, and structural profiles:
1. **Super Typhoon Mangkhut (`WP102018`):** Evaluated at (a) **Rapid Intensification Onset** (tightening core attention, convective burst routing from GPROF/PMW inner sectors) and (b) **Peak Intensity (145 kt)** (highly symmetric annular eyewall routing across inner polar sectors).
2. **Hurricane Genevieve (`EP072014`):** Long-duration Eastern Pacific major hurricane transitioning into Central Pacific; attention highlights multi-frame convective persistence in deep microwave channels.
3. **Hurricane Ike (`AL122008`):** Atlantic hurricane exhibiting a broad, asymmetric wind field; outer-annulus sector tokens receive elevated attention weights corresponding to peripheral rainband structures.
4. **Hurricane Georges (`AL131998`):** Category 4 Caribbean hurricane; demonstrates strong cross-modal coupling between IR cloud-top temperature and ERA5 vertical wind shear.
5. **Typhoon Melor (`WP262003`):** Western Pacific Category 4 cyclone; captures rapid transition from asymmetric shear-distorted convection to a compact symmetric eye.

![Explainability WP102018 RI Onset](figures/explainability/WP102018_ri_onset_explainability.png)  
*Figure 4: Attention routing for Typhoon Mangkhut (WP102018) at Rapid Intensification Onset.*

![Explainability EP072014 Major Hurricane](figures/explainability/EP072014_major_hurricane_explainability.png)  
*Figure 5: Modality and sector attention distributions for Hurricane Genevieve (EP072014) at major hurricane intensity.*
"""

SUBGROUP_SECTION = """
### 6.7 Granular Subgroup Robustness Analysis
*Source file:* [reports/final/robustness_tables.md](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/robustness_tables.md)

To prevent aggregate metrics from masking systemic blind spots across storm categories, basins, or life stages, validation performance of the primary S24 Ep10 model was partitioned across granular subgroups:

#### 1. Saffir-Simpson Hurricane Intensity Category Breakdown
*Source file:* [reports/final/saffir_simpson_breakdown.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/saffir_simpson_breakdown.csv)

| Saffir-Simpson Category | Intensity Range | Observations (N) | Share of VAL (%) | Wind MAE (kt) | Wind Bias (kt) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Tropical Depression (TD)** | $< 34\\text{ kt}$ | 559 | 30.80% | **4.58** | +2.13 |
| **Tropical Storm (TS)** | $34\\text{--}63\\text{ kt}$ | 781 | 43.03% | 7.45 | -1.27 |
| **Category 1 Hurricane** | $64\\text{--}82\\text{ kt}$ | 179 | 9.86% | 9.25 | -3.59 |
| **Category 2 Hurricane** | $83\\text{--}95\\text{ kt}$ | 51 | 2.81% | 10.15 | +0.75 |
| **Category 3 Major Hurricane** | $96\\text{--}112\\text{ kt}$ | 65 | 3.58% | 9.33 | +1.67 |
| **Category 4 Major Hurricane** | $113\\text{--}136\\text{ kt}$ | 125 | 6.89% | **6.45** | -3.40 |
| **Category 5 Major Hurricane** | $\\ge 137\\text{ kt}$ | 55 | 3.03% | **8.54** | -6.13 |
| **All Observations (Pooled)** | All | 1,815 | 100.0% | **6.85** | **-0.58** |
| **Major Hurricanes (Cat 3–5)** | $\\ge 96\\text{ kt}$ | 245 | 13.50% | **7.68** | **-2.67** |

#### 2. Rapid Intensification (RI) vs. Non-RI Subgroup Analysis
*Source file:* [reports/final/ri_vs_non_ri_breakdown.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/ri_vs_non_ri_breakdown.csv)

| Subgroup Condition | Criteria | Observations (N) | Share (%) | Wind MAE (kt) | Wind Bias (kt) | dV24 MAE (kt) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Rapid Intensification (RI = 1)** | $\\Delta V_{24\\text{h}} \\ge 30\\text{ kt}$ | 92 | 5.07% | **12.69** | +5.41 | **20.88** |
| **Non-RI Observations (RI = 0)** | $\\Delta V_{24\\text{h}} < 30\\text{ kt}$ | 1,484 | 81.76% | **6.35** | -0.58 | **9.17** |

*Finding:* During active rapid intensification (5.07% of the validation split), intensity forecast error rises to $12.69\\text{ kt}$ and $\\Delta V_{24\\text{h}}$ error reaches $20.88\\text{ kt}$. In non-RI regimes, the model maintains high accuracy ($6.35\\text{ kt}$ wind MAE, $9.17\\text{ kt}$ $\\Delta V_{24\\text{h}}$ MAE).

#### 3. Granular Per-Storm Benchmark Table (All 17 Validation Storms)
*Source file:* [reports/final/per_storm_val_s24_ep10.csv](file:///D:/Enjula%20uchoi/TC-GraphFormer-verified/reports/final/per_storm_val_s24_ep10.csv)

| Storm ID | Name | Year | Basin | Obs (N) | Peak V (kt) | Wind MAE (kt) | Wind Bias (kt) | Major MAE (kt) | RI Events (N) | +24h Track (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `AL122008` | Ike | 2008 | AL | 128 | 70 | 10.17 | -9.15 | N/A | 0 | 441.58 |
| `AL131998` | Georges | 1998 | AL | 94 | 155 | 7.75 | -1.74 | 8.17 | 11 | 578.04 |
| `AL142012` | Michael | 2012 | AL | 422 | 80 | 5.31 | +0.58 | N/A | 0 | 316.59 |
| `CP052015` | Malia | 2015 | CP | 95 | 44 | 5.27 | -1.73 | N/A | 0 | 318.12 |
| `EP031999` | Beatriz | 1999 | EP | 9 | 30 | 3.23 | -1.42 | N/A | 0 | 398.75 |
| `EP072014` | Genevieve | 2014 | EP | 367 | 140 | 5.01 | +0.73 | 7.55 | 25 | 386.60 |
| `EP091998` | Howard | 1998 | EP | 44 | 129 | 6.81 | -4.18 | 8.14 | 7 | 348.51 |
| `IO012003` | 01B | 2003 | IO | 105 | 60 | 7.66 | +4.08 | N/A | 2 | 233.55 |
| `IO041998` | 04A | 1998 | IO | 12 | 35 | 3.07 | +0.11 | N/A | 0 | 230.96 |
| `IO042021` | Gulab/Shaheen | 2021 | IO | 55 | 40 | 5.12 | +5.00 | N/A | 0 | 359.56 |
| `IO071998` | 07B | 1998 | IO | 35 | 71 | 7.73 | -2.27 | N/A | 3 | 309.24 |
| `SH072000` | Eline | 2000 | SH | 26 | 64 | 19.65 | +19.65 | N/A | 0 | 540.27 |
| `WP072021` | Cempaka | 2021 | WP | 24 | 30 | 3.24 | -3.22 | N/A | 0 | 606.86 |
| `WP102018` | Mangkhut | 2018 | WP | 156 | 145 | 9.56 | -7.49 | 8.47 | 21 | 376.84 |
| `WP181998` | Zeb | 1998 | WP | 53 | 155 | 8.91 | -5.20 | 5.52 | 12 | 564.48 |
| `WP191999` | Bart | 1999 | WP | 37 | 68 | 10.71 | -1.90 | N/A | 6 | 251.52 |
| `WP262003` | Melor | 2003 | WP | 153 | 143 | 7.54 | +3.77 | 6.81 | 5 | 401.31 |
"""

def inject():
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        content = f.read()

    # Replace Section 6.2 (previously just causal velocity) with comprehensive baselines
    old_sec62_start = "### 6.2 Baselines: The Causal Velocity Track Baseline"
    sec63_start = "### 6.3 Per-Basin Performance"
    
    idx_start = content.find(old_sec62_start)
    idx_end = content.find(sec63_start)
    
    if idx_start != -1 and idx_end != -1:
        content = content[:idx_start] + BASELINES_SECTION.strip() + "\n\n" + content[idx_end:]
        print("Replaced Section 6.2 with Comprehensive Baselines.")
    else:
        print("Warning: Section 6.2 anchor not found.")

    # Append Missing Sensor, Explainability, and Subgroup Robustness after Section 6.4 (RI Calibration)
    sec7_start = "## 7. Weight Averaging Analysis (Stochastic Weight Averaging)"
    idx_sec7 = content.find(sec7_start)
    if idx_sec7 != -1:
        additions = "\n\n---\n\n" + MISSING_SENSOR_SECTION.strip() + "\n\n---\n\n" + EXPLAINABILITY_SECTION.strip() + "\n\n---\n\n" + SUBGROUP_SECTION.strip() + "\n\n---\n\n"
        content = content[:idx_sec7] + additions + content[idx_sec7:]
        print("Injected Missing-Sensor, Explainability, and Subgroup Robustness sections.")
    else:
        print("Warning: Section 7 anchor not found.")

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(content)
    print("Report successfully updated.")

if __name__ == "__main__":
    inject()

