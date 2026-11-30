import re
from pathlib import Path

README_PATH = Path("README.md")
text = README_PATH.read_text(encoding="utf-8")

new_sec2 = """### 2. Standard Baseline Comparison (VAL Partition: 17 Storms, 1,815 Observations)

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
  - *Track Displacement (+24h):* Stationary persistence $\\Delta x = 0, \\Delta y = 0$ ($477.87\\text{ km}$ geodesic error).

"""

p = re.compile(r"### 2\. Standard Baseline Comparison.*?(?=### 3\. Per-Seed Paired Storm-Cluster)", re.DOTALL)
text = p.sub(lambda m: new_sec2, text)

# Clean up broken newlines in Section 4
text = text.replace("| **No Polar Spatial Graph** | \no_graph: true |", "| **No Polar Spatial Graph** | `no_graph: true` |")
text = text.replace("| **No Cross-Modal Fusion** | \no_fusion: true |", "| **No Cross-Modal Fusion** | `no_fusion: true` |")
text = text.replace("| **No Temporal Transformer** | \no_temporal: true |", "| **No Temporal Transformer** | `no_temporal: true` |")
text = text.replace("  - **\no_graph:**", "  - **no_graph:**")
text = text.replace("  - **\no_fusion:**", "  - **no_fusion:**")
text = text.replace("  - **\no_temporal:**", "  - **no_temporal:**")
text = text.replace("Both \no_graph", "Both `no_graph`")
text = text.replace("and \no_fusion", "and `no_fusion`")
text = text.replace("Only \no_temporal", "Only `no_temporal`")

README_PATH.write_text(text, encoding="utf-8")
print("Successfully fixed README.md")
