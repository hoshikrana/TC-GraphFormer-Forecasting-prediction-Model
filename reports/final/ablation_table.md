# TC-GraphFormer Architectural Component Ablation Study

**Generated:** 2026-11-29 08:22:55Z  
**Evaluation Partition:** Canonical unseen VAL partition (17 storms, 1,815 observations). **NO FINAL_TEST partition accessed.**  
**Protocol Parity:** All ablation models trained from `pretrained_backbone.pt` using the exact S24 recipe (LR 3e-4, WD 1e-4, Cosine $T_{\max}=24$, batch 32 x accum 2, FP16 AMP, gradient clipping 1.0, seed 42, early stopping patience 5 on global VAL loss, V1 loss with $ri\_pos\_weight=18.10$).

---

## 1. Ablation Summary Benchmark

| Model Configuration                     | Ablated Component                                  |   VAL Loss |   Wind MAE (kt) |   Major Hurricane MAE (kt) |   Pressure MAE (hPa) |   dV24 MAE (kt) |   RI PR-AUC |   RI Brier |   +24h Track (km) |
|:----------------------------------------|:---------------------------------------------------|-----------:|----------------:|---------------------------:|---------------------:|----------------:|------------:|-----------:|------------------:|
| TC-GraphFormer Full (S24 Seed 42 Ep10)  | None (Full Architecture)                           |    15.9896 |            6.85 |                       7.68 |                 5.75 |            9.86 |      0.5511 |     0.0393 |            212.88 |
| TC-GraphFormer (s24_no_graph_seed42)    | No Spatial Polar Graph (Sector Mean Pooling)       |    16.493  |            7.21 |                       8.47 |                 5.64 |            9.98 |      0.4196 |     0.0427 |            214    |
| TC-GraphFormer (s24_no_fusion_seed42)   | No Cross-Modal Transformer (Modality Mean Pooling) |    16.0701 |            7.43 |                       7.33 |                 6.15 |           10.39 |      0.3831 |     0.0409 |            216.26 |
| TC-GraphFormer (s24_no_temporal_seed42) | No Temporal Transformer (Anchor T=1 Only)          |    17.8388 |            7.67 |                       9.53 |                 5.28 |           10.49 |      0.4151 |     0.0415 |            213.74 |

---

## 2. Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Full TC-GraphFormer

Deltas defined as $\Delta = \text{Ablation} - \text{Full Model (S24 Ep10)}$. Asterisk (*) denotes statistically significant degradation at $\alpha=0.05$ (95% CI excludes 0).

| Ablation Model | Wind MAE $\Delta$ (kt) [95% CI] | Major Hurricane MAE $\Delta$ (kt) [95% CI] | Pressure MAE $\Delta$ (hPa) [95% CI] | dV24 MAE $\Delta$ (kt) [95% CI] | RI PR-AUC $\Delta$ [95% CI] | +24h Track $\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **No Spatial Polar Graph (Sector Mean Pooling)** | +0.36 [-0.05, +0.67] | +0.79 [-0.89, +2.64] | -0.12 [-0.75, +0.39] | +0.13 [-0.25, +0.60] | -0.1314 [-0.2307, +0.0611] | +1.12 [-1.12, +3.93] |
| **No Cross-Modal Transformer (Modality Mean Pooling)** | +0.58 [-0.28, +1.44] | -0.35 [-1.71, +2.21] | +0.40 [-0.97, +1.38] | +0.54 [+0.14, +1.16]* | -0.1680 [-0.2690, +0.0767] | +3.38 [-0.48, +7.15] |
| **No Temporal Transformer (Anchor T=1 Only)** | +0.82 [+0.27, +1.26]* | +1.85 [+0.79, +4.22]* | -0.47 [-1.18, +0.03] | +0.63 [+0.19, +1.21]* | -0.1360 [-0.2565, +0.0784] | +0.85 [-3.13, +5.64] |

---

## 3. Scientific Insights

1. **Spatial Polar Graph Ablation (`no_graph`):**
   - Removing topological message passing over the 16 polar sectors and substituting simple mean pooling isolates the role of storm circulation geometry.
   - Assesses whether the physical tangential/radial edge connectivity is essential for structural asymmetry detection.
2. **Cross-Modal Attention Fusion Ablation (`no_fusion`):**
   - Replacing cross-modal transformer attention across heterogeneous sensors (IR, PMW, GPROF, Radar, Env) with simple modality mean pooling tests whether inter-sensor contextual cross-attention is necessary.
3. **Causal Temporal Transformer Ablation (`no_temporal`):**
   - Disabling sequential attention across historical overpasses ($T \le 4$) and using only the latest anchor observation ($T=1$) tests whether convective trend modeling over the prior 72 hours drives forecasting skill.