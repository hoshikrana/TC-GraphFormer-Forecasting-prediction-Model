# TC-GraphFormer Architectural Component Ablation Study

**Generated:** 2026-11-29 08:22:55Z (Revised: 2026-11-30)  
**Evaluation Partition:** Canonical unseen VAL partition (17 storms, 1,815 observations). **NO FINAL_TEST partition accessed.**  
**Protocol Parity:** All ablation models trained from `pretrained_backbone.pt` using the exact S24 recipe (LR 3e-4, WD 1e-4, Cosine $T_{\max}=24$, batch 32 x accum 2 = 64, FP16 AMP, gradient clipping 1.0, seed 42, early stopping patience 5 on global VAL loss, V1 loss with $ri\_pos\_weight=18.10$).

> [!NOTE]
> **Single-Seed Ablation Caveat & Noise Yardstick:**  
> All three component ablations were trained as single-seed runs (seed 42). They must be interpreted against the baseline single-seed training variance of full TC-GraphFormer across seeds 42, 43, and 44: **VAL loss $16.76 \pm 0.67$** (composite relative error $0.5845 \pm 0.0179$, wind MAE $7.28 \pm 0.39\text{ kt}$).

---

## 1. Ablation Summary Benchmark vs. Full Model References

*Per-metric scored observation counts on VAL (`17` storms, `1,815` total sequences): wind `n = 1,815`, major hurricane ($\ge 96\text{ kt}$) `n = 245`, pressure `n = 1,604`, stage `n = 1,549`, $\Delta V_{24\text{h}}$ `n = 1,576`, RI `n = 1,576` (`92` positives, `5.84%` prevalence), +24h track `n = 270`.*

| Model Configuration | Ablated Component | Seed & Evaluation Mode | `n` (Wind / Maj / Pmin / RI / Tr24) | VAL Loss | Wind MAE (kt) | Major MAE (kt) | Pressure MAE (hPa) | dV24 MAE (kt) | RI PR-AUC | RI Brier | +24h Track (km) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **TC-GraphFormer S24 (3-Seed Mean ± Std)** | None (Full Architecture) | 3 Seeds (42, 43, 44) | 1,815 / 245 / 1,604 / 1,576 / 270 | **16.76 ± 0.67** | **7.28 ± 0.39** | **7.91 ± 0.27** | **5.90 ± 0.46** | **10.00 ± 0.15** | **0.5074 ± 0.0438** | **0.0423 ± 0.0065** | **213.17 ± 0.91** |
| **TC-GraphFormer S24 3-Seed Ensemble** | None (Full Architecture) | 3-Seed VAL Ensemble | 1,815 / 245 / 1,604 / 1,576 / 270 | **15.2303** | **6.86** | **7.21** | **5.51** | **9.63** | **0.6015** | **0.0371** | **212.99** |
| **TC-GraphFormer Full (S24 Seed 42 Ep10)** | None (Full Architecture) | Single Seed 42 (Ep 10) | 1,815 / 245 / 1,604 / 1,576 / 270 | **15.9896** | **6.85** | **7.68** | 5.75 | **9.86** | **0.5511** | **0.0393** | **212.88** |
| **TC-GraphFormer (`s24_no_graph_seed42`)** | No Spatial Polar Graph (Sector Pooling) | Single Seed 42 (Ep 5) | 1,815 / 245 / 1,604 / 1,576 / 270 | 16.4930 | 7.21 | 8.47 | 5.64 | 9.98 | 0.4196 | 0.0427 | 214.00 |
| **TC-GraphFormer (`s24_no_fusion_seed42`)** | No Cross-Modal Fusion (Modality Pooling) | Single Seed 42 (Ep 3) | 1,815 / 245 / 1,604 / 1,576 / 270 | 16.0701 | 7.43 | 7.33 | 6.15 | 10.39 | 0.3831 | 0.0409 | 216.26 |
| **TC-GraphFormer (`s24_no_temporal_seed42`)** | No Temporal Attention (Anchor T=1 Only) | Single Seed 42 (Ep 5) | 1,815 / 245 / 1,604 / 1,576 / 270 | 17.8388 | 7.67 | 9.53 | **5.28** | 10.49 | 0.4151 | 0.0415 | 213.74 |

---

## 2. Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Single-Seed Reference (S24 Ep10)

*Deltas defined as $\Delta = \text{Ablation (Seed 42)} - \text{Full Model (Seed 42 Ep10)}$. Labeled as **per-seed** paired bootstrap CIs. Asterisk (*) denotes statistically significant degradation at $\alpha=0.05$ (95% CI excludes 0).*

| Ablation Model (Single Seed 42) | Wind MAE $\Delta$ (kt) [95% CI] | Major Hurricane MAE $\Delta$ (kt) [95% CI] | Pressure MAE $\Delta$ (hPa) [95% CI] | dV24 MAE $\Delta$ (kt) [95% CI] | RI PR-AUC $\Delta$ [95% CI] | +24h Track $\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **No Spatial Polar Graph (Sector Mean Pooling)** | +0.36 [-0.05, +0.67] | +0.79 [-0.89, +2.64] | -0.12 [-0.75, +0.39] | +0.13 [-0.25, +0.60] | -0.1314 [-0.2307, +0.0611] | +1.12 [-1.12, +3.93] |
| **No Cross-Modal Transformer (Modality Mean Pooling)** | +0.58 [-0.28, +1.44] | -0.35 [-1.71, +2.21] | +0.40 [-0.97, +1.38] | **+0.54 [+0.14, +1.16]*** | -0.1680 [-0.2690, +0.0767] | +3.38 [-0.48, +7.15] |
| **No Temporal Transformer (Anchor T=1 Only)** | **+0.82 [+0.27, +1.26]*** | **+1.85 [+0.79, +4.22]*** | -0.47 [-1.18, +0.03] | **+0.63 [+0.19, +1.21]*** | -0.1360 [-0.2565, +0.0784] | +0.85 [-3.13, +5.64] |

---

## 3. Scientific Insights & Honest Evidence Analysis

1. **Comparison Against Seed Noise ($16.76 \pm 0.67$):**
   - Both `no_graph` (VAL loss $16.4930$) and `no_fusion` (VAL loss $16.0701$) fall comfortably within the single-seed random variance of the S24 architecture ($16.76 \pm 0.67$). In fact, their validation losses are lower than the 3-seed mean.
   - Consequently, in terms of global pooled validation loss, **neither the polar spatial graph nor the cross-modal transformer fusion demonstrates a statistically meaningful loss benefit over simple pooling** when evaluated across single seeds.
   - Only `no_temporal` (VAL loss $17.8388$) exhibits a distinct, unambiguous degradation ($+1.08$ above the 3-seed mean and $+1.85$ above Ep10), exceeding the seed noise threshold.
2. **Task-Specific Sub-Metric Impacts:**
   - **Temporal Transformer (`no_temporal`):** Disabling historical overpass modeling ($T=1$ anchor only) causes statistically significant degradations across wind MAE ($+0.82\text{ kt } [0.27, 1.26]^*$), major hurricane MAE ($+1.85\text{ kt } [0.79, 4.22]^*$), and 24h intensity change ($+0.63\text{ kt } [0.19, 1.21]^*$). Historical overpass sequence integration is thus the primary validated driver of multi-task intensity skill.
   - **Cross-Modal Transformer (`no_fusion`):** While global loss is unaffected ($16.07$ vs. $15.99$), removing cross-modal attention causes a statistically significant degradation in 24-hour intensity change estimation ($\Delta V_{24\text{h}}$ MAE worsens by $+0.54\text{ kt } [0.14, 1.16]^*$) and reduces point RI PR-AUC from $0.5511$ to $0.3831$ (though its 95% CI $[-0.2690, +0.0767]$ crosses zero).
   - **Spatial Polar Graph (`no_graph`):** Substituting sector mean pooling for topological GNN message passing leads to minor degradation in point wind MAE ($+0.36\text{ kt}$) and major hurricane MAE ($+0.79\text{ kt}$), but neither difference reaches statistical significance under paired storm-cluster bootstrap (both 95% CIs include zero).
