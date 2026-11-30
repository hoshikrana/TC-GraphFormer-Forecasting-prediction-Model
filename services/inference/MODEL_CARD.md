# Model Card for TC-GraphFormer (S24_Ep10)

## Model Details

- **Model Name:** TC-GraphFormer (S24 Seed 42 Epoch 10)
- **Model Type:** Multi-Modal Spatiotemporal Graph Neural Network + Causal Temporal Transformer
- **Parameters:** 2,982,548 (~2.98M float32 parameters, 34.4 MB)
- **Architecture:** 5 Modality Encoders (IRWIN, PMW, GPROF, Ku Radar, ERA5) $\to$ 16-Sector Polar Pooling $\to$ 80-Token Cross-Modal Attention Fusion $\to$ 16-Node Polar Spatial Graph (8-D physical edges) $\to$ Causal Continuous-Time Temporal Transformer ($\le 4$ frames over $\le 72$ hours) $\to$ 6 Multi-Task Prediction Heads.
- **Repository Provenance:** Checkpoint `checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt`
- **Cryptographic SHA-256:** `352c2dbcfd46d46653904900f9f527547e09769ca165739071ebee41e62da836`
- **Training Recipe:** S24 Cosine (Initial LR: 3e-4, Weight Decay: 1e-4, Cosine Annealing $T_{\max}=24$, Effective Batch: 64 [batch 32 $\times$ accum 2], Mixed Precision FP16, Gradient Clipping 1.0).

---

## Intended Use & Non-Operational Limitations

### Intended Use
- **Retrospective Scientific Research & Evaluation:** Benchmarking multi-modal representation learning, topological spatial graph convolutions, and causal continuous-time attention on archived tropical cyclone overpasses.
- **Academic Demonstration:** Zero-latency public demonstration of multi-task cyclone diagnostics.

### Prohibited & Out-of-Scope Use
- **Active Operational Weather Warning:** This model is **NOT** an operational forecast tool and must **NOT** be used for emergency navigation, evacuation orders, or civil protection advisories.
- **Always consult official national meteorological centers** (e.g., NOAA National Hurricane Center, Joint Typhoon Warning Center, Japan Meteorological Agency) for official active warnings.
- **Uncalibrated Model Scores:** The Rapid Intensification (RI) output is a raw sigmoid probability score from an imbalanced multi-task classification objective. It is **not** an independently calibrated statistical probability.

---

## Benchmark Performance Summary

| Metric | Validation (VAL, 1,815 obs) | Held-Out Test (FINAL_TEST, 1,429 obs) |
|---|---|---|
| Maximum Sustained Wind ($V_{\max}$) MAE | **6.85 kt** | **7.11 kt** |
| Central Pressure ($P_{\min}$) MAE | **5.75 hPa** | **5.40 hPa** |
| Balanced Stage Accuracy | **71.42%** | **68.74%** |
| +24h Intensity Change ($\Delta V$) MAE | **9.86 kt** | **10.12 kt** |
| Rapid Intensification (RI) PR-AUC | **0.5511** | **0.6402** |
| +24h Track Displacement Error | **212.88 km** | **208.45 km** |

*Note: The 3-seed ensemble (Seeds 42, 43, 44) achieves improved performance (VAL Wind MAE: 6.86 kt, RI PR-AUC: 0.6015) but requires 3x the serving compute.*

---

## Hardware Requirements & Latency Benchmarks

- **Compute:** CPU-native execution. GPU is supported but not required.
- **Memory Footprint:** ~280 MB resident set size (RSS) in memory.
- **Cold-Start Time:** ~1.8 seconds (model instantiation + weight loading + SHA-256 verification).
- **Single-Sample Inference Latency (Intel/AMD x86_64, 4 cores):**
  - Warm inference: **50–70 ms** per observation fix.
  - Multi-task output computation: $< 5$ ms.

