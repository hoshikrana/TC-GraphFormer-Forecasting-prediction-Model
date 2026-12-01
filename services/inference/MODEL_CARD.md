# Model Card for TC-GraphFormer (`S24_Ep10`)

## Model Details

- **Model Name:** TC-GraphFormer (`S24_Ep10`, Seed 42 Epoch 10 Reference Checkpoint)
- **Model Type:** Multi-Modal Spatiotemporal Graph Neural Network + Causal Continuous-Time Temporal Transformer
- **Exact Parameter Counts:**
  - **Unique Model Parameters (`model.parameters()`):** **2,977,797** (~2.98M float32 parameters)
  - **Trainable Parameters:** **2,977,797** (100% trainable)
  - **Unique `state_dict` Elements (incl. BatchNorm & geometry buffers):** **2,985,120**
  - **Serialized Safetensors Elements (`model.safetensors`, 11.73 MB):** **3,067,040** across 333 tensors (includes 5 cloned aliases of the shared `polar_pool.proj.weight` tensor `[128, 128]`; strict `load_state_dict(..., strict=True)` restores shared memory pointers with `0.0` weight difference)
- **Architecture:** 5 Modality Encoders (IRWIN, PMW, GPROF, Ku Radar, ERA5) $\to$ 16-Sector Polar Pooling $\to$ 80-Token Cross-Modal Attention Fusion $\to$ 16-Node Polar Spatial Graph (8-D physical edges) $\to$ Causal Continuous-Time Temporal Transformer ($\le 4$ frames over $\le 72$ hours) $\to$ 6 Multi-Task Prediction Heads.
- **Source Checkpoint Provenance:** `checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt` (34.41 MB incl. optimizer state)
- **Source Checkpoint SHA-256:** `352c2dbcfd46d46653904900f9f527547e09769ca165739071ebee41e62da836`
- **Safetensors Weights SHA-256:** `c80323a760d521a85d325d37d487e86ac3308556f7128982601aaf52b5eadde7`
- **Training Recipe:** S24 Cosine (Initial LR: `3e-4`, Weight Decay: `1e-4`, Cosine Annealing $T_{\max}=24$, Effective Batch: 64 [batch 32 $\times$ accum 2], Mixed Precision FP16, Gradient Clipping `1.0`).
- **License:** MIT (code) / CC-BY-4.0 (research model card and exported demonstration fixtures derived from public NOAA TC-PRIMED archives).

---

## Intended Use & Non-Operational Limitations

### Intended Use
- **Retrospective Scientific Research & Evaluation:** Benchmarking multi-modal representation learning, polar spatial graph convolutions, and causal continuous-time attention on archived tropical cyclone overpasses.
- **Reproducible Academic Demonstration:** On-demand execution of the verified `S24_Ep10` PyTorch checkpoint on 25 prepared input-only validation fixtures (alongside 1,815 archived historical validation replays).

### Prohibited & Out-of-Scope Use
- **Not an Operational Weather Warning System:** This model is strictly a retrospective research demonstration and must **NOT** be used for emergency navigation, evacuation orders, maritime routing, or civil protection advisories.
- **Official Forecasts:** Always consult official national meteorological centers (e.g., NOAA National Hurricane Center, Central Pacific Hurricane Center, Joint Typhoon Warning Center, Japan Meteorological Agency, India Meteorological Department).
- **Uncalibrated RI Scores:** The 24-hour Rapid Intensification (RI) output is an uncalibrated sigmoid score from an imbalanced multi-task binary classification objective. It is **not** an independently calibrated operational probability.

---

## Frozen Benchmark Performance Summary

> **Evaluation Protocol:** `FINAL_TEST` (17 held-out storms, seasons `1998–2019`, 1,429 total observations; scored `n`: 1,429 wind, 164 major, 1,173 pressure, 1,170 stage, 1,227 $\Delta V_{24\text{h}}$ & RI [87 positives, `7.09%` prevalence, chance PR-AUC `0.0709`], 219 +24h track) was evaluated once after model selection was frozen. No additional `FINAL_TEST` evaluation was performed during website development or reporting audits.

### Single Deployed Checkpoint (`S24 Seed 42 Ep10` — Served by this Endpoint)

| Metric | Validation (`VAL`, `1998–2021`, `n`) | Held-Out Test (`FINAL_TEST`, `1998–2019`, `n`) |
|---|---|---|
| Maximum Sustained Wind ($V_{\max}$) MAE | **6.85 kt** (`n = 1,815`) | **9.18 kt** (`n = 1,429`) |
| Major Cyclone ($\ge 96$ kt) Wind MAE | **7.68 kt** (`n = 245`) | **7.40 kt** (`n = 164`) |
| Minimum Central Pressure ($P_{\min}$) MAE | **5.75 hPa** (`n = 1,604`) | **5.20 hPa** (`n = 1,173`) |
| Balanced Stage Accuracy | **71.42%** (`n = 1,549`) | **55.33%** (`n = 1,170`) |
| +24h Intensity Change ($\Delta V_{24}$) MAE | **9.86 kt** (`n = 1,576`) | **10.11 kt** (`n = 1,227`) |
| Rapid Intensification (RI) PR-AUC | **0.5511** (`n = 1,576`; 92 pos / `5.84%`) | **0.3240** (`n = 1,227`; 87 pos / `7.09%`) |
| +24h Track Displacement Error | **212.88 km** (`n = 270`) | **187.45 km** (+6.61 km vs causal velocity; `n = 219`) |

### Primary Paper Model (`S24 3-Seed Ensemble`: Seed 42 Ep10 + Seed 43 Ep6 + Seed 44 Ep12)

| Metric | Validation (`VAL`, `1998–2021`, `n`) | Held-Out Test (`FINAL_TEST`, `1998–2019`, `n`) |
|---|---|---|
| Maximum Sustained Wind ($V_{\max}$) MAE | **6.86 kt** (`n = 1,815`) | **9.09 kt** (`n = 1,429`) |
| Major Cyclone ($\ge 96$ kt) Wind MAE | **7.21 kt** (`n = 245`) | **6.27 kt** (`n = 164`) |
| Minimum Central Pressure ($P_{\min}$) MAE | **5.51 hPa** (`n = 1,604`) | **4.90 hPa** (`n = 1,173`) |
| Balanced Stage Accuracy | **68.04%** (`n = 1,549`) | **57.23%** (`n = 1,170`) |
| +24h Intensity Change ($\Delta V_{24}$) MAE | **9.63 kt** (`n = 1,576`) | **10.16 kt** (`n = 1,227`) |
| Rapid Intensification (RI) PR-AUC | **0.6015** (`n = 1,576`; chance `0.0584`) | **0.3222** (`n = 1,227`; chance `0.0709`) |
| +24h Track Displacement Error | **212.99 km** (`n = 270`; `210.65 km` geo) | **186.76 km** member-avg / **186.54 km** vec-avg / **185.19 km** geo (`n = 219`) |

*Note: On held-out `FINAL_TEST`, statistically significant paired storm-cluster bootstrap improvements (95% CI excluding zero) are observed for $P_{\min}$ MAE vs CNN-LSTM (`-1.14 hPa`) and ConvLSTM (`-0.91 hPa`), and for $V_{\max}$ MAE vs ConvLSTM (`-2.00 kt`). CNN-LSTM (`0.3698`) and lagged Tabular GBDT (`0.3363`) meet or exceed TC-GraphFormer (`0.3222`) on RI PR-AUC (difference not statistically significant).*

---

## Serving Hardware & Latency Benchmarks

- **Compute:** CPU-native execution (`torch.inference_mode()`), GPU optional (compatible with Hugging Face CPU Basic or ZeroGPU Spaces).
- **Memory Footprint:** ~280 MB resident set size (RSS) on CPU.
- **Cold-Start Time:** ~1.8 seconds local CPU (model instantiation + Safetensors weight load + warmup).
- **Single-Sample Inference Latency (CPU):**
  - p50: **~40–45 ms**, p95: **~48–55 ms** per overpass fixture.
  - Exact floating-point parity against canonical `s24_ep10_val_predictions.npz` across all 25 fixtures: max $V_{\max}$ diff `0.010 kt`, max $P_{\min}$ diff `0.012 hPa`, max RI diff `0.00023`, max track diff `0.012 km`.
