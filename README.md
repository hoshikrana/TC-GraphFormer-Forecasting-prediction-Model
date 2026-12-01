# TC-GraphFormer: Multimodal Spatiotemporal Graph-Transformer for Tropical Cyclone Forecasting

[![Python 3.9+](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Next.js 16](https://img.shields.io/badge/Web-Next.js%2016%20Static-0D141C.svg?style=flat&logo=nextdotjs&logoColor=white)](web/)
[![Dataset: NOAA TC PRIMED](https://img.shields.io/badge/Dataset-NOAA%20TC%20PRIMED%20v01r01--final-0077B6.svg?style=flat&logo=amazon-aws&logoColor=white)](https://registry.opendata.aws/noaa-nesdis-tcprimed-pds/)
[![Tests: 322 Passing](https://img.shields.io/badge/Tests-322%20Python%20%2B%2057%20Browser-success.svg?style=flat&logo=checkmarx&logoColor=white)](tests/)
[![Architecture: Graph--Transformer](https://img.shields.io/badge/Architecture-Graph--Transformer-8A2BE2.svg?style=flat)](src/models/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat)](LICENSE)

An enterprise-grade, scientifically validated deep learning and satellite remote sensing framework for **tropical cyclone (hurricane / typhoon) structure analysis, rapid intensification detection, and 6–24-hour track and intensity forecasting**.

Powered by the **NOAA Tropical Cyclone PRecipitation, Infrared, Microwave, and Environmental Dataset (TC PRIMED v01r01-final)**, TC-GraphFormer addresses the core physical challenges of operational satellite meteorology: asynchronous sensor orbits, missing observation modalities, extreme class imbalance, and multiscale atmospheric vortex dynamics.

> [!IMPORTANT]
> **RESEARCH CODEBASE DISCLAIMER (NOT AN OPERATIONAL WARNING SYSTEM):**  
> This repository contains academic research, architecture ablations, and university evaluation benchmarking code developed to study multimodal deep learning on historical satellite overpasses. It is **NOT certified for operational tropical cyclone forecasting, life-safety decisions, emergency management, or real-time civil protection warnings**. Operational forecasts and life-critical warnings should strictly refer to official advisories issued by the National Hurricane Center (NHC), the Joint Typhoon Warning Center (JTWC), and the World Meteorological Organization (WMO).

---

## Table of Contents

- [What We Built and Did](#what-we-built-and-did)
- [Interactive Research Website & Inference Platform](#interactive-research-website--inference-platform)
  - [Scientific Distinction Between Display Modes](#scientific-distinction-between-display-modes)
  - [Website Local Setup](#website-local-setup)
  - [Real PyTorch Inference Local Setup](#real-pytorch-inference-local-setup)
  - [Required Model Artifacts & Provenance](#required-model-artifacts--provenance)
  - [Cloudflare Pages & Hugging Face Deployment Configuration](#cloudflare-pages--hugging-face-deployment-configuration)
  - [Reproducing Web Data & Sensor Exports](#reproducing-web-data--sensor-exports)
  - [Portable Windows Demonstration](#portable-windows-demonstration)
- [Architecture Overview](#architecture-overview)
  - [Detailed Architecture Walkthrough](#detailed-architecture-walkthrough)
- [Remote Sensing Modalities](#remote-sensing-modalities)
- [Data Pipeline & TC PRIMED Dataset](#data-pipeline--tc-primed-dataset)
  - [Data Splits & Leakage Audit](#data-splits--leakage-audit)
- [Training Workflows](#training-workflows)
- [Evaluation & Scientific Benchmarks](#evaluation--scientific-benchmarks)
  - [Single-Seed Stability & Multi-Seed Ensemble](#1-single-seed-stability--multi-seed-ensemble-val-partition)
  - [Standard Baseline Comparison](#2-standard-baseline-comparison-val-partition)
  - [Paired Storm-Cluster Bootstrap Significance](#3-paired-storm-cluster-bootstrap-cis-n2000-seed-0-vs-tc-graphformer)
  - [Architectural Component Ablations](#4-architectural-component-ablations-val-partition-seed-42)
  - [Evaluation-Time Missing-Sensor Robustness](#5-evaluation-time-missing-sensor-robustness-zero-retraining)
  - [Validation Loss Concentration Audit](#6-validation-loss-concentration-audit)
- [Quick Start in 5 Minutes](#quick-start-in-5-minutes)
- [Reproducibility & Execution Instructions](#reproducibility--execution-instructions)
- [Limitations & Honest Negative Results](#limitations--honest-negative-results)
- [Experiment Ledger & Cryptographic Seeds](#experiment-ledger--cryptographic-seeds)
- [Two-Machine Distributed Architecture](#two-machine-distributed-architecture)
- [Repository Structure](#repository-structure)
- [Citation & Acknowledgments](#citation--acknowledgments)
- [License](#license)

---

## What We Built and Did

Forecasting tropical cyclones from space is one of the most demanding problems in Earth science and machine learning. In this project, we built an end-to-end multimodal deep learning and remote sensing system from raw orbital telemetry through rigorous scientific verification:

1. **Enterprise Data Pipeline (`tcprimed_pipeline`):** Ingested the curated 100GB NOAA TC PRIMED archive across 109 global tropical cyclones (13,789 total sequences). Extracted and aligned five heterogeneous sensor streams into standardized HDF5 containers with **13.7x compression** (lossless float32 precision).
2. **Multimodal Spatiotemporal Architecture (`TC-GraphFormer`, 2.98M params):**
   - Five dedicated CNN encoders for geostationary infrared, polar-orbiting passive microwave (9 constellations), GPROF hydrometeors, 3D Ku precipitation radar, and ERA5 synoptic reanalysis.
   - **Polar-sector pooling** that partitions the storm into 16 physical sectors across 4 concentric radial rings (0–500 km) and 4 azimuthal quadrants.
   - **2-layer cross-modal fusion transformer** with attention key-padding masks that prevents missing sensors from corrupting shared latent space.
   - **2-layer polar graph neural network** equipped with 8-dimensional geometric edge features that respects vortex rotational and radial symmetries.
   - **2-layer causal continuous-time temporal transformer** that processes sequences of up to $T \le 4$ irregular overpasses ($\le 72\text{ h}$) with continuous $\Delta t$ embeddings and strict upper-triangular masking.
   - **Six multi-task prediction heads** spanning intensity ($V_{\max}$), minimum pressure ($P_{\min}$), cyclone stage (5 classes), multi-step intensity change ($\Delta V_{6\text{h}\dots24\text{h}}$), Rapid Intensification (RI) detection, and geodesic tangent-plane track displacement ($\Delta x, \Delta y$).
3. **Self-Supervised Pretraining (Masked Feature Modeling - MFM):** Pretrained the multi-modal encoders and fusion layers on unlabeled satellite overpasses with 30% spatial patch masking, establishing robust spatial representations prior to supervised fine-tuning.
4. **Standard Neural & Statistical Baselines:** Implemented and evaluated standard baselines under the identical loss, data partitions, and training recipe:
   - **CNNLSTM** (2.25M params): Sensor encoders + global average pooling + 2-layer LSTM.
   - **ConvLSTM** (2.38M params): Sensor encoders + 32x32 ConvLSTM cell.
   - **Tabular GBDT**: Gradient-boosted decision trees over causal storm kinematics.
   - **Climatology & Persistence Baselines**: Statistical lower bounds and lag-1 carryovers.
   - **Causal Velocity Track Baseline**: Tangent-plane kinematic trajectory projection (213.15 km error at +24h).
5. **Rigorous Verification & Negative Results:**
   - Selected checkpoints exclusively on the storm-disjoint **Validation Partition (`VAL`: 1998–2021, 17 storms, 1,815 observations)**, then evaluated **strictly once out-of-sample** on the frozen **`FINAL_TEST` partition (1998–2019, 17 storms, 1,429 observations)** after all architecture and recipe decisions were locked. No additional `FINAL_TEST` inference was run during website development.
   - Computed paired storm-cluster bootstrap confidence intervals ($N=2000$, seed 0) for every comparison.
   - Conducted full architectural component ablations (`no_graph`, `no_fusion`, `no_temporal`).
   - Stress-tested evaluation-time missing-sensor robustness under zero retraining.
   - Formally documented negative and null results: single-seed ablations show the temporal transformer is the primary driver while graph/fusion fall within seed noise; RI PR-AUC on `FINAL_TEST` (`0.3222`) shows parity with `CNNLSTM` (`0.3698`) and lagged `Tabular GBDT` (`0.3363`); `ConvLSTM` achieves lower +24h track error (`184.29 km` member-avg / `182.54 km` geodesic) than TC-GraphFormer (`186.76 km` member-avg / `185.19 km` geodesic); R1 regularization was rejected; and 58.12% of validation loss concentrates in 3 storms.
6. **Interactive Research Website, Live CPU Inference & Portable Demo:** Six-route static Next.js 16 application (`web/`) with MapLibre GL trajectories, multi-day historical storm lifecycle playback, Forecast Studio with on-demand ground-truth reveal, calibrated case-specific multi-sensor imagery (`88` PNGs), a verified Safetensors CPU inference service (`services/inference/`), a Hugging Face Space bundle (`deployment/huggingface/`), a GitHub Actions CI workflow (`.github/workflows/ci.yml`), and a self-contained portable Windows demonstration packager (`scripts/build_portable_demo.py`).
7. **Automated Test Suite & Turnkey Reproducibility:** **322 Python unit/integration tests** (6 skipped) + **57 Playwright desktop/mobile browser E2E assertions** passing, pinned dependencies, and Docker/Makefile automation.

---

## Interactive Research Website & Inference Platform

The `web/` application is a restrained meteorological research workbench covering six static routes (`output: 'export'`, zero runtime dependency on the 100 GB NetCDF archive):

| Route | Purpose |
| :--- | :--- |
| `/` | Editorial scientific overview, calibrated Hurricane Mitch (`AL131998`) IRWIN + TRMM Ku Radar preview, 6-head specifications, frozen VAL/TEST metrics, and non-operational disclaimer |
| `/storms/` | Interactive Storm Lifecycle & Overpass Explorer across all **17 VAL cyclones** (MapLibre GL / OpenFreeMap dark basemap, antimeridian-safe tracks, `0.5×–4×` playback, `Auto-Follow`, `Reset Map`, observed $V_{\max}$/$P_{\min}$ charts, and direct handoff to Forecast Studio) |
| `/forecast/` | Six-head Forecast Studio with causal past track ($\le 72\text{ h}$), discrete $+6\text{h}\dots+24\text{h}$ forecast trajectories, dynamic wind intensity chart, rolling `Prev Fix` / `Next Fix`, explicit visual interpolation label during horizon animation, strict pre-reveal ground-truth isolation, and live PyTorch compute on supported fixtures |
| `/sensors/` | Calibrated multi-sensor observation explorer (`IRWIN`, `PMW`, `GPROF`, `Ku Radar`, `ERA5`) rendered directly from local processed TC-PRIMED NetCDF-4 containers (`88` PNGs across 5 VAL storms), preserving out-of-swath hatched masks and explicit `"RADAR: Not observed"` states |
| `/architecture/` | Publication schematic (with vector PDF download) paired with an interactive 6-stage tensor-dimension and parameter-budget inspector (`2,977,797` trainable parameters) |
| `/research/` | Audited VAL (`1998–2021`), frozen `FINAL_TEST` (`1998–2019`), and Generalization Gap tables with scored observation counts (`n`), Task A / Task B segregation, paired storm-cluster bootstrap CIs, honest limitations, and convergence/calibration figures |

### Scientific Distinction Between Display Modes

1. **Historical Observation Playback (`/storms/`):** Steps strictly through verified past satellite overpasses and IBTrACS best-track observations (`17` VAL storms, `1,815` fixes). Not a multi-day model forecast.
2. **Saved Retrospective Forecasts (`/forecast/` — Replay Mode):** Displays pre-exported outputs from the frozen validation checkpoint `S24_Ep10` across all **1,815 VAL overpasses** (`web/public/data/v1/forecasts/`). Observed future tracks and intensities remain strictly hidden until the user clicks **Reveal Ground Truth**.
3. **Newly Computed Predictions (`/forecast/` — Compute Mode):** Executes a live CPU PyTorch `model.eval()` forward pass via FastAPI (local) or `@gradio/client` (Hugging Face Space) on **25 prepared input-only validation fixtures** spanning all 17 VAL storms. The UI never silently substitutes a saved forecast when the compute backend is offline.
4. **Ensemble Benchmark vs. Single Serving Checkpoint:** Paper headline metrics report the frozen **3-Seed Ensemble** (Seed 42 Ep10 + Seed 43 Ep6 + Seed 44 Ep12; `FINAL_TEST` Wind MAE `9.09 kt`, $P_{\min}$ MAE `4.90 hPa`). Interactive web replays and live CPU compute serve the single **`S24_Ep10`** checkpoint (`2,977,797` parameters; VAL Wind MAE `6.85 kt`, `FINAL_TEST` Wind MAE `9.18 kt`) for low-latency CPU execution (`p50 ~47 ms`).

### Website Local Setup

```bash
cd web
cp .env.example .env.local   # Optional: configure NEXT_PUBLIC_INFERENCE_MODE
npm ci
npm run build                # Generates static export in web/out/
npm run dev                  # Local development server at http://localhost:3000
```

### Real PyTorch Inference Local Setup

```bash
pip install -r services/inference/requirements.txt
uvicorn services.inference.app_fastapi:app --host 127.0.0.1 --port 8000
```

The service loads `services/inference/model.safetensors` with strict cryptographic SHA-256 verification and exposes `GET /health`, `GET /readiness`, `GET /models`, `GET /supported-samples`, and `POST /predict`. Docker serving is also supported via `docker build -f services/inference/Dockerfile -t tc-graphformer-inference .`.

### Required Model Artifacts & Provenance

| Artifact | Path | Size | Full SHA-256 |
| :--- | :--- | :---: | :--- |
| Canonical Serving Weights (Tracked in Git) | `services/inference/model.safetensors` | 11.73 MB | `c80323a760d521a85d325d37d487e86ac3308556f7128982601aaf52b5eadde7` |
| Source Training Checkpoint (Untracked / Research Only) | `checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt` | 34.41 MB | `352c2dbcfd46d46653904900f9f527547e09769ca165739071ebee41e62da836` |

To regenerate `model.safetensors` from the source `.pt` checkpoint locally:

```bash
python scripts/export_safetensors_bundle.py
```

Only **one** canonical copy of `model.safetensors` is tracked in Git (`services/inference/model.safetensors`). Verified parity against the canonical reference arrays across all 25 fixtures: `Vmax MAE diff 0.0031 kt`, `Pmin MAE diff 0.0027 hPa`, `RI prob diff 0.000033`, `Track max diff 0.0117 km`.

### Cloudflare Pages & Hugging Face Deployment Configuration

Full instructions live in [`deployment/DEPLOYMENT.md`](deployment/DEPLOYMENT.md) and [`web/.env.example`](web/.env.example):

- **Cloudflare Pages (Static Frontend):**
  - **Root directory:** `web`
  - **Build command:** `npm ci && npm run build`
  - **Build output directory:** `out`
  - **Node.js version:** `22` (`NODE_VERSION=22`; minimum `>=20.9.0`)
  - **Public env vars (no secrets):** `NEXT_PUBLIC_INFERENCE_MODE=disabled` (for pure static archive mode) or `NEXT_PUBLIC_INFERENCE_MODE=gradio` + `NEXT_PUBLIC_HF_SPACE=<hf-username>/tc-graphformer-inference` + `NEXT_PUBLIC_HF_API_NAME=/predict_sample` + `NEXT_PUBLIC_INFERENCE_TIMEOUT_MS=60000`.
- **Hugging Face Space (Live CPU Compute):**
  - Run `python scripts/prepare_huggingface_deployment.py` to stage `services/inference/model.safetensors` and the 25 strictly input-only fixtures into `deployment/huggingface/`, then upload `deployment/huggingface/` to a public Gradio SDK Space.

### Reproducing Web Data & Sensor Exports

```bash
# Re-export catalog.json, research_metrics.json, 17 storm JSONs, 1,815 forecast JSONs, and manifest.json
python scripts/export_web_catalog.py

# Re-export calibrated physical sensor imagery (requires local processed TC-PRIMED NetCDF-4 containers)
python scripts/export_case_sensor_imagery.py
```

### Portable Windows Demonstration

To package a self-contained Windows demonstration folder (`portable-demo/`) with relative PowerShell launchers (`Setup-Demo.ps1`, `Start-Demo.ps1`, `Stop-Demo.ps1`) supporting both Replay-Only Mode and local CPU PyTorch inference:

```powershell
cd web; npm ci; npm run build; cd ..
python scripts/build_portable_demo.py
```

See [`portable-demo/README.md`](portable-demo/README.md) for target-machine quickstart instructions and the OpenFreeMap basemap internet requirement.

---

## Architecture Overview

The complete architecture of TC-GraphFormer is shown below. It processes storm-centered multimodal satellite overpasses through modality-specific encoders, polar-sector spatial pooling, cross-modal transformer fusion, a polar spatial graph network, a causal continuous-time temporal transformer, and six multi-task prediction heads:

<p align="center">
  <img src="docs/images/architecture_overview.png" alt="TC-GraphFormer Multimodal Spatiotemporal Graph-Transformer Architecture" width="90%" />
</p>

<p align="center">
  <a href="tc_graphformer_architecture.pdf"><b>📄 Download High-Resolution Vector Architecture PDF (tc_graphformer_architecture.pdf)</b></a>
</p>

### Detailed Architecture Walkthrough

```
[Storm-Centred Inputs (±500 km) + Validity Masks]
   IR (1x64x64)      PMW (4x64x64)     GPROF (4x64x64)    Radar Ku (16x32x32)   ERA5 (6x64x64)
        │                  │                  │                   │                  │
   [Conv Stem+3Res]  [Conv Stem+3Res]  [Conv Stem+2Res]    [2xConv3D+1x1Conv]   [Conv Stem+2Res]
   (128x32x32)       (128x32x32)       (128x32x32)         (128x32x32)          (128x32x32)
        └──────────────────┬──────────────────┴───────────────────┴──────────────────┘
                           ▼
          [Polar-Sector Pooling (Masked)]
          4 radial rings x 4 quadrants = 16 sectors per modality
          + Modality Embedding + Sector-Position Embedding
          → 80 tokens (5 modalities x 16 sectors, d=128)
                           │
                           ▼
          [2x Cross-Modal Fusion Transformer]
          LayerNorm → Multi-Head Self-Attention (4 heads, key-padding mask)
          → LayerNorm → Feed-Forward (128→512→128, GELU) → Final LayerNorm
          (Invalid tokens zeroed out; unobserved sensors cannot corrupt latent space)
                           │
                           ▼
          [2x Polar Spatial Graph Network]
          Per-sector concatenation (5 x 128 = 640) → Linear · GELU · Linear · LayerNorm → 16 nodes (d=128)
          Edge-Aware Message MLP [h_i, h_j, e_ij] (e_ij: 8D geometric attributes)
          Validity-Gated Aggregation + LayerNorm → Attention Pooling over 16 nodes
          → Overpass Latent z_t (d=128) [Applied to T <= 4 overpasses with shared weights]
                           │
                           ▼
          [2x Causal Temporal Transformer]
          Sequence z_{t-3}, ..., z_t (<= 72h window, irregular revisit intervals)
          + Fourier Kinematic Embedding (u, v, speed, heading, lat, hemisphere, land dist)
          + Continuous-Time Fourier Embedding of dt
          LayerNorm → Masked Multi-Head Self-Attention (upper-triangular)
          → LayerNorm → Feed-Forward (128→512→128, GELU) → Final LayerNorm
          → Anchor Representation z_anchor (latest overpass)
                           │
        ┌──────────────────┼──────────────────┬──────────────────┬──────────────────┐
        ▼                  ▼                  ▼                  ▼                  ▼
    [V_max Head]      [P_min Head]       [Stage Head]       [ΔV Head]          [RI Head]      [Track Head]
    (Huber Loss +      (Huber Loss)      (5-Class WMO,      (6/12/18/24h,      (BCE Loss,     (Geodesic dx,dy
    Regime Weight)                        Cross-Entropy)     Huber Loss)       pos_weight=    + Causal Velocity
                                                                               18.10)         Prior Projection)
```

1. **Modality-Specific CNN Encoders:** Each remote sensing stream is processed by a dedicated deep convolutional stem with residual connections and Batch Normalization, mapping heterogeneous spatial resolutions to a common $128 \times 32 \times 32$ feature map.
2. **Masked Polar-Sector Pooling:** Rather than flattening onto a Cartesian grid, features are aggregated into 16 polar sectors defined by 4 concentric radial rings ($0\text{--}100\text{ km}$ inner eyewall, $100\text{--}200\text{ km}$ core, $200\text{--}350\text{ km}$ inner rainbands, $350\text{--}500\text{ km}$ outer circulation) and 4 azimuthal quadrants (NE, SE, SW, NW).
3. **Cross-Modal Fusion Transformer:** 80 tokens (5 modalities $\times$ 16 sectors) interact via multi-head self-attention. Modality-presence masks prevent absent sensors (such as rare radar passes) from polluting attention weights.
4. **Polar Spatial Graph Network:** Fused tokens are collapsed into 16 physical sector nodes. A message-passing GNN propagates information along radial and azimuthal edges conditioned on an 8-dimensional physical geometric vector $[\Delta r, \Delta\theta, \sin(\Delta\theta), \cos(\Delta\theta), r_u, r_v, |\Delta r|, \text{dist}]$, followed by attention pooling to generate an overpass latent $z_t \in \mathbb{R}^{128}$.
5. **Continuous-Time Causal Temporal Transformer:** Ingests up to $T \le 4$ historical overpasses ($t \le 72\text{ h}$). Continuous elapsed-time ($\Delta t$) Fourier embeddings and causal upper-triangular masking model the cyclone's dynamical evolution without leaking future observations.
6. **Six Multi-Task Heads:** Task-specific heads predict all meteorological targets simultaneously from the final anchor embedding.

---

## Remote Sensing Modalities

TC-GraphFormer synthesizes 5 complementary observation modalities across space and time:

| Modality | Physical Sensor / Source | Channels & Resolution | Meteorological Purpose |
|:---|:---|:---|:---|
| **Infrared Window** | Geostationary Satellites (IRWIN) | 1 Ch (10.8 µm), 4 km grid, 64 x 64 | Cloud-top temperatures, central dense overcast (CDO), and convective vigor. |
| **Passive Microwave** | 9 Polar Radiometer Constellations (SSMIS, GMI, TMI, AMSR2, etc.) | 4 Ch (~19V, ~19H, ~37V, ~85V), 64 x 64 | Eyewall structure, deep convective towers, and rainband organization under cloud tops. |
| **GPROF Hydrometeors** | Goddard Profiling Algorithm Retrieval | 4 Ch (Surface Rain, Convective Rain, RWP, IWP) | Quantitative precipitation rates and liquid/ice hydrometeor water paths. |
| **3D Precipitation Radar** | GPM Dual-Frequency DPR & TRMM Precipitation Radar PR | 1 Ch Ku-band (16 levels x 32 x 32), 0–18 km vertical | High-resolution 3D vertical precipitation echoes, melting layer bright-band, and convective chimneys. |
| **Synoptic Environment** | ECMWF ERA5 Atmospheric Reanalysis | 6 Ch (PW, SST, MSLP, T2m, u850, v850), 64 x 64 | Environmental vertical wind shear, sea surface heat potential, moisture convergence, and steering currents. |

---

## Data Pipeline & TC PRIMED Dataset

The preprocessing subsystem (`tcprimed_pipeline`) extracts raw overpass granules from NOAA TC PRIMED NetCDF files, aligns coordinates, applies quality control masks, and structures storms into standardized HDF5 containers:

```
Raw NOAA NetCDF-4 Overpasses (20.74 GB pilot / 100 GB full)
               │
               ▼
[tcprimed_pipeline Ingestion & QC]
  ├── Geodesic center alignment & KDTree spatial masking (±500 km)
  ├── 9-sensor PMW canonical frequency mapping (19V, 19H, 37V, 85/89/91V)
  ├── Causal ERA5 environmental matching (t_env <= t_overpass)
  ├── 3D Radar vertical resampling (16 levels, 1.0 km CAPPI spacing)
  └── Storm-level partition isolation (zero cross-storm leakage)
               │
               ▼
Standardized HDF5 Containers (*_processed.nc)
[13.7x Lossless Float32 Compression Ratio]
```

### Data Splits & Leakage Audit

To guarantee true generalization, splits are conducted **strictly at the tropical cyclone level** (not by individual overpasses), ensuring that no storm seen during training ever appears in validation or testing (season spans verified from `reports/pipeline_100gb/storm_split_manifest.csv`, overall **1997–2025**):
- **`TRAIN` (`1997–2025`):** 75 storms (10,545 observations, causally sequenced to $T \le 4$).
- **`VAL` (`1998–2021`):** 17 storms (1,815 observations; scored `n`: 1,815 wind, 245 major, 1,604 pressure, 1,549 stage, 1,576 $\Delta V_{24\text{h}}$ & RI [92 positives, 5.84%], 270 +24h track) — Validation benchmarking, hyperparameter verification, and model selection.
- **`FINAL_TEST` (`1998–2019`):** 17 storms (1,429 observations; scored `n`: 1,429 wind, 164 major, 1,173 pressure, 1,170 stage, 1,227 $\Delta V_{24\text{h}}$ & RI [87 positives, 7.09%], 219 +24h track) — Quarantined out-of-sample test partition evaluated **strictly once** after freezing all checkpoints on VAL (no post-hoc tuning or additional inference).

> [!NOTE]
> **Data Leakage & Autocorrelation Audit:**
> 1. **Zero Storm Overlap:** The set intersection between TRAIN, VAL, and FINAL_TEST storm identifiers is strictly empty ($\text{TRAIN} \cap \text{VAL} \cap \text{TEST} = \emptyset$).
> 2. **Temporal Autocorrelation Caveat:** Although storms are strictly partitioned by identifier, storms occurring within the same calendar season share broad synoptic-scale atmospheric states (e.g., WP102018 *Maria* in VAL shares the 2018 West Pacific monsoon trough pattern with 2018 TRAIN storms; AL122008 *Laura* in VAL shares the 2008 Atlantic active hurricane season pattern with 2008 TRAIN storms). True out-of-distribution generalization must therefore be evaluated with storm-cluster bootstrap confidence intervals.
> 3. **Global Loss Pooling:** All reported validation losses refer to the unweighted sum of task losses pooled over all 1,815 valid VAL observations (global pooled loss), preventing batch-boundary artifacts.

---

## Training Workflows

TC-GraphFormer supports flexible training strategies:

### 1. Self-Supervised Pretraining (Masked Feature Modeling)
Pretrains cross-modal encoders and fusion layers on unlabeled satellite overpasses by randomly masking 30% of spatial patches and reconstructing raw sensory features:
```bash
python src/training/pretrain.py --config configs/pretraining.yaml
```

### 2. Multi-Task Supervised Training (Frozen S24 Recipe)
Trains TC-GraphFormer simultaneously across all 6 prediction tasks under the frozen S24 recipe (Cosine $T_{\max}=24$, AdamW, LR 3e-4, WD 1e-4, batch 32 $\times$ accum 2 = effective 64, FP16 AMP, gradient clipping 1.0, early stopping patience 5 on global VAL loss):
```bash
python src/training/train_multitask.py --config configs/multitask_training.yaml
```

---

## Evaluation & Scientific Benchmarks

TC-GraphFormer is benchmarked on the storm-disjoint **Validation Partition (`VAL`, 1998–2021, 17 storms, 1,815 observations)** and evaluated **strictly once out-of-sample** on the quarantined **Final Test Partition (`FINAL_TEST`, 1998–2019, 17 storms, 1,429 observations)** — see `reports/final/final_test_benchmark.md` for full `FINAL_TEST` results (`9.09 kt` wind MAE, `4.90 hPa` pressure MAE, `0.3222` RI PR-AUC vs `0.0709` chance prevalence on `87/1,227` valid RI obs, and `186.76 km` member-avg / `186.54 km` averaged-vector tangent-plane / `185.19 km` geodesic +24h track error on `n = 219`).

> [!IMPORTANT]
> **Primary Frozen Model Designation:**  
> The official primary model of this benchmark is the **TC-GraphFormer S24 3-Seed Ensemble** combining best-validation checkpoints across seeds 42, 43, and 44: **Seed 42 (Epoch 10)**, **Seed 43 (Epoch 6)**, and **Seed 44 (Epoch 12)**, all selected strictly on global validation loss without accessing FINAL_TEST. Single-seed reference **S24 Seed 42 Ep10** is reported side-by-side to expose single-seed variance.

Canonical evaluation is executed via `src/evaluation/canonical_eval.py` across single seeds, multi-seed ensembles, standard baselines, and architectural ablations:

### 1. Single-Seed Stability & Multi-Seed Ensemble (VAL Partition: 17 Storms, 1,815 Observations)

*Scored VAL observations (`n`): `1,815` wind, `245` major, `1,604` pressure, `1,549` stage, `1,576` $\Delta V_{24\text{h}}$ & RI (`92` positives, `5.84%` prevalence), `270` +24h track.*

| Model Architecture | `n` (Scored Obs) | Global V1 Loss | Composite Rel Err | Wind MAE (kt) | Major Hurricane MAE (kt) | Pressure MAE (hPa) | Balanced Stage Acc (%) | RI PR-AUC | +24h Track Error (km) | Track Skill vs. Causal Vel (km) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S24 3-Seed Ensemble (Primary)** | 1,815 | **15.2303** | **0.5545** | **6.86** | **7.21** | **5.51** | **68.04%** | **0.6015** | 212.99 | +0.16 |
| **S24 Single-Seed Mean ± Std** | 1,815 | 16.76 ± 0.67 | 0.5845 ± 0.0179 | 7.28 ± 0.39 | 7.91 ± 0.27 | 5.90 ± 0.46 | 67.40 ± 3.54% | 0.5074 ± 0.0438 | 213.17 ± 0.91 | -0.02 ± 0.91 |
| **S24 Seed 42 Ep10 (Reference)** | 1,815 | **15.9896** | 0.5646 | **6.85** | 7.68 | 5.75 | **71.42%** | 0.5511 | 212.88 | +0.27 |
| **S24 Seed 43 (Best Global Loss, Ep6)** | 1,815 | 17.0634 | 0.5894 | 7.60 | 8.21 | 6.42 | 66.01% | 0.5075 | 214.19 | -1.04 |
| **S24 Seed 44 (Best Global Loss, Ep12)** | 1,815 | 17.2255 | 0.5994 | 7.38 | 7.84 | 5.53 | 64.76% | 0.4635 | **212.44** | **+0.71** |

### 2. Standard Baseline Comparison (VAL Partition: 17 Storms, 1,815 Observations)

Evaluated under identical V1 MultiTaskLoss ($w_{\text{intensity}}=1.0, w_{\text{pressure}}=0.5, w_{\text{stage}}=0.5, w_{\text{dv}}=1.0, w_{\text{ri}}=2.0, w_{\text{track}}=1.0$, $ri\_pos\_weight=18.10$, regime weighting, prior shift). All neural models trained using the identical S24 recipe:

| Model Architecture | Task | Mechanism | Parameter Count | `n` (Scored Obs) | Global VAL Loss | Wind MAE (kt) | Major MAE (kt) | Press MAE (hPa) | Stage Acc (%) | RI PR-AUC | Track 24h (km) | Track Skill (km) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 Ens (Primary)** | Task A: Estimation | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 1,815 | **15.2303** | **6.86** | **7.21** | **5.51** | 68.04% | **0.6015** | 212.99 | +0.16 |
| **TC-GraphFormer S24 (3 Seeds Mean ± Std)** | Task A: Estimation | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 1,815 | 16.76 ± 0.67 | 7.28 ± 0.39 | 7.91 ± 0.27 | 5.90 ± 0.46 | 67.40 ± 3.54% | 0.5074 ± 0.0438 | 213.17 ± 0.91 | -0.02 ± 0.91 |
|   ├─ S24 Seed 42 Ep10 (Ref) | Task A: Estimation | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 1,815 | 15.9896 | 6.85 | 7.68 | 5.75 | **71.42%** | 0.5511 | 212.88 | +0.27 |
|   ├─ S24 Seed 43 Ep6 | Task A: Estimation | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 1,815 | 17.0634 | 7.60 | 8.21 | 6.42 | 66.01% | 0.5075 | 214.19 | -1.04 |
|   └─ S24 Seed 44 Ep12 | Task A: Estimation | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 1,815 | 17.2255 | 7.38 | 7.84 | 5.53 | 64.76% | 0.4635 | 212.44 | +0.71 |
| **CNNLSTM 3-Seed Ensemble** | Task A: Estimation | CNN Encoders + GAP + 2-Layer LSTM | 2,245,508 (0.75x) | 1,815 | 17.4629 | 8.21 | 8.27 | 6.37 | 60.75% | 0.4691 | **212.31** | **+0.84** |
| **CNNLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | CNN Encoders + GAP + 2-Layer LSTM | 2,245,508 (0.75x) | 1,815 | 18.37 ± 1.00 | 8.51 ± 0.22 | 8.61 ± 1.00 | 6.62 ± 0.51 | 59.95 ± 1.45% | 0.4653 ± 0.0208 | **212.31 ± 0.25** | **+0.84 ± 0.25** |
| **ConvLSTM 3-Seed Ensemble** | Task A: Estimation | CNN Encoders + ConvLSTM Cell (32x32) | 2,382,980 (0.80x) | 1,815 | 18.5718 | 8.75 | 9.03 | 7.20 | 64.93% | 0.5145 | 214.37 | -1.22 |
| **ConvLSTM (3 Seeds Mean ± Std)** | Task A: Estimation | CNN Encoders + ConvLSTM Cell (32x32) | 2,382,980 (0.80x) | 1,815 | 19.75 ± 1.08 | 9.14 ± 1.35 | 9.39 ± 1.30 | 7.53 ± 0.86 | 63.48 ± 2.95% | 0.4607 ± 0.0882 | 214.37 ± 0.76 | -1.22 ± 0.76 |
| **Tabular GBDT (Lag-Free, No Imagery)** | Task A: Estimation | HistGradientBoosting (13 Causal Features) | Tree Ensemble | 1,815 | N/A | 21.16 | 41.22 | 16.83 | N/A | 0.1561 | 213.15 | +0.00 |
| **Climatology Baseline** | Task A: Estimation | Historical Training Mean | 0 (Statistical) | 1,815 | N/A | 24.71 | 67.91 | 18.92 | 20.00% | 0.0584 | 213.15 | +0.00 |
| **Tabular GBDT (With Lag, No Imagery)** | Task B: Nowcasting | HistGradientBoosting (17 Causal Features) | Tree Ensemble | 1,815 | N/A | 1.15 | 2.03 | 0.83 | N/A | 0.3171 | 213.15 | +0.00 |
| **Lag-1 Persistence Baseline** | Task B: Nowcasting | Prior Best-Track Carryover | 0 (Statistical) | 1,815 | N/A | 1.61 | 2.71 | 0.97 | 20.00% | 0.0584 | 477.87 | -264.72 |
| **Causal Velocity Track Baseline** | Task B: Nowcasting | Causal translation vector projection | 0 (Kinematic) | 270 | N/A | N/A | N/A | N/A | N/A | N/A | 213.15 | +0.00 (Ref) |

#### Tabular GBDT and Persistence Baseline Specifications
- **Tabular GBDT Lag-Free (13 scalar causal features, NO IMAGERY):** `storm_latitude`, `storm_longitude`, `sin_lat`, `cos_lat`, `hemisphere`, `log_land_dist`, `storm_speed_mps`, `u_trans`, `v_trans`, `month`, `day_of_year`, `basin_code`, `season`.
- **Tabular GBDT With Lag (17 scalar causal features):** Includes the 13 causal features above plus `prev_intensity_vmax`, `prev_pressure_hpa`, `prev_time_diff_hours`, `prev_dv_rate`.
- **Precise Task-Level Persistence Definitions:**
  - *Current Intensity ($V_{\max}$):* Lag-1 overpass carryover $\hat{V}_{\max}(t_0) = V_{\max}(t_{\text{prev}})$ ($1.61\text{ kt}$). When evaluated as a 24-hour future forecast $\hat{V}_{\max}(t+24\text{h}) = V_{\max}(t_0)$, persistence MAE is **$12.09\text{ kt}$** (exact mean absolute 24h intensity change $|\Delta V_{24\text{h}}|$).
  - *Current Pressure ($P_{\min}$):* Lag-1 overpass carryover $\hat{P}_{\min}(t_0) = P_{\min}(t_{\text{prev}})$ ($0.97\text{ hPa}$).
  - *24h Intensity Change ($\Delta V_{24\text{h}}$):* Zero-change persistence $\widehat{\Delta V}_{24\text{h}} = 0\text{ kt}$ ($12.38\text{ kt}$).
  - *Rapid Intensification (RI):* Constant-prediction chance baseline $\hat{P}(\text{RI}) = 0.0$ gives exact tie-grouped PR-AUC = prevalence **`0.0584`** (`92 / 1,576` valid RI obs on VAL; `0.0709` on `87 / 1,227` valid RI obs on TEST).
  - *Stage:* Lag-1 carryover ($20.00\%$ balanced accuracy).
  - *Track Displacement (+24h):* Stationary persistence $\Delta x = 0, \Delta y = 0$ ($477.87\text{ km}$ error on VAL, `n = 270`).

### 3. Per-Seed Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. Reference (S24 Ep10)

*Deltas defined as $\Delta = \text{Baseline} - \text{TC-GraphFormer S24 Ep10}$. Labeled as **per-seed** paired comparisons. Asterisk (*) denotes statistically significant difference at $\alpha=0.05$ (95% CI excludes 0).*

| Baseline Model | `n` (Scored Obs) | Wind MAE $\Delta$ (kt) [95% CI] | Major Hurricane MAE $\Delta$ (kt) [95% CI] | Pressure MAE $\Delta$ (hPa) [95% CI] | dV24 MAE $\Delta$ (kt) [95% CI] | RI PR-AUC $\Delta$ [95% CI] | +24h Track $\Delta$ (km) [95% CI] |
| :--- | :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNLSTM 3-Seed Ens** | 1,815 | +1.36 [+0.05, +2.46]* | +0.59 [-0.48, +2.88] | +0.62 [-0.26, +1.15] | +0.56 [-0.47, +1.43] | -0.0820 [-0.2885, +0.0557] | -0.58 [-2.73, +1.31] |
| **ConvLSTM 3-Seed Ens** | 1,815 | +1.89 [+0.61, +2.67]* | +1.35 [-0.03, +5.28] | +1.44 [-0.58, +2.94] | +0.35 [-0.89, +1.20] | -0.0366 [-0.1554, +0.0938] | +1.49 [-5.37, +6.07] |
| **Tabular GBDT (24h Forecast)** | 1,815 | +5.70 [+4.88, +7.01]* | +5.65 [+3.11, +6.64]* | +4.92 [+3.97, +6.31]* | +0.95 [-0.19, +2.33] | -0.2340 [-0.4616, +0.0645] | +0.27 [-11.95, +8.01] |
| **Climatology** | 1,815 | +17.86 [+9.57, +26.17]* | +60.23 [+57.53, +62.67]* | +13.17 [+5.71, +20.33]* | +2.53 [+0.79, +4.76]* | -0.4927 [-0.672, -0.174]* | +0.27 [-11.95, +8.01] |
| **Persistence (24h Forecast)** | 1,815 | +5.24 [+4.40, +6.41]* | +4.98 [+1.06, +6.19]* | +4.79 [+3.85, +6.03]* | +2.52 [+0.78, +4.76]* | -0.4927 [-0.672, -0.174]* | +264.99 [+223.96, +316.04]* |

### 4. Architectural Component Ablations (Single-Seed 42 on VAL Partition)

Each core architectural tier was systematically disabled under the exact S24 recipe, evaluated via `canonical_eval.py`, and compared against both the single-seed reference (Ep10) and the **S24 3-seed mean ($16.76 \pm 0.67$)**:

| Model Architecture (Single-Seed 42) | Feature Flag | Best Epoch | `n` (Scored Obs) | Global VAL Loss | Wind MAE (kt) | Major Hurricane MAE (kt) | dV24 MAE (kt) | RI PR-AUC | +24h Track (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 (3-Seed Mean ± Std)** | Full Architecture | 3 Seeds | 1,815 | **16.76 ± 0.67** | **7.28 ± 0.39** | **7.91 ± 0.27** | **10.00 ± 0.15** | **0.5074 ± 0.0438** | **213.17 ± 0.91** |
| **TC-GraphFormer S24 3-Seed Ensemble** | Full Architecture | Ensemble | 1,815 | **15.2303** | **6.86** | **7.21** | **9.63** | **0.6015** | **212.99** |
| **TC-GraphFormer S24 Ep10 (Reference)** | Full Architecture | 10 | 1,815 | **15.9896** | **6.85** | **7.68** | **9.86** | **0.5511** | **212.88** |
| **No Polar Spatial Graph** | `no_graph: true` | 5 | 1,815 | 16.4930 | 7.21 | 8.47 | 9.98 | 0.4196 | 214.00 |
| **No Cross-Modal Fusion** | `no_fusion: true` | 3 | 1,815 | 16.0701 | 7.43 | 7.33 | 10.39* | 0.3831 | 216.26 |
| **No Temporal Transformer** | `no_temporal: true` | 5 | 1,815 | 17.8388* | 7.67* | 9.53* | 10.49* | 0.4151 | 213.74 |

- **Per-Seed Paired Bootstrap CIs vs. Full Model (Seed 42 Ep10, $\Delta = \text{Ablation} - \text{Full}$):**
  - **no_graph:** $\Delta\text{Wind} = +0.36\text{ kt } [-0.05, +0.67]$, $\Delta\text{Major} = +0.79\text{ kt } [-0.89, +2.64]$, $\Delta\text{RI} = -0.1314\text{ } [-0.2307, +0.0611]$.
  - **no_fusion:** $\Delta\text{Wind} = +0.58\text{ kt } [-0.28, +1.44]$, $\Delta\text{dV24} = \mathbf{+0.54\text{ kt } [+0.14, +1.16]^*}$ (**statistically significant degradation**), $\Delta\text{RI} = -0.1680\text{ } [-0.2690, +0.0767]$.
  - **no_temporal:** $\Delta\text{Wind} = \mathbf{+0.82\text{ kt } [+0.27, +1.26]^*}$ (**significant**), $\Delta\text{Major} = \mathbf{+1.85\text{ kt } [+0.79, +4.22]^*}$ (**significant**), $\Delta\text{dV24} = \mathbf{+0.63\text{ kt } [+0.19, +1.21]^*}$ (**significant**).
- **Physical & Loss Takeaways:**
  - Both `no_graph` ($16.4930$) and `no_fusion` ($16.0701$) fall comfortably within the single-seed random variance of the S24 architecture ($16.76 \pm 0.67$) and show **no global loss benefit for the graph or fusion modules** over simple pooling.
  - Only `no_temporal` ($17.8388$) exhibits a distinct, unambiguous degradation ($+1.08$ above 3-seed mean, $+1.85$ above Ep10), proving that tracking convective history across asynchronous overpasses ($T \le 4$) is the primary driver of forward forecasting skill. Cross-modal attention specifically aids 24h intensity change dynamics ($\Delta V_{24\text{h}}$).

### 5. Evaluation-Time Missing-Sensor Robustness (VAL Partition, Seed-42 Checkpoints, Zero Retraining)

Regenerated in one unified run across seed-42 checkpoints on the unseen VAL partition (`n = 1,815` wind, `n = 245` major hurricane $\ge 96\text{ kt}$, `n = 1,604` pressure; see `reports/final/missing_sensor_robustness.csv` / `.md`):

| Sensor Dropout Scenario | TC-GraphFormer Wind / Major / Press ($\Delta$) | CNNLSTM Wind / Major / Press ($\Delta$) | ConvLSTM Wind / Major / Press ($\Delta$) |
| :--- | :---: | :---: | :---: |
| **All Modalities Intact (Baseline)** | **6.85 / 7.68 kt / 5.75 hPa** (0.00 / 0.00 / 0.00) | 8.64 / 9.70 kt / 7.03 hPa (0.00 / 0.00 / 0.00) | 8.59 / 8.96 kt / 6.81 hPa (0.00 / 0.00 / 0.00) |
| **Drop IR Only** | 8.95 / 11.20 kt / 8.11 hPa (+2.10 / +3.52 / +2.36) | 12.15 / 17.68 kt / 8.74 hPa (+3.51 / +7.98 / +1.71) | 13.10 / 26.25 kt / 11.33 hPa (+4.51 / +17.29 / +4.52) |
| **Drop PMW Only** | 7.49 / 7.87 kt / 5.60 hPa (+0.64 / +0.19 / -0.15) | 8.71 / 9.51 kt / 6.79 hPa (+0.07 / -0.19 / -0.24) | 9.08 / 8.24 kt / 6.70 hPa (+0.49 / -0.72 / -0.11) |
| **Drop GPROF Only** | 8.18 / 9.32 kt / 5.80 hPa (+1.33 / +1.64 / +0.05) | 9.67 / 14.31 kt / 8.25 hPa (+1.03 / +4.61 / +1.22) | 10.82 / 17.44 kt / 8.05 hPa (+2.23 / +8.48 / +1.24) |
| **Drop RADAR Only** | 6.85 / 7.87 kt / 5.75 hPa (0.00 / +0.19 / 0.00) | 8.56 / 10.12 kt / 7.04 hPa (-0.08 / +0.42 / +0.01) | 8.39 / 9.13 kt / 6.79 hPa (-0.20 / +0.17 / -0.02) |
| **Drop ENV Only** | 18.80 / 32.44 kt / 13.69 hPa (+11.95 / +24.76 / +7.94) | 15.72 / 36.41 kt / 15.48 hPa (+7.08 / +26.71 / +8.45) | 13.76 / 21.79 kt / 9.97 hPa (+5.17 / +12.83 / +3.16) |
| **Drop All Satellite (ENV Only)** | 16.30 / **15.67 kt** / 11.12 hPa (+9.45 / **+7.99** / +5.37) | 17.66 / 49.88 kt / 12.06 hPa (+9.02 / +40.18 / +5.03) | 16.32 / 42.85 kt / 12.77 hPa (+7.73 / +33.89 / +5.96) |

- **Out-of-Distribution Caveat & Honest Wind Reading:** Because all models were trained with PMW present in 98.6% and ERA5 in 97.4% of overpasses (with no modality-dropout regularization), evaluation-time sensor dropping is an OOD perturbation for all architectures. On **all-wind MAE (`n = 1,815`)**, TC-GraphFormer does **not** degrade less than the recurrent baselines (`+9.45 kt` under Drop All Satellite vs. `+9.02 kt` CNNLSTM and `+7.73 kt` ConvLSTM; `+11.95 kt` under Drop ENV Only vs. `+7.08 kt` and `+5.17 kt`). TC-GraphFormer's smaller degradation under all-satellite dropout is specific to **major-hurricane MAE (`n = 245`)** (`+7.99 kt` to `15.67 kt`, vs. `+40.18 kt` to `49.88 kt` for CNNLSTM and `+33.89 kt` to `42.85 kt` for ConvLSTM).
- **Note on Heuristic Explainability Artifacts:** Figures previously produced by `scripts/export_explainability_maps.py` (`reports/final/figures/explainability/`) are explicitly marked **heuristic (`HEURISTIC_PROXY_NOT_REAL_ATTENTION`)** because they used hardcoded modality-presence multipliers (`1.5/1.2/0.8`) and pre-MPNN pool inputs rather than real extracted attention weights; they are excluded from scientific claims.

### 6. Documented Negative / Neutral Result: Present-Only Masking (`encode_present_only`)

As part of the optimization campaign, dynamic frame gathering (`encode_present_only`) was evaluated across seeds 42, 43, and 44 to test whether skipping absent frames during BatchNorm computation improves representations:
- **Trajectory Stability:** Mean validation loss across epochs 6–15 was essentially unchanged ($18.03$ for present-only vs. $18.20$ for baseline S24, $\Delta = -0.17$).
- **Metric Decoupling:** While best-checkpoint global validation loss showed a numerical decrease, task decomposition revealed this was driven entirely by the weighted RI BCE loss term due to shifted logit distributions, **with no gain in RI PR-AUC** ($0.5943$ vs. $0.6015$, $\Delta = -0.0072$, 95% CI $[-0.050, +0.053]$).
- **Track Degradation:** +24h track displacement error degraded significantly by **$+1.57\text{ km}$** ($214.55\text{ km}$ vs. $212.99\text{ km}$, 95% CI $[+0.77, +2.72]^*$).
- **Scientific Ruling:** Present-only gathering is documented as a neutral-to-negative finding; standard zero-padding with attention key-padding masks remains the production baseline.

### 7. Validation Loss Concentration Audit

Validation loss is heavily concentrated in a small subset of extreme tropical cyclones:
- Exactly 3 storms account for **58.12%** of total validation weighted wind loss:
  1. **WP102018 (Super Typhoon Maria):** 26.69% of total weighted wind loss (Category 5 super typhoon, massive eyewall expansion).
  2. **EP072014 (Hurricane Genevieve):** 18.37% of total weighted wind loss (explosive rapid intensification in East Pacific).
  3. **WP262003 (Super Typhoon Lupit):** 13.06% of total weighted wind loss (erratic intensity fluctuations).
- The remaining 14 validation cyclones collectively account for only 41.88% of validation loss.

---

## Quick Start in 5 Minutes

### 1. Prerequisites
- Python 3.9, 3.10, 3.11, 3.12, or 3.13
- Git and Git LFS (recommended)
- Optional: NVIDIA GPU with CUDA 12.x for accelerated training

### 2. Clone and Setup Environment
```bash
# Clone the repository
git clone https://github.com/hoshikrana/TC-GraphFormer-Forecasting-prediction-Model.git
cd TC-GraphFormer-Forecasting-prediction-Model

# Create and activate virtual environment
python -m venv .venv

# On Linux / macOS:
source .venv/bin/activate
# On Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies
```bash
# Install pinned dependencies
pip install -r requirements-pinned.txt

# Install TC-GraphFormer in development mode
pip install -e .
```

### 4. Run the Automated Test Suite
Execute the full Python regression, exporter, and inference parity suite (**322 tests**, 6 skipped):
```bash
python -m unittest discover -s tests -p "test_*.py"
```

Verify the frontend build and Playwright desktop/mobile E2E suite (**57 assertions**):
```bash
cd web && npx tsc --noEmit && npm run lint && npm run build && cd ..
node scripts/run_browser_tests.js
```

### 5. Reproduce Canonical Validation Metrics
```bash
python src/evaluation/canonical_eval.py --checkpoint checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt --split val
```

---

## Reproducibility & Execution Instructions

TC-GraphFormer provides a containerized Docker configuration and standard Makefile targets for 100% turnkey reproduction:

### Reproduction via Docker (Recommended)
```bash
# Build reproducibility container
docker build -t tc-graphformer:latest .

# Run canonical validation reproduction inside container
docker run --gpus all -v /path/to/data:/workspace/data -v /path/to/checkpoints:/workspace/checkpoints tc-graphformer:latest
```

### Reproduction via Makefile
```bash
# Verify data directory presence
make download-data

# Run full test suite (295 tests)
make test

# Reproduce canonical validation metrics and baseline comparison table
make reproduce-val

# Re-generate all final figures, PDF research report, and robustness tables
make reproduce-report
```

---

## Limitations & Honest Negative Results

1. **Small Sample Size of Evaluation Storms:** The unseen VAL set consists of 17 tropical cyclones with 1,815 observations. Rapid Intensification events are rare (~92 positive events in VAL), widening the confidence intervals on RI PR-AUC.
2. **Single-Seed Sensitivity & Noise:** Evaluation across three identical S24 seeds reveals an intrinsic training variance (VAL loss $16.76 \pm 0.67$, composite relative error $0.5845 \pm 0.0179$, wind MAE $7.28 \pm 0.39\text{ kt}$). Single-seed records must be interpreted in conjunction with multi-seed ensemble bounds.
3. **Track Displacement Head Ceiling (Null Result):** The multi-task neural track head achieves $212.88\text{ km}$ error at +24h, providing a modest $+0.27\text{ km}$ margin over the causal velocity projection baseline ($213.15\text{ km}$). The bootstrap 95% confidence interval $[-12.49, +7.99]\text{ km}$ includes zero, indicating **no statistically significant track forecasting skill over causal velocity extrapolation**.
4. **Regularization R1 Rejection (Negative Result):** The R1 regularization suite (Exponential Moving Average $\beta=0.999$, Modality Dropout $p=0.10$, Token Dropout $p=0.10$, storm-balanced sampling) degraded performance (VAL loss 17.92 vs. S24 15.99) and was formally rejected.
5. **Historical v2.4 PMW Pilot:** The v2.4 PMW-only training experiment was an exploratory pilot on an earlier 80-storm split and is not part of the canonical production recipe.
6. **One-Time Frozen Held-Out Test (`FINAL_TEST`):** The `FINAL_TEST` partition (`1998–2019`, 17 storms, 1,429 observations) was evaluated strictly once after model selection was frozen (`reports/final/final_test_benchmark.md`); no hyperparameter tuning or re-inference on `FINAL_TEST` is permitted.
7. **Uncalibrated Rapid Intensification Output:** The RI head outputs a class-weighted diagnostic score (`pos_weight=18.10`), not a calibrated operational probability.
8. **Current-Time Pressure Diagnosis Only:** Minimum central pressure ($P_{\min}$) is diagnosed at overpass issue time (`+0h`) only; no `+6h..+24h` pressure forecasts are produced.

---

## Experiment Ledger & Cryptographic Seeds

All experiments are registered with deterministic random seeds and configuration hashes:

| Experiment Name | Model Architecture | Random Seed | Config Hash | Best Epoch | Global VAL Loss | Description / Purpose |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| `exp_s24_seed42` | TC-GraphFormer | 42 | `c451dd564f7d` | 10 | **15.9896** | Primary Reference Model (S24 Recipe, V1 Loss, `ri_pos_weight=18.10`) |
| `exp_s24_seed43` | TC-GraphFormer | 43 | `c451dd564f7d` | 9 | 17.0634 | Multi-seed stability evaluation run 2 |
| `exp_s24_seed44` | TC-GraphFormer | 44 | `c451dd564f7d` | 12 | 17.2255 | Multi-seed stability evaluation run 3 |
| `exp_cnnlstm_seed42` | CNNLSTM | 42 | `c451dd564f7d` | 14 | 18.2541 | Standard CNN-LSTM baseline (Seed 42) |
| `exp_cnnlstm_seed43` | CNNLSTM | 43 | `c451dd564f7d` | 11 | 17.4320 | Standard CNN-LSTM baseline (Seed 43) |
| `exp_cnnlstm_seed44` | CNNLSTM | 44 | `c451dd564f7d` | 13 | 19.4215 | Standard CNN-LSTM baseline (Seed 44) |
| `exp_convlstm_seed42` | ConvLSTM | 42 | `c451dd564f7d` | 8 | 19.4721 | Standard Spatiotemporal ConvLSTM baseline (Seed 42) |
| `exp_convlstm_seed43` | ConvLSTM | 43 | `c451dd564f7d` | 10 | 18.9324 | Standard Spatiotemporal ConvLSTM baseline (Seed 43) |
| `exp_convlstm_seed44` | ConvLSTM | 44 | `c451dd564f7d` | 12 | 20.8512 | Standard Spatiotemporal ConvLSTM baseline (Seed 44) |
| `exp_r1_seed42` | TC-GraphFormer (R1 Reg) | 42 | `585da882bc2f` | 24 | 17.9241 | Regularization experiment (EMA, ModDrop, TokDrop, Sampler) — Rejected |
| `exp_s24_no_graph` | TC-GraphFormer (Ablation) | 42 | `e6537bd66dc8` | 5 | 16.4930 | Component Ablation: Polar Graph disabled |
| `exp_s24_no_fusion` | TC-GraphFormer (Ablation) | 42 | `a569b5e83457` | 3 | 16.0701 | Component Ablation: Cross-Modal Fusion disabled |
| `exp_s24_no_temporal` | TC-GraphFormer (Ablation) | 42 | `9a2b127272c1` | 5 | 17.8388 | Component Ablation: Temporal Transformer disabled |

---

## Two-Machine Distributed Architecture

To scale across the full historical archive, the framework implements an operational two-machine architecture:

```
┌──────────────────────────────────────┐          ┌──────────────────────────────────────┐
│  Machine A: Workstation / Ingestion  │          │    Machine B: Dedicated GPU Node     │
│  (Windows 11 / Linux Laptop)         │          │    (Linux / Cloud GPU Server)        │
│                                      │          │                                      │
│  • AWS S3 Acquisition & Staging      │          │  • High-Throughput NVMe Shard Cache  │
│  • tcprimed_pipeline Preprocessing   │          │  • PyTorch 2.x + CUDA 12.x / cuDNN   │
│  • Quality Control & Validity Masks  │          │  • Multi-Epoch Pretraining & Tuning  │
│  • Manifest Generation & Export      │          │  • Automated Mixed Precision (FP16)  │
└──────────────────┬───────────────────┘          └──────────────────▲───────────────────┘
                   │                                                 │
                   └────── Fast Binary Shards + SHA-256 Checksum ────┘
```

1. **Machine A Exports Shards:** Packages processed datasets into sequential archives with cryptographic hashes:
   ```bash
   python src/infrastructure/export_shards.py \
       --processed-dir data/processed/pilot \
       --split-manifest reports/pipeline/storm_split_manifest.csv \
       --sample-index reports/pipeline/sample_index.csv \
       --output-dir staging/shards \
       --manifest-name staging_manifest.json
   ```
2. **Machine B Verifies Integrity:** Ensures 100% bitwise data integrity before initiating GPU workloads:
   ```bash
   python src/infrastructure/verify_transfer.py \
       --staging-manifest staging/staging_manifest.json \
       --shards-dir staging/shards
   ```

---

## Repository Structure

```text
TC-GraphFormer-Forecasting-prediction-Model/
├── tc_graphformer_architecture.pdf  # Vector architecture diagram (PDF)
├── Dockerfile                       # Reproducibility container definition
├── Makefile                         # Turnkey execution automation targets
├── requirements-pinned.txt          # Pinned dependency requirements
├── configs/                         # System and experiment configuration profiles
│   ├── model.yaml                   # Architectural dimensions (d_model=128, heads, layers)
│   ├── pretraining.yaml             # Self-supervised Masked Feature Modeling (MFM) config
│   ├── multitask_training.yaml      # Multi-task supervised training hyperparameters
│   ├── exp_s24_no_graph_seed42.yaml # Ablation config: polar graph disabled
│   ├── exp_s24_no_fusion_seed42.yaml# Ablation config: cross-modal fusion disabled
│   └── exp_s24_no_temporal_seed42.yaml # Ablation config: temporal transformer disabled
├── docs/                            # Documentation and architecture assets
│   └── images/
│       ├── architecture_overview.png # High-resolution architecture diagram (300 DPI)
│       ├── tc_graphformer_architecture.png # Exact rendered architecture image
│       └── tc_graphformer_architecture.pdf # Preserved vector architecture PDF
├── tcprimed_pipeline/               # Stage 1: Data Ingestion & Extraction Engine
│   ├── pipeline_runner.py           # Orchestration engine with resume capability
│   ├── netcdf_reader.py             # Multi-sensor NetCDF-4 extractor
│   ├── metadata_extractor.py        # Storm coordinates, timestamps, Best Track labels
│   ├── environmental_matcher.py     # Causal ERA5 reanalysis matching (t_env <= t_overpass)
│   ├── modality_processors.py       # Coordinate-aware resampling and PMW frequency alignment
│   ├── quality_control.py           # Spatial coverage masking, fill values, QA filtering
│   └── storage_writer.py            # HDF5 container serializer (13.7x compression)
├── src/                             # Stage 2: Deep Learning Neural Network System
│   ├── data/                        # Dataset loaders and collate functions
│   │   ├── dataset.py               # TCPRIMEDDataset reading HDF5 containers
│   │   ├── sequence_dataset.py      # Causal multi-overpass trajectory builder (T <= 4)
│   │   └── collate.py               # Multi-modal batch collation with tensor validity masks
│   ├── models/                      # TC-GraphFormer Neural Network Modules
│   │   ├── tc_graphformer.py        # Unifying multi-modal model class
│   │   ├── baselines.py             # Standard CNNLSTM and ConvLSTM baselines
│   │   ├── encoders/                # Dedicated encoders (IR, PMW, GPROF, Radar, Env)
│   │   ├── fusion/                  # CrossModalFusion transformer with validity masking
│   │   ├── graph/                   # Polar SpatialGraphEncoder with 8D geometric edges
│   │   ├── temporal/                # Continuous-time causal transformer with dt embeddings
│   │   └── heads/                   # Multi-task heads (Intensity, Pressure, Stage, Track, RI)
│   ├── training/                    # Optimization engines and loss functions
│   │   ├── losses.py                # MultiTaskLoss with symmetric displacement masking
│   │   ├── trainer.py               # Gradient accumulation, AMP, and checkpointing
│   │   ├── pretrain.py              # Self-supervised pretraining workflow
│   │   └── train_multitask.py       # Multi-task supervised training pipeline
│   ├── evaluation/                  # Benchmark evaluation suite
│   │   └── canonical_eval.py        # Canonical metric evaluator and prediction serializer
│   └── infrastructure/              # Distributed staging and hardware utilities
├── web/                             # Next.js 14 Static Research Website (6 routes)
│   ├── .env.example                 # Sample public inference environment variables (no secrets)
│   ├── next.config.mjs              # Static export configuration (output: 'export')
│   ├── public/data/v1/              # 17 VAL storms, 1,815 archived forecasts, 88 sensor PNGs
│   └── src/                         # App Router pages, MapLibre maps, SVG charts, inference client
├── services/inference/              # Verified CPU PyTorch Serving Adapter (FastAPI & Gradio)
│   ├── core.py                      # InferenceService with strict SHA-256 verification
│   ├── app_fastapi.py               # HTTP REST API (/health, /readiness, /models, /predict)
│   ├── app_gradio.py                # Gradio UI adapter
│   ├── Dockerfile                   # Non-root CPU inference container
│   ├── model.safetensors            # Canonical serving weights (S24_Ep10, 11.73 MB)
│   ├── MODEL_CARD.md                # Model provenance, parity, and safety limitations
│   └── fixtures/                    # 25 validation fixtures + manifest for parity tests
├── deployment/                      # Cloud Deployment Guides & Hugging Face Space Bundle
│   ├── DEPLOYMENT.md                # Cloudflare Pages, Hugging Face, Docker & portable demo guide
│   └── huggingface/                 # Standalone Gradio Space source + 25 input-only fixtures
├── portable-demo/                   # Portable Windows Demo scripts (Setup/Start/Stop-Demo.ps1)
├── scripts/                         # Web exporters, packagers, audits, and browser E2E runner
├── tests/                           # Comprehensive Test Suite (322 Python tests)
│   ├── test_pipeline_units.py       # Unit tests for preprocessing components
│   ├── test_pipeline_real_data.py   # Integration tests on real NetCDF overpasses
│   ├── test_web_data_exporter.py    # Web catalog, coordinate & sanitization integrity tests
│   ├── test_web_static_site.py      # Static asset & manifest validation tests
│   ├── test_inference_service.py    # Safetensors SHA-256, 25-fixture parity & FastAPI tests
│   ├── test_ablations.py            # Feature flag tests for architectural ablations
│   └── test_phase2e*.py             # Scientific regression and closure test suites
└── reports/                         # Audit matrices, EDA reports, UX audits, and final submission
    ├── final/
    │   ├── TC_GraphFormer_Research_Report.md  # Complete university submission report
    │   ├── TC_GraphFormer_Research_Report.pdf # 27-page typeset publication report
    │   ├── final_test_benchmark.md            # Frozen one-time FINAL_TEST evaluation tables
    │   ├── claims_audit.csv                   # Empirical claims verified against canonical data
    │   ├── baseline_comparison.md             # Baseline comparison table and CIs
    │   ├── ablation_table.md                  # Component ablation table and bootstrap CIs
    │   ├── missing_sensor_robustness.md       # Evaluation-time sensor dropout robustness
    │   └── robustness_tables.md               # Saffir-Simpson, basin, and storm concentration
    ├── web_ux/                                # Phase 4D/4E UX audit & portability reports
    └── canonical/                             # Serialized predictions (.npz) and metrics (.json)
```

---

## Citation & Acknowledgments

If you use TC-GraphFormer or this pipeline in your research, please cite:

```bibtex
@software{rana2026tcgraphformer,
  author       = {Hoshik Rana},
  title        = {TC-GraphFormer: Multimodal Spatiotemporal Graph-Transformer for Tropical Cyclone Forecasting},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/hoshikrana/TC-GraphFormer-Forecasting-prediction-Model}
}
```

### Dataset Citation
> Rozoff, C., et al. (2021). *NOAA Tropical Cyclone PRecipitation, Infrared, Microwave, and Environmental Dataset (TC PRIMED v01r01-final)*. NOAA National Centers for Environmental Information. Distributed via the AWS Open Data Sponsorship Program: `s3://noaa-nesdis-tcprimed-pds/`.

---

## Security, Data Attribution & License

- **Full Attribution & Redistribution Audit:** See [`docs/DATA_ATTRIBUTION_AND_REDISTRIBUTION_AUDIT.md`](docs/DATA_ATTRIBUTION_AND_REDISTRIBUTION_AUDIT.md) for the complete dataset, imagery, basemap, and open-source dependency audit.
- **Software License:** This repository's source code is licensed under the [MIT License](LICENSE).
- **Security Posture:** Zero credentials, API keys, or `.env` secrets are stored in this repository or its branch history. Public frontend environment variables (`web/.env.example`) contain only non-secret endpoint configuration. All inference requests validate `sample_id` against a strict 25-fixture allowlist and reject path traversal.
- **Data & Imagery Attribution:**
  - **NOAA TC PRIMED v01r01-final:** Publicly distributed U.S. government research dataset (`s3://noaa-nesdis-tcprimed-pds/`); derived storm trajectories, metrics, and calibrated 88 PNG overpass plots are attributed to NOAA NCEI / CSU CIRA.
  - **ECMWF ERA5 Reanalysis:** Derived environmental fields generated using Copernicus Climate Change Service information (neither the European Commission nor ECMWF is responsible for any use made of the information).
  - **NASA TRMM / GPM:** Passive microwave, GPROF precipitation, and Ku-band radar observations courtesy of NASA / JAXA.
  - **Map Basemaps:** Interactive dark vector tiles rendered client-side via MapLibre GL using OpenFreeMap / OpenMapTiles (`© OpenStreetMap contributors`).
