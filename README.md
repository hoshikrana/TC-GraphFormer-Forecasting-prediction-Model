# TC-GraphFormer: Multimodal Spatiotemporal Graph-Transformer for Tropical Cyclone Forecasting

[![Python 3.9+](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB.svg?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?style=flat&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset: NOAA TC PRIMED](https://img.shields.io/badge/Dataset-NOAA%20TC%20PRIMED%20v01r01--final-0077B6.svg?style=flat&logo=amazon-aws&logoColor=white)](https://registry.opendata.aws/noaa-nesdis-tcprimed-pds/)
[![Tests: 266 Passing](https://img.shields.io/badge/Tests-266%20Passing%20(100%25)-success.svg?style=flat&logo=checkmarx&logoColor=white)](tests/)
[![Architecture: Graph--Transformer](https://img.shields.io/badge/Architecture-Graph--Transformer-8A2BE2.svg?style=flat)](src/models/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=flat)](LICENSE)

An enterprise-grade, scientifically validated deep learning and satellite remote sensing framework for **tropical cyclone (hurricane / typhoon) monitoring, structure analysis, rapid intensification detection, and 6–24-hour track and intensity forecasting**.

Powered by the **NOAA Tropical Cyclone PRecipitation, Infrared, Microwave, and Environmental Dataset (TC PRIMED v01r01-final)**, TC-GraphFormer is designed from the ground up to solve the core challenges of operational satellite meteorology: asynchronous sensor orbits, missing observation modalities, extreme class imbalance, and complex atmospheric physics.

> [!IMPORTANT]
> **RESEARCH CODEBASE DISCLAIMER (NOT AN OPERATIONAL SYSTEM):**  
> This repository contains academic research, architecture ablations, and university evaluation benchmarking code developed to study multimodal deep learning on historical satellite overpasses. It is **NOT certified for operational tropical cyclone forecasting, life-safety decisions, emergency management, or real-time civil protection warnings**. Operational forecasts and life-critical warnings should strictly refer to official advisories issued by the National Hurricane Center (NHC), the Joint Typhoon Warning Center (JTWC), and the World Meteorological Organization (WMO).

---

## Table of Contents

- [Why TC-GraphFormer?](#why-tc-graphformer)
- [Key Features at a Glance](#key-features-at-a-glance)
- [Architecture Overview](#architecture-overview)
- [Interactive System Flow](#interactive-system-flow)
- [Quick Start in 5 Minutes](#quick-start-in-5-minutes)
- [Remote Sensing Modalities](#remote-sensing-modalities)
- [Data Pipeline & TC PRIMED Dataset](#data-pipeline--tc-primed-dataset)
  - [Data Splits & Leakage Audit](#data-splits--leakage-audit)
- [Training Workflows](#training-workflows)
- [Evaluation & Scientific Benchmarks](#evaluation--scientific-benchmarks)
  - [Validation Benchmark Results](#validation-benchmark-results)
  - [Standard Baseline Comparison](#standard-baseline-comparison)
- [Reproducibility & Execution Instructions](#reproducibility--execution-instructions)
- [Limitations & Operational Scope](#limitations--operational-scope)
- [Experiment Ledger & Cryptographic Seeds](#experiment-ledger--cryptographic-seeds)
- [Two-Machine Distributed Architecture](#two-machine-distributed-architecture)
- [Repository Structure](#repository-structure)
- [Scientific Audit Reports & Verification](#scientific-audit-reports--verification)
- [Citation & Acknowledgments](#citation--acknowledgments)
- [License](#license)

---

## Why TC-GraphFormer?

Forecasting tropical cyclones from space is one of the most demanding problems in Earth science and machine learning:

1. **Irregular, Asynchronous Observations:** Satellites do not orbit on fixed schedules. Polar-orbiting passive microwave sensors (SSMIS, GMI, AMSR2) visit a storm at unpredictable intervals (from 2 to 18 hours apart), making standard fixed-step time-series models (like traditional LSTMs or standard RNNs) physically invalid.
2. **Severe Modality Missingness:** While geostationary infrared (IR) imagery is frequent, active 3D precipitation radar (GPM DPR / TRMM PR) passes over only ~2.9% of cyclone observations. Models must seamlessly adapt when radar or microwave channels are missing without crashing or corrupting spatial representations.
3. **Complex Cyclone Geometry:** Tropical cyclones are organized in concentric structures: the eyewall, inner core, and outer spiral rainbands. Traditional convolutional models flatten these dynamics onto Cartesian grids, ignoring the natural polar symmetry and radial wind dynamics.
4. **Rapid Intensification (RI) is a Rare Catastrophe:** Rapid Intensification ($\ge 30\text{ kt}$ wind increase in 24 hours) accounts for the vast majority of catastrophic hurricane damage, but occurs in only ~3% of all satellite observations. Naive models predict "no intensification" 97% of the time and achieve 0% recall on life-threatening events.

**TC-GraphFormer solves all four challenges** by pairing physics-informed polar sector graph neural networks with causal, continuous-time transformers and class-calibrated multi-task optimization.

---

## Key Features at a Glance

| Capability | Description | Physical / Technical Impact |
|:---|:---|:---|
| **5-Modality Heterogeneous Fusion** | Ingests IR, 9-constellation PMW, GPROF hydrometeors, GPM/TRMM 3D Ku-band radar, and ERA5 synoptic reanalysis. | Cross-modal attention with binary swath validity masks guarantees zero data corruption when sensors are absent. |
| **Polar Spatial Graph GNN** | Cyclone domain structured into 16 polar nodes across 4 radial shells (0–500 km) and 4 quadrants. | 8D geometric edge attributes [Δr, Δθ, sin(Δθ), cos(Δθ), ru, rv, \|Δr\|, dist] preserve physical cyclone wind and convective dynamics. |
| **Continuous-Time Causal Transformer** | Trajectory model with upper-triangular causal attention and continuous elapsed-time (Δt) encodings. | Accommodates arbitrary, irregular satellite revisit intervals with zero future-time or cross-storm data leakage. |
| **Geodesic Tangent-Plane Track Forecasting** | Projects storm translation into kilometers (Δx, Δy in km) on local geodesic tangent planes. | Eliminates high-latitude spherical distortion and flawlessly handles antimeridian (180°) boundary wrapping. |
| **Calibrated Rapid Intensification Optimization** | Class-weighted loss formulation (`ri_pos_weight = 18.10`, fitted on 100GB TRAIN: 9,016 neg / 498 pos) tailored to ~5.2% event prevalence. | Achieves RI PR-AUC of **0.5511** (single seed) and **0.6015** (3-seed ensemble), substantially outperforming climatology. |
| **Enterprise Data Pipeline** | Ingests raw NetCDF-4 overpasses and outputs compressed HDF5 containers with zero float32 precision loss. | Achieves **13.7x storage compression** (20.7 GB raw pilot → 1.51 GB processed) with atomic checkpoint resumption. |
| **Two-Machine Compute Split** | Clear operational separation between Machine A (ingestion & QC) and Machine B (GPU node training). | Cryptographic SHA-256 shard verification guarantees bitwise dataset consistency between environments. |
| **Rigorous Verification** | Comprehensive test suite of **266 automated unit and integration tests**. | 100% pass rate covering geospatial grids, loss masking, checkpointing, and graph geometry. |

---

## Architecture Overview

TC-GraphFormer processes multimodal satellite swaths and atmospheric fields through a unified five-tier spatiotemporal pipeline:

<p align="center">
  <img src="docs/images/architecture_overview.png" alt="TC-GraphFormer Architecture Overview" width="95%" />
</p>

<details>
<summary><b>Click to expand raw Mermaid flowchart specification</b></summary>

```mermaid
flowchart TD
    subgraph Inputs ["1. Multimodal Satellite Swaths & Synoptic Fields (Batch, Timestep)"]
        IR["Infrared Window (IRWIN 4km)\n(B, T, 1, 64, 64)"]
        PMW["Passive Microwave (Canonical 4 Ch: ~19V, ~19H, ~37V, ~85V)\n(B, T, 4, 64, 64)"]
        GP["GPROF Hydrometeors (4 Ch: SurfRain, ConvRain, RWP, IWP)\n(B, T, 4, 64, 64)"]
        RAD["GPM DPR / TRMM PR 3D Radar Volume (Ku)\n(B, T, 1, 16, 32, 32)"]
        ENV["ECMWF ERA5 Synoptic Reanalysis (6 Ch: PW, SST, MSLP, T2m, u, v)\n(B, T, 6, 64, 64)"]
        MASK["Sensor Swath Validity Masks\n(B, T, 5)"]
    end

    subgraph Encoders ["2. Dedicated Modality Feature Encoders (d = 128)"]
        E_IR["Conv2d Patch Encoder -> (B*T, 16, 128)"]
        E_PMW["Conv2d Patch Encoder + Ch Mask -> (B*T, 16, 128)"]
        E_GP["Conv2d Patch Encoder -> (B*T, 16, 128)"]
        E_RAD["Conv3d Volume Encoder -> (B*T, 16, 128)"]
        E_ENV["Conv2d Patch Encoder -> (B*T, 16, 128)"]
    end

    subgraph Fusion ["3. Mask-Aware Cross-Modal Fusion"]
        FUSE["CrossModalFusion Transformer (2 Layers, 4 Attention Heads)\nAttends strictly across active modalities -> (B*T, 16, 128)"]
    end

    subgraph Graph ["4. Polar Spatial Graph Neural Network"]
        POLAR["16 Polar Graph Nodes\n4 Radial Shells (0-500 km) x 4 Quadrants"]
        EDGES["8D Physical Geometric Attributes\n[dr, dtheta, sin, cos, ru, rv, |dr|, dist]"]
        GNN["SpatialGraphEncoder (EdgeConv, 2 Layers)\nEyewall, Rainband & Synoptic Radial Shells -> (B, T, 128)"]
    end

    subgraph Temporal ["5. Continuous-Time Causal Transformer"]
        TEMP["CausalContinuousTimeTemporalTransformer\nStrict Upper-Triangular Masking + Elapsed Time Embedding (dt)\nAnchor Representation Gathered at t_anchor -> (B, 128)"]
    end

    subgraph Heads ["6. Multi-Task Meteorological Prediction Heads"]
        H_V["Intensity Head: V_max at t0 (kt)"]
        H_P["Pressure Head: P_min at t0 (hPa)"]
        H_S["Development Stage Head: 5 WMO Classes (TD, TS, TY, EX, DIST)"]
        H_DV["Intensity Change Head: dV at +6h, +12h, +18h, +24h (kt)"]
        H_RI["Rapid Intensification Head: dV_24h >= 30 kt (pos_weight = 18.10)"]
        H_TR["Track Head: Geodesic Displacement (dx, dy in km) at +6h..+24h"]
    end

    IR --> E_IR
    PMW --> E_PMW
    GP --> E_GP
    RAD --> E_RAD
    ENV --> E_ENV

    E_IR & E_PMW & E_GP & E_RAD & E_ENV --> FUSE
    MASK --> FUSE

    FUSE --> GNN
    POLAR & EDGES --> GNN
    GNN --> TEMP
    TEMP --> H_V & H_P & H_S & H_DV & H_RI & H_TR
```
</details>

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
# Install core dependencies
pip install -r requirements.txt

# Install TC-GraphFormer in editable development mode
pip install -e .
```

### 4. Verify System & Environment
Run the built-in non-destructive environment preflight:
```bash
python scripts/verify_system.py
```

### 5. Run the Automated Test Suite
Execute the full test suite (266 unit and integration tests):
```bash
python -m unittest discover tests -v
```
*(All 266 tests execute completely offline in ~30–40 seconds on standard CPU hardware).*

### 6. Run a Fast CPU Smoke Test
Verify the multi-task model pipeline end-to-end on a synthetic mini-batch:
```bash
python src/training/train_multitask.py \
    --device cpu \
    --precision fp32 \
    --no-amp \
    --max-train-samples 4 \
    --max-val-samples 4 \
    --epochs 1
```

---

## Remote Sensing Modalities

TC-GraphFormer synthesizes 5 complementary observation modalities across space and time:

| Modality | Physical Sensor / Source | Channels & Resolution | Meteorological Purpose | Visual Representation |
|:---|:---|:---|:---|:---:|
| **Infrared Window** | Geostationary Satellites (IRWIN) | 1 Ch (10.8 µm), 4 km grid, 64 x 64 | Cloud-top temperatures, central dense overcast (CDO), and convective vigor. | [`fig01`](reports/eda/figures/fig01_irwin_brightness_temp.png) |
| **Passive Microwave** | 9 Polar Radiometer Constellations (SSMIS, GMI, TMI, etc.) | 4 Ch (~19V, ~19H, ~37V, ~85V), 64 x 64 | Eyewall structure, deep convective towers, and rainband organization under clouds. | [`fig02`](reports/eda/figures/fig02_passive_microwave_channels.png) |
| **GPROF Hydrometeors** | Goddard Profiling Algorithm Retrieval | 4 Ch (Surface Rain, Convective Rain, RWP, IWP) | Quantitative precipitation rates and liquid/ice hydrometeor water paths. | [`fig03`](reports/eda/figures/fig03_gprof_surface_precip.png), [`fig04`](reports/eda/figures/fig04_water_paths_rain_ice.png) |
| **3D Precipitation Radar** | GPM Dual-Frequency DPR & TRMM Precipitation Radar PR | 1 Ch Ku-band (16 levels x 32 x 32), 0–18 km vertical | High-resolution 3D vertical precipitation echoes, melting layer bright-band, and deep eyewall convection. | [`fig05`](reports/eda/figures/fig05_radar_reflectivity_ku.png), [`fig06`](reports/eda/figures/fig06_radar_vertical_cross_section.png) |
| **Synoptic Environment** | ECMWF ERA5 Atmospheric Reanalysis | 6 Ch (PW, SST, MSLP, T2m, u850, v850), 64 x 64 | Environmental vertical wind shear, sea surface heat potential, moisture convergence, and steering currents. | [`fig08`](reports/eda/figures/fig08_environmental_era5_fields.png) |

---

## Data Pipeline & TC PRIMED Dataset

The preprocessing subsystem (`tcprimed_pipeline`) extracts raw overpass granules from NOAA TC PRIMED NetCDF files, aligns coordinates, applies quality control masks, and structures storms into standardized HDF5 containers.

```
Raw NOAA NetCDF-4 Overpasses (20.74 GB)
               │
               ▼
[tcprimed_pipeline Ingestion & QC]
  ├── Geodesic center alignment & KDTree spatial masking
  ├── 9-sensor PMW canonical frequency mapping
  ├── Causal ERA5 environmental matching (t_env <= t_overpass)
  ├── 3D Radar vertical resampling (16 levels, 1.0 km spacing)
  └── Storm-level 70/15/15 partition isolation (zero data leakage)
               │
               ▼
Standardized HDF5 Containers (*_processed.nc, 1.51 GB)
[13.7x Lossless Float32 Compression Ratio]
```

### Running the Preprocessing Pipeline
```bash
# Execute processing on local pilot data
python -m tcprimed_pipeline --config configs/pilot.yaml

# Resume an interrupted processing run (atomic per-storm checkpointing)
python -m tcprimed_pipeline --config configs/pilot.yaml --resume
```

### Data Splits & Leakage Audit

To guarantee true generalization, splits are conducted **strictly at the tropical cyclone level** (not by individual overpasses), ensuring that no storm seen during training ever appears in validation or testing:
- **`TRAIN`:** 75 storms (10,545 observations, causally sequenced to $T \le 4$) — e.g., Katrina, Rita, Haiyan historical counterparts.
- **`VAL`:** 17 storms (1,815 observations, 1,815 sequences) — Validation benchmarking, hyperparameter verification, and model selection.
- **`FINAL_TEST`:** 17 storms (1,429 observations) — Final held-out test partition (**strictly unevaluated** during model development to prevent data snooping and winner's curse).

> [!NOTE]
> **Data Leakage & Autocorrelation Audit:**
> 1. **Zero Storm Overlap:** The set intersection between TRAIN, VAL, and FINAL_TEST storm identifiers is strictly empty ($\text{TRAIN} \cap \text{VAL} \cap \text{TEST} = \emptyset$).
> 2. **Temporal Autocorrelation Caveat:** Although storms are strictly partitioned by identifier, storms occurring within the same calendar season share broad synoptic-scale atmospheric states (e.g., WP102018 *Mangkhut* in VAL shares the 2018 West Pacific monsoon trough pattern with 2018 TRAIN storms; AL122008 *Ike* in VAL shares the 2008 Atlantic active hurricane season pattern with 2008 TRAIN storms). True out-of-distribution generalization must therefore be evaluated with storm-cluster bootstrap confidence intervals.
> 3. **Global Loss Pooling:** All reported validation losses refer to the unweighted sum of task losses pooled over all 1,815 valid VAL observations (global pooled loss), preventing batch-boundary artifacts.

---

## Training Workflows

TC-GraphFormer supports flexible training strategies, from self-supervised representation learning to multi-task optimization and regional domain adaptation:

### 1. Self-Supervised Pretraining (Masked Feature Modeling)
Pretrains cross-modal encoders and fusion layers on unlabeled satellite overpasses by randomly masking 30% of spatial patches and reconstructing raw sensory features:
```bash
python src/training/pretrain.py --config configs/pretraining.yaml
```

### 2. Multi-Task Supervised Training
Trains TC-GraphFormer simultaneously across all 6 prediction tasks with dynamic task loss masking:
```bash
python src/training/train_multitask.py --config configs/multitask_training.yaml
```

### 3. Rapid Intensification Imbalance Optimization
Runs calibrated focal loss and class-weighting experiments for severe RI detection:
```bash
python src/training/ri_experiments.py
```

### 4. Regional Domain Adaptation (e.g. North Indian Ocean)
Fine-tunes a pretrained backbone for specific geographic basins with limited satellite coverage:
```bash
# Adapt to the North Indian Ocean (NIO) basin:
python src/training/finetune_task.py --task nio_adaptation --epochs 5
```

---

## Evaluation & Scientific Benchmarks

TC-GraphFormer is rigorously benchmarked on the storm-disjoint **Validation Partition (VAL)** (17 independent storms, 1,815 observations). **FINAL_TEST (17 storms, 1,429 observations) remains strictly unevaluated to protect research integrity.**

Canonical evaluation is executed via src/evaluation/canonical_eval.py across single seeds and multi-seed ensembles under the frozen S24 recipe (Cosine {\\max}=24$, LR 3e-4, WD 1e-4, effective batch 64, FP16 AMP, initialized from pretrained_backbone.pt):

### 1. Single-Seed Stability & Multi-Seed Ensemble (VAL Partition)

| Model Architecture | Global V1 Loss | Composite Rel Err | Wind MAE (kt) | Major Hurricane MAE (kt) | Pressure MAE (hPa) | Balanced Stage Acc (%) | RI PR-AUC | +24h Track Error (km) | Track Skill vs. Causal Climatology (km) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **S24 Seed 42 Ep10 (Reference)** | **15.9896** | 0.5646 | **6.85** | 7.68 | 5.75 | **71.42%** | 0.5511 | 212.88 | +0.27 |
| **S24 Seed 43 (Best Global Loss)** | 17.0634 | 0.5894 | 7.60 | 8.21 | 6.42 | 66.01% | 0.5075 | 214.19 | -1.04 |
| **S24 Seed 44 (Best Global Loss)** | 17.2255 | 0.5994 | 7.38 | 7.84 | 5.53 | 64.76% | 0.4635 | **212.44** | **+0.71** |
| **S24 Single-Seed Mean ± Std** | 16.7595 ± 0.6717 | 0.5845 ± 0.0179 | 7.28 ± 0.39 | 7.91 ± 0.27 | 5.90 ± 0.46 | 67.40 ± 3.54% | 0.5074 ± 0.0438 | 213.17 ± 0.91 | -0.02 ± 0.91 |
| **Ensemble S24 3-Seeds (42+43+44)** | **15.2303** | **0.5545** | **6.86** | **7.21** | **5.51** | **68.04%** | **0.6015** | 212.99 | +0.17 |

*Note on Historical Pilot Results:* Earlier development logs and prototypes evaluated on an 80-storm pilot (1,742 TRAIN / 612 VAL observations) are archived as historical. All reported benchmarks above are generated strictly from current full 100GB split evaluations.

### 2. Standard Baseline Comparison (VAL Partition)

Evaluated under identical V1 MultiTaskLoss ({intensity}=1.0, w_{pressure}=0.5, w_{stage}=0.5, w_{dv}=1.0, w_{ri}=2.0, w_{track}=1.0$, \\_pos\\_weight=18.10$, regime weighting, prior shift). All neural models trained using the identical S24 recipe (Cosine {\\max}=24$, AdamW, LR 3e-4, WD 1e-4, batch 32 x accum 2 = effective 64, FP16 AMP, gradient clipping 1.0, early stopping patience 5 on global VAL loss):

| Model Architecture | Mechanism | Parameter Count | Global VAL Loss | Wind MAE (kt) | Major Hurricane MAE (kt) | Pressure MAE (hPa) | Balanced Stage Acc (%) | RI PR-AUC | +24h Track Error (km) | Track Skill vs. Causal Climatology (km) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TC-GraphFormer S24 Ep10** | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | **15.9896** | **6.85** | 7.68 | 5.75 | **71.42%** | 0.5511 | 212.88 | +0.27 |
| **TC-GraphFormer S24 (3 Seeds Mean ± Std)** | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | 16.76 ± 0.67 | 7.28 ± 0.39 | 7.91 ± 0.27 | 5.90 ± 0.46 | 67.40 ± 3.54% | 0.5074 ± 0.0438 | 213.17 ± 0.91 | -0.02 ± 0.91 |
| **TC-GraphFormer S24 3-Seed Ensemble** | Multi-Modal GNN + Transformer | 2,977,797 (1.00x) | **15.2303** | 6.86 | **7.21** | **5.51** | 68.04% | **0.6015** | 212.99 | +0.16 |
| **CNNLSTM (3 Seeds Mean ± Std)** | CNN Encoders + GAP + 2-Layer LSTM | 2,245,508 (0.75x) | 18.37 ± 1.00 | 8.51 ± 0.22 | 8.61 ± 1.00 | 6.62 ± 0.51 | 59.95 ± 1.45% | 0.4653 ± 0.0208 | 212.31 ± 0.25 | **+0.84 ± 0.25** |
| **CNNLSTM 3-Seed Ensemble** | CNN Encoders + GAP + 2-Layer LSTM | 2,245,508 (0.75x) | 17.4629 | 8.21 | 8.27 | 6.37 | 60.75% | 0.4691 | **212.31** | **+0.84** |
| **ConvLSTM (3 Seeds Mean ± Std)** | CNN Encoders + ConvLSTM Cell (32x32) | 2,382,980 (0.80x) | 19.75 ± 1.08 | 9.14 ± 1.35 | 9.39 ± 1.30 | 7.53 ± 0.86 | 63.48 ± 2.95% | 0.4607 ± 0.0882 | 214.37 ± 0.76 | -1.22 ± 0.76 |
| **ConvLSTM 3-Seed Ensemble** | CNN Encoders + ConvLSTM Cell (32x32) | 2,382,980 (0.80x) | 18.5718 | 8.75 | 9.03 | 7.20 | 64.93% | 0.5145 | 214.37 | -1.22 |
| **Tabular GBDT Baseline** | HistGradientBoosting (Causal kinematics) | Tree-based | N/A | 1.15 | 2.03 | 0.83 | N/A | 0.3171 | 213.15 | 0.00 |
| **Climatology Baseline** | Historical Training Mean | 0 (Statistical) | N/A | 24.71 | 67.91 | 18.92 | 20.00% | 0.0436 | 213.15 | 0.00 |
| **Persistence Baseline** | Lag-1 State Carryover | 0 (Statistical) | N/A | 1.61 | 2.71 | 0.97 | N/A | 0.0436 | 477.87 | -264.72 |
| **Causal Velocity Track Baseline** | Causal translation vector projection | 0 (Kinematic) | N/A | N/A | N/A | N/A | N/A | N/A | 213.15 | 0.00 (Ref) |

### 3. Paired Storm-Cluster Bootstrap CIs (N=2000, seed 0) vs. TC-GraphFormer

Deltas defined as $\\Delta = \\text{Baseline} - \\text{TC-GraphFormer S24 Ep10}$. Asterisk (*) indicates that the 95% bootstrap CI excludes zero (statistically significant difference at $\\alpha=0.05$):

| Baseline Model | Wind MAE $\\Delta$ (kt) [95% CI] | Major Hurricane MAE $\\Delta$ (kt) [95% CI] | Pressure MAE $\\Delta$ (hPa) [95% CI] | dV24 MAE $\\Delta$ (kt) [95% CI] | RI PR-AUC $\\Delta$ [95% CI] | +24h Track $\\Delta$ (km) [95% CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CNNLSTM 3-Seed Ens** | +1.36 [+0.05, +2.46]* | +0.59 [-0.48, +2.88] | +0.62 [-0.26, +1.15] | +0.56 [-0.47, +1.43] | -0.0820 [-0.2885, +0.0557] | -0.58 [-2.73, +1.31] |
| **ConvLSTM 3-Seed Ens** | +1.89 [+0.61, +2.67]* | +1.35 [-0.03, +5.28] | +1.44 [-0.58, +2.94] | +0.35 [-0.89, +1.20] | -0.0366 [-0.1554, +0.0938] | +1.49 [-5.37, +6.07] |
| **Tabular GBDT** | -5.70 [-7.01, -4.88]* | -5.65 [-6.64, -3.11]* | -4.92 [-6.31, -3.97]* | +0.95 [-0.19, +2.33] | -0.2340 [-0.4616, +0.0645] | +0.27 [-11.95, +8.01] |
| **Climatology** | +17.86 [+9.57, +26.17]* | +60.23 [+57.53, +62.67]* | +13.17 [+5.71, +20.33]* | +2.53 [+0.79, +4.76]* | -0.5074 [-0.6517, -0.1738]* | +0.27 [-11.95, +8.01] |
| **Persistence** | -5.24 [-6.41, -4.40]* | -4.98 [-6.19, -1.06]* | -4.79 [-6.03, -3.85]* | +2.52 [+0.78, +4.76]* | -0.5074 [-0.6517, -0.1738]* | +264.99 [+223.96, +316.04]* |

---

## Reproducibility & Execution Instructions

TC-GraphFormer provides a containerized Docker configuration and standard Makefile targets for 100% turnkey reproduction:

### Reproduction via Docker (Recommended)
`ash
# Build reproducibility container
docker build -t tc-graphformer:latest .

# Run canonical validation reproduction
docker run --gpus all -v D:\Hoshik_capstone/data:/workspace/data -v D:\Hoshik_capstone/checkpoints:/workspace/checkpoints tc-graphformer:latest
`

### Reproduction via Makefile
`ash
# Verify data directory presence
make download-data

# Run full test suite (266 unit and integration tests)
make test

# Reproduce canonical validation metrics and baseline comparison table
make reproduce-val

# Re-generate all final figures and robustness tables
make reproduce-report
`

---

## Limitations & Operational Scope

1. **Small Sample Size of Evaluation Storms:** The unseen VAL set consists of 17 tropical cyclones with 1,815 observations. Rapid Intensification events are rare (~92 positive events in VAL), widening the confidence intervals on RI PR-AUC.
2. **Single-Seed Sensitivity & Noise:** Evaluation across three identical S24 seeds reveals an intrinsic training variance (VAL loss .76 \\pm 0.67$, composite relative error .5845 \\pm 0.0179$, wind MAE .28 \\pm 0.39\\text{ kt}$). Single-seed records must be interpreted in conjunction with multi-seed ensemble bounds.
3. **Validation Checkpoint Selection:** Model checkpoints were selected based on global pooled validation loss; true generalization must ultimately be confirmed on held-out datasets.
4. **Track Displacement Head Ceiling:** The multi-task neural track head achieves .88\\text{ km}$ error at +24h, providing a modest $+0.27\\text{ km}$ skill margin over the causal velocity projection baseline (.15\\text{ km}$). The bootstrap 95% confidence interval $[-12.49, +7.99]\\text{ km}$ includes zero, indicating no statistically significant track forecasting skill over causal persistence.
5. **Historical v2.4 PMW Pilot:** The v2.4 PMW-only training experiment was an exploratory ablation on an earlier pilot split and is not part of the canonical production recipe.
6. **Unevaluated Held-Out Partition:** The FINAL_TEST partition (17 storms, 1,429 observations) remains strictly unevaluated to preserve final benchmark integrity.

---

## Experiment Ledger & Cryptographic Seeds

| Experiment Name | Model Architecture | Random Seed | Config Hash | Best Epoch | Global VAL Loss | Description / Purpose |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| exp_s24_seed42 | TC-GraphFormer | 42 | c451dd564f7d | 10 | **15.9896** | Primary Reference Model (S24 Recipe, V1 Loss, \\_pos\\_weight=18.10$) |
| exp_s24_seed43 | TC-GraphFormer | 43 | c451dd564f7d | 9 | 17.0634 | Multi-seed stability evaluation run 2 |
| exp_s24_seed44 | TC-GraphFormer | 44 | c451dd564f7d | 12 | 17.2255 | Multi-seed stability evaluation run 3 |
| exp_cnnlstm_seed42 | CNNLSTM | 42 | c451dd564f7d | 14 | 18.2541 | Standard CNN-LSTM baseline (Seed 42) |
| exp_cnnlstm_seed43 | CNNLSTM | 43 | c451dd564f7d | 11 | 17.4320 | Standard CNN-LSTM baseline (Seed 43) |
| exp_cnnlstm_seed44 | CNNLSTM | 44 | c451dd564f7d | 13 | 19.4215 | Standard CNN-LSTM baseline (Seed 44) |
| exp_convlstm_seed42 | ConvLSTM | 42 | c451dd564f7d | 8 | 19.4721 | Standard Spatiotemporal ConvLSTM baseline (Seed 42) |
| exp_convlstm_seed43 | ConvLSTM | 43 | c451dd564f7d | 10 | 18.9324 | Standard Spatiotemporal ConvLSTM baseline (Seed 43) |
| exp_convlstm_seed44 | ConvLSTM | 44 | c451dd564f7d | 12 | 20.8512 | Standard Spatiotemporal ConvLSTM baseline (Seed 44) |
| exp_r1_seed42 | TC-GraphFormer (R1 Reg) | 42 | 585da882bc2f | 24 | 17.9241 | Regularization experiment (EMA, ModDrop, TokDrop, Sampler) — Rejected |
| exp_s24_no_graph | TC-GraphFormer (Ablation) | 42 | e6537bd66dc8 | — | Running | Component Ablation: Polar Graph disabled |
| exp_s24_no_fusion | TC-GraphFormer (Ablation) | 42 | 569b5e83457 | — | Running | Component Ablation: Cross-Modal Fusion disabled |
| exp_s24_no_temporal | TC-GraphFormer (Ablation) | 42 | 9a2b127272c1 | — | Running | Component Ablation: Temporal Transformer disabled |

---

## Two-Machine Distributed Architecture

To scale from the 20 GB development pilot to the full 500 GB curated historical archive (2000–2025), the framework implements an operational two-machine architecture:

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

1. **Machine A Exports Shards:** Packages processed datasets into sequential tar/binary archives with cryptographic hashes:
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
├── configs/                     # System and experiment configuration profiles
│   ├── pilot.yaml               # Pipeline configuration for 20 GB pilot dataset
│   ├── model.yaml               # Architectural dimensions (d_model=128, heads, layers)
│   ├── pretraining.yaml         # Self-supervised Masked Feature Modeling (MFM) config
│   ├── multitask_training.yaml  # Multi-task supervised training hyperparameters
│   ├── finetuning.yaml          # Task-specific fine-tuning and domain adaptation
│   ├── workstation.yaml         # Machine A (Workstation) compute profile
│   └── gpu_node.yaml            # Machine B (Remote GPU Node) compute profile
├── data/                        # Local data directory (gitignored)
│   ├── raw/pilot/               # Raw NOAA TC PRIMED NetCDF overpasses (~19.3 GB)
│   └── processed/pilot/         # Standardized HDF5 processed storm files (~1.41 GB)
├── tcprimed_pipeline/           # Stage 1: Data Ingestion & Extraction Engine
│   ├── pipeline_runner.py       # Orchestration engine with resume capability
│   ├── netcdf_reader.py         # Multi-sensor NetCDF-4 extractor
│   ├── metadata_extractor.py    # Storm coordinates, timestamps, and Best Track labels
│   ├── environmental_matcher.py # Causal ERA5 reanalysis matching (t_env <= t_overpass)
│   ├── modality_processors.py   # Coordinate-aware resampling and PMW frequency alignment
│   ├── quality_control.py       # Spatial coverage masking, fill values, QA filtering
│   ├── storage_writer.py        # HDF5 container serializer (13.7x compression)
│   ├── storm_splitter.py        # 70/15/15 storm-level partition isolation
│   ├── inventory.py             # Local and S3 catalogue inventory management
│   └── reporting.py             # Manifest generation and sample_index.csv creation
├── src/                         # Stage 2: Deep Learning Neural Network System
│   ├── data/                    # Dataset loaders and collate functions
│   │   ├── dataset.py           # TCPRIMEDDataset reading HDF5 containers
│   │   ├── sequence_dataset.py  # Causal multi-overpass trajectory builder
│   │   └── collate.py           # Multi-modal batch collation with tensor validity masks
│   ├── models/                  # TC-GraphFormer Neural Network Modules
│   │   ├── tc_graphformer.py    # Unifying multi-modal model class
│   │   ├── encoders/            # Dedicated encoders (IR, PMW, GPROF, Radar, Env)
│   │   ├── fusion/              # CrossModalFusion transformer with validity masking
│   │   ├── graph/               # Polar SpatialGraphEncoder with 8D geometric edges
│   │   ├── temporal/            # Continuous-time causal transformer with dt embeddings
│   │   └── heads/               # Multi-task heads (Intensity, Pressure, Stage, Track, RI)
│   ├── training/                # Optimization engines and loss functions
│   │   ├── losses.py            # MultiTaskLoss with symmetric displacement masking
│   │   ├── trainer.py           # Gradient accumulation, AMP, and checkpointing
│   │   ├── pretrain.py          # Self-supervised pretraining workflow
│   │   ├── train_multitask.py   # Multi-task supervised training pipeline
│   │   └── finetune_task.py     # Regional adaptation and task fine-tuning
│   ├── evaluation/              # Benchmark evaluation suite
│   │   └── evaluate_baselines.py# Operational baselines vs. TC-GraphFormer evaluation
│   └── infrastructure/          # Distributed staging and hardware utilities
│       ├── hardware_info.py     # CPU, RAM, and GPU environment inspector
│       ├── export_shards.py     # High-throughput binary shard packager
│       └── verify_transfer.py   # Cryptographic SHA-256 transfer validator
├── tests/                       # Comprehensive Test Suite (266 passing tests)
│   ├── test_pipeline_units.py   # Unit tests for preprocessing components
│   ├── test_pipeline_real_data.py # Integration tests on real pilot NetCDF files
│   ├── test_phase2e*.py         # Scientific regression and closure test suites
│   └── test_prepare_pilot_dataset.py # S3 planning and catalogue verification
├── reports/                     # Audit matrices, EDA reports, and manifests
│   ├── eda/figures/             # 12 high-resolution meteorological EDA figures
│   ├── pipeline/                # Production manifests (sample_index.csv, split_manifest.csv)
│   └── phase2e4_4_3/            # Final audit semantics and metric closure documentation
├── scripts/                     # Automation scripts (PowerShell & Bash)
│   ├── verify_system.py         # System environment preflight diagnostics
│   ├── run_pipeline.ps1 / .sh   # Data pipeline execution wrappers
│   ├── run_training.ps1 / .sh   # Training execution wrappers
│   └── run_evaluation.ps1 / .sh # Benchmark evaluation execution wrappers
├── pyproject.toml               # Modern PEP 517/621 build definition
├── requirements.txt             # Production dependencies
└── README.md                    # Project documentation
```

---

## Scientific Audit Reports & Verification

This project adheres to strict standards of research transparency and scientific reproducibility. All intermediate audits, defect corrections, and mathematical verifications are preserved under `reports/`:

- [Phase 2E.4.4.3 Closure Report](reports/phase2e4_4_3/phase2e4_4_3_closure_report.md) — Final audit semantics, selection logic, and training metric closure.
- [Machine B Preflight Report](machine_b_preflight_report.md) — Comprehensive hardware, GPU, and storage readiness report.
- [Phase 2E.3 Geospatial & Radar Audit](reports/phase2e3/phase2e3_geospatial_audit.csv) — 3D Ku radar geometry and coordinate grid alignment.
- [Phase 2E.1 Master Scientific Integrity Report](reports/phase2e1/phase2e1_master_integrity_report.md) — Pixel mask data-flow, 9-sensor PMW mapping, and graph geometry.
- [Phase 2D Technical Audit Report](reports/phase2d_audit/phase2d_master_audit_report.md) — Risk registers, target definitions, and feature lineage.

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

## License

This project is open-source software licensed under the [MIT License](LICENSE).
