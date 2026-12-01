# TC-GraphFormer — Portable Windows Demonstration

This self-contained folder runs the **TC-GraphFormer** historical tropical cyclone visualization workbench and optional local CPU PyTorch inference service on Windows without requiring the 100 GB TC-PRIMED archive, training checkpoints, or Node.js.

## What Is Included

- `site/` — Pre-built static Next.js application covering all 6 routes, **17 historical validation storms**, **1,815 archived forecast records**, and **88 calibrated physical sensor PNGs**.
- `model/` — Frozen primary validation checkpoint `S24_Ep10` in Safetensors format (`model.safetensors`, 11.73 MB, SHA-256 verified at startup) plus configuration and model card.
- `fixtures/` — **25 strictly input-only `.npz` tensor fixtures** spanning all 17 storms (no future ground-truth targets bundled).
- `backend/` — Standalone inference engine (`src/models/` + FastAPI server + zero-dependency Python static file server).
- `Setup-Demo.ps1`, `Start-Demo.ps1`, `Stop-Demo.ps1` — Path-independent PowerShell scripts resolving strictly relative to `$PSScriptRoot`.

## Prerequisites (Target Windows Laptop)

- **Windows 10 / 11** with PowerShell 5.1+
- **Python 3.9 – 3.12** on `PATH` (or via Windows `py` launcher)
- **Internet connection** for:
  1. Initial one-time `Setup-Demo.ps1` wheel download (CPU-only PyTorch + FastAPI, ~250 MB)
  2. External **OpenFreeMap** vector basemap tiles (`https://tiles.openfreemap.org/styles/dark`) rendered inside MapLibre GL

> **Offline / Replay-Only Note:** All 17 storm tracks, 1,815 archived forecasts, 88 calibrated sensor PNGs, research tables, and local PyTorch forward passes run **100% locally**. Without internet access, interactive map trajectories and markers still render, but background vector map tiles from OpenFreeMap will not load.

## Quickstart

Open PowerShell inside this folder:

```powershell
# Option A: Full Demo (Website + Live Local CPU PyTorch Compute on 25 fixtures)
powershell -ExecutionPolicy Bypass -File .\Setup-Demo.ps1
powershell -ExecutionPolicy Bypass -File .\Start-Demo.ps1

# Option B: Immediate Replay-Only Mode (zero pip installs required)
powershell -ExecutionPolicy Bypass -File .\Start-Demo.ps1 -ReplayOnly
```

Open `http://127.0.0.1:3000/` in Microsoft Edge or Chrome (launched automatically unless `-NoBrowser` is passed).

To stop all local servers cleanly:

```powershell
powershell -ExecutionPolicy Bypass -File .\Stop-Demo.ps1
```

## Scientific Evaluation Notice

This demonstration is strictly a **retrospective historical research tool** evaluated on archived NOAA TC-PRIMED satellite overpasses. It is **not** an operational weather warning system. For active cyclones, consult NOAA NHC, JTWC, or JMA.
