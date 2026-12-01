# TC-GraphFormer — Data Attribution, Licensing & Redistribution Audit

**Audit Date:** 2026-12-01  
**Branch:** `feat/public-forecast-webapp` (PR #3)  
**Software License:** MIT License ([`LICENSE`](../LICENSE))

This document records the licensing, provenance, and redistribution review for every third-party scientific dataset, derived visual asset, map basemap service, and software dependency used by **TC-GraphFormer**.

---

## 1. Third-Party Scientific Data & Derived Visual Asset Audit

| Source / Asset | Origin & Steward | Redistributed in This Repo? | License / Policy | Required Attribution & Compliance Status |
| :--- | :--- | :--- | :--- | :--- |
| **NOAA TC PRIMED v01r01-final** | NOAA NCEI & CSU CIRA (`s3://noaa-nesdis-tcprimed-pds/`) | **Derived only** (zero raw `.nc` files; 17 VAL storm track JSONs, 1,815 archived model forecast JSONs, 25 resampled input-only `.npz` fixtures, 88 diagnostic PNGs) | U.S. Government / NOAA NCEI Open Data (public research access) | **Compliant.** Cited in `README.md`, `MODEL_CARD.md`, and website footer (Rozoff et al., 2021). |
| **IBTrACS Best Track** | NOAA NCEI / WMO | **Derived only** (storm names, IDs, coordinates, $V_{\max}$, $P_{\min}$, WMO stage across 17 VAL storms) | Public domain / Open scientific data | **Compliant.** Attributed as IBTrACS / NOAA NCEI across catalog and reports. |
| **ECMWF ERA5 Reanalysis** | ECMWF / Copernicus Climate Change Service (C3S), bundled within TC PRIMED | **Derived only** (6-channel resampled tensors in 25 VAL `.npz` fixtures + 20 calibrated `era5.png` synoptic plots) | License to Use Copernicus Products (free, worldwide, royalty-free with mandatory attribution & disclaimer) | **Compliant.** Mandatory Copernicus/ECMWF non-endorsement notice included in `README.md` and below. |
| **NASA / JAXA TRMM & GPM** (TMI, PR, GMI, DPR, GPROF) | NASA GSFC & JAXA, bundled within TC PRIMED | **Derived only** (resampled tensors in 25 `.npz` fixtures + calibrated `pmw.png`, `gprof.png`, `radar.png` plots) | NASA Earthdata Open Data Policy | **Compliant.** Attributed in `README.md`, `MODEL_CARD.md`, and website footer. |
| **Merged Geostationary IR (`IRWIN`)** | NOAA / EUMETSAT / JMA via TC PRIMED | **Derived only** (resampled tensors in 25 `.npz` fixtures + 20 calibrated `irwin.png` plots) | Public scientific research distribution via NOAA TC PRIMED | **Compliant.** Attributed with exact NetCDF variable provenance (`infrared/IRWIN`) on `/sensors/`. |
| **OpenFreeMap / OpenMapTiles / OpenStreetMap** | OpenFreeMap (`https://tiles.openfreemap.org/styles/dark`), OpenStreetMap contributors | **Not redistributed** (loaded dynamically client-side in MapLibre GL JS; zero tiles committed to Git) | OpenFreeMap (free keyless access), OpenStreetMap ODbL, OpenMapTiles CC-BY/BSD | **Compliant.** MapLibre GL attribution control remains visible on `/storms/` and `/forecast/` maps (`MapLibre | OpenFreeMap © OpenMapTiles Data from OpenStreetMap`). |

### Mandatory Copernicus / ECMWF Attribution Notice
> *Derived environmental fields contain modified Copernicus Climate Change Service (ECMWF ERA5) information distributed via NOAA TC PRIMED. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains.*

---

## 2. Explicit Scientific & Redistribution Boundaries

1. **No Raw Archive Redistribution:** Zero raw NOAA TC PRIMED NetCDF-4 containers (`.nc`) or the 100 GB archive are stored or redistributed in Git.
2. **No `FINAL_TEST` Sample Redistribution:** All 17 published storms, 1,815 forecast records, 88 sensor PNGs, and 25 compute fixtures come strictly from the **Validation (`VAL`)** partition. Zero `FINAL_TEST` sample inputs or storm fixtures are included.
3. **No Synthetic or Unattributed Satellite Imagery:** All 88 sensor PNGs under `web/public/data/v1/sensor_cases/` are rendered programmatically from calibrated physical NetCDF-4 fields (`K`, `mm/hr`, `dBZ`, `kg/m²`, `hPa`) with explicit provenance strings in `web/public/data/v1/sensor_cases/index.json`. Missing swaths and unobserved Ku-band radar passes are marked explicitly (`Not observed`).
4. **Heuristic Explainability Provenance:** Legacy PNGs under `reports/final/figures/explainability/` are flagged `HEURISTIC_PROXY_NOT_REAL_ATTENTION` in `explainability_catalog.json` and excluded from scientific claims and public website routes.
5. **Non-Operational Disclaimer:** All public routes, the repository `README.md`, `MODEL_CARD.md`, and `portable-demo/README.md` carry explicit notices that TC-GraphFormer is a retrospective academic research tool and **not** an operational weather warning system.

---

## 3. Core Open-Source Software License Compatibility

All primary runtime dependencies are permissive open-source licenses compatible with this repository's MIT License:

- **Frontend (`web/`):** `next` (MIT), `react` / `react-dom` (MIT), `maplibre-gl` (BSD-3-Clause), `@gradio/client` (Apache-2.0), `lucide-react` (ISC), `tailwindcss` (MIT), `clsx` (MIT), `tailwind-merge` (MIT).
- **Inference & Research (`services/inference/`, `src/`):** `torch` (BSD-3-Clause), `safetensors` (Apache-2.0), `numpy` (BSD-3-Clause), `fastapi` (MIT), `uvicorn` (BSD-3-Clause), `pydantic` (MIT), `pandas` (BSD-3-Clause), `scikit-learn` (BSD-3-Clause), `matplotlib` (PSF-compatible).

