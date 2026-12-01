# TC-GraphFormer Phase 4D — Complete Cyclone Experience & Local Website Evaluation

**Evaluated Workspace:** `D:\Hoshik_capstone`  
**Git Branch:** `feat/public-forecast-webapp` (baseline before Phase 4D: `1fbb4b6`)  
**Deployment Status:** **LOCAL EVALUATION COMPLETE — PUBLIC DEPLOYMENT PAUSED BY USER DECISION** (no GitHub push, no Cloudflare Pages deploy, no Hugging Face deploy, no branch merges, no paid services).

---

## 1. Executive Summary & Feature Completeness Audit

Phase 4D audited the live rendered application across desktop (`1440×900`) and mobile (`390×844`) viewports (documented in `reports/web_ux/FEATURE_AUDIT.md`) and resolved every major gap identified between the initial 24-hour forecast prototype (`1fbb4b6`) and a complete, scientifically faithful cyclone research experience:

| Area | Before Phase 4D (`1fbb4b6`) | After Phase 4D | Status |
| :--- | :--- | :--- | :--- |
| **Home Page (`/`) Metrics** | Stale values (`5.09 hPa`, `10-class`, `8.91 kt`, `109.8 km`); conflated ensemble & single checkpoint | Exact frozen values from `research_metrics.json` (`5.51 / 4.90 hPa`, `5-class`, `68.04% / 57.23%`, `9.63 / 10.16 kt`, `212.99 / 186.76 km`); explicit 3-Seed Ensemble vs `S24_Ep10` serving distinction | **Complete & Verified** |
| **Storm Lifecycle Explorer (`/storms/`)** | Static slider & single-point Vmax text; no Pmin, no stage, no playback, no lifecycle curves | Full multi-day playback (Play/Pause/Restart/Prev/Next + `0.5×`–`4×`), dynamic animated storm marker, Auto-Follow & Reset Map, dual synchronized $V_{\max}$ & $P_{\min}$ SVG lifecycle charts, observed significant intensity-change windows, 5-modality availability chips, compute-fixture badges | **Complete & Verified** |
| **Storm Explorer $\leftrightarrow$ Forecast Studio Handoff** | One-way header link; no rolling issue-time stepping | Bidirectional URL query sync (`?storm=&sample=`), prominent **"Forecast from This Observation"** CTA, **"Back to Storm Lifecycle"** return link, and rolling **Prev Fix / Next Fix** 24h stepping | **Complete & Verified** |
| **Forecast Studio (`/forecast/`)** | Numeric 4-row table only; discrete step jumps | Interactive **Dynamic Wind Intensity Forecast Chart** (causal past $\le 72\text{h} \to +0\text{h} \to +6/+12/+18/+24\text{h}$ predicted + strictly conditional observed future), smooth `requestAnimationFrame` visual interpolation explicitly labeled *"Visual interpolation between discrete 6h forecast horizons"*, live local PyTorch compute (`~44–91 ms`) + graceful offline fallback | **Complete & Verified** |
| **Satellite & Sensor Explorer (`/sensors/`)** | 5 generic static EDA figures (including non-VAL Hurricane Kate `AL122015`) | **88 genuine calibrated physical PNGs (`6.31 MB`)** exported directly from local processed TC-PRIMED NetCDF-4 containers across **5 curated VAL storms** (`20` overpasses), Single vs **Side-by-Side Comparison**, real swath masks (hatched unobserved pixels), explicit **"RADAR: Not observed"** state when absent, and full-storm **Sensor Availability Matrix** | **Complete & Verified** |
| **Architecture (`/architecture/`)** | Stage 01 listed raw `201×201` input instead of resampled `64×64` / `16×32×32`; narrow schematic framing | Clarified `(B, T, C_m, 64, 64) [Radar: 16×32×32]` resampled input tensors, exact `2,977,797` unique trainable parameters, and crisp framed schematic card | **Complete & Verified** |
| **Research Benchmarks (`/research/`) & Docs** | Accurate tables, but lacked Ensemble vs Single serving callout; `README.md` & `TC_GraphFormer_Research_Report.md` retained old mislabeled storm names | Added explicit **Ensemble Benchmark vs. Single Serving Checkpoint** callout; aligned all 17 VAL storm display names across `README.md` and `reports/final/TC_GraphFormer_Research_Report.md` without altering any frozen numeric benchmark or rerunning `FINAL_TEST` | **Complete & Verified** |

---

## 2. Changes Made in Phase 4D

### New Components & Exporters
- `web/src/components/StormLifecycleCharts.tsx`: Synchronized interactive SVG time-series plots for observed $V_{\max}$ (kt) and observed $P_{\min}$ (hPa, displaying honest `"Not available"` when missing), clickable to scrub the lifecycle timeline, plus measured significant intensity-change episode cards (**Peak Recorded Intensity**, **Max Intensification (~24h)**, **Max Weakening (~24h)** computed strictly from observed pairs with `18h ≤ Δt ≤ 30h`, never interpolated).
- `web/src/components/ForecastIntensityChart.tsx`: Interactive SVG intensity trajectory connecting causal past observations (`≤ 72h`), issue time (`+0h`), predicted `+6/+12/+18/+24h` winds, active horizon highlight, and strictly conditional revealed observed-future markers.
- `scripts/export_case_sensor_imagery.py`: Calibrated meteorological raster exporter reading physical NetCDF-4 groups (`infrared/IRWIN`, `passive_microwave/*/TB_*`, `GPROF/surfacePrecipitation`, `radar_radiometer/correctedReflectFactor_Ku`, `environmental_synoptic/*`) from `data/processed/tcprimed_100gb/`, generating 88 publication-grade PNGs + `web/public/data/v1/sensor_cases/index.json` (`6,462.0 KB` total).

### Updated Application Routes, Maps & Documentation
- `web/src/components/StormMap.tsx`: Dynamic GeoJSON selected-center marker (`storm-point-selected-halo` + `storm-point-selected-core`), `autoFollow` camera prop, `resetSignal` camera reset prop, clean MapLibre event listener teardown.
- `web/src/app/storms/page.tsx`: `<Suspense>` URL parameter sync (`?storm=&sample=`), deterministic lifecycle playback engine (`Play`/`Pause`/`Restart`/`Prev`/`Next`, `0.5×`/`1×`/`2×`/`4×` speeds with `clearInterval` cleanup), Auto-Follow + Reset Map toolbar, 6-card observation telemetry strip (UTC, $V_{\max}$, $P_{\min}$, `stage_raw`, geodetic coords, 5-modality availability chips), Compute Fixture badge, **"Forecast from This Observation"** CTA, and **"Sensor Swaths"** link.
- `web/src/components/ForecastMap.tsx`: Antimeridian-safe continuous `animatedHour` visual marker interpolation updated via `setData`.
- `web/src/app/forecast/page.tsx`: Integrated `<ForecastIntensityChart />`, `requestAnimationFrame` visual interpolation loop with explicit caption, rolling **Prev Fix / Next Fix** controls, and **"Back to Storm Lifecycle"** return link.
- `web/src/app/sensors/page.tsx`: Complete case-specific calibrated multi-sensor explorer with storm selector (`5` VAL storms), overpass selector (`20` fixes), Single vs **Side-by-Side Comparison** mode, calibrated colorbar/extent/NetCDF provenance footers, honest `"RADAR: Not observed"` state, and full-storm **Sensor Availability Matrix**.
- `web/src/app/page.tsx`, `web/src/app/architecture/page.tsx`, `web/src/app/research/page.tsx`: Exact frozen benchmark reconciliation, Ensemble vs `S24_Ep10` serving provenance, and accurate tensor shapes.
- `README.md`, `reports/final/TC_GraphFormer_Research_Report.md`: Authoritative IBTrACS/ATCF storm display names aligned consistently with `per_storm_val_s24_ep10.csv` and the web catalog (zero benchmark numbers modified).
- `scripts/run_browser_tests.js`: Expanded Playwright verification suite to 57 desktop & mobile assertions covering all 6 routes, 6 storms, live PyTorch execution, offline fallback, sensor imagery, and visual screenshots.

---

## 3. Screenshots Captured & Visual Quality Assessment

All 11 desktop (`1440×900`) and mobile (`390×844`) screenshots were captured against the compiled static export (`web/out/`) paired with the live local FastAPI inference server (`http://127.0.0.1:8000`) and visually inspected:

| Screenshot | Viewport | Key Verified Content |
| :--- | :--- | :--- |
| `reports/browser/desktop_01_home.png` | Desktop full page | Atmospheric dark hero, exact frozen 6-head metrics, Ensemble vs `S24_Ep10` distinction, non-operational notice |
| `reports/browser/desktop_02_storms.png` | Desktop full page | Hurricane Genevieve (`EP072014`) 367-fix antimeridian-safe lifecycle map, playback bar, dual $V_{\max}$ / $P_{\min}$ SVG curves, Peak `140 kt`, Max 24h RI `+84 kt` |
| `reports/browser/desktop_03_forecast_predicted.png` | Desktop viewport | Forecast Studio on Genevieve compute-ready fixture prior to reveal (observed future strictly hidden) |
| `reports/browser/desktop_03_forecast_computed.png` | Desktop viewport | Live local PyTorch computation (`Computed via PyTorch Model (S24_Ep10, 91.2 ms)`), backend `healthy (http://localhost:8000)` |
| `reports/browser/desktop_03_forecast_revealed.png` | Desktop full page | Post-reveal track overlay (cyan predicted vs amber observed), `+24h` track error (`49 km`), Dynamic Wind Intensity Forecast Chart with Observed Future diamonds |
| `reports/browser/desktop_04_sensors.png` | Desktop full page | Hurricane Mitch (`AL131998`) Side-by-Side calibrated **IRWIN 10.8 µm** (K) vs **TRMM PR Ku-Band Radar** (dBZ, narrow 13.4% swath + hatched unobserved region) and full-storm Sensor Availability Matrix |
| `reports/browser/desktop_05_architecture.png` | Desktop viewport | Framed schematic preview, `2,977,797 Parameters`, Stage 01 `(B, T, C_m, 64, 64)` shape, Stage 04 Polar Spatial Graph details |
| `reports/browser/desktop_06_research.png` | Desktop full page | `FINAL_TEST` one-time protocol banner, Ensemble vs Single serving callout, full benchmark table (`9.09 kt`, `4.90 hPa`), 6 storm-cluster bootstrap CI cards, Honest Limitations box |
| `reports/browser/mobile_01_home.png` | Mobile `390×844` | Clean single-column vertical stacking, legible disclaimer banner, mobile navigation toggle |
| `reports/browser/mobile_02_storms.png` | Mobile `390×844` | Clean storm filter controls, touch-sized storm cards, zero horizontal overflow |
| `reports/browser/mobile_03_forecast.png` | Mobile `390×844` | Clean stacked storm/fix dropdowns, Replay / Compute / Reveal buttons, Back to Storm Lifecycle + Prev/Next Fix controls |

**Visual Quality Notes:**
- Typography, contrast, and spacing across dark slate surfaces (`bg-slate-950` / `bg-slate-900`) are sharp and publication-grade.
- MapLibre + OpenFreeMap Dark vector tiles load cleanly without third-party watermarks and preserve legible coastline context.
- Calibrated sensor plots render at native footprint spacing (`grid_n=76` for PMW, `grid_n=92` for GPROF, native gridded IRWIN/ERA5, column-max Ku Radar) without scanline moiré artifacts, with clear axes, units, storm center crosshairs, 100/200 km range rings, colorbars, and hatched missing-swath masks.

---

## 4. Storm Lifecycle, Forecast Horizon & Sensor Provenance Verification

### Actual Storm Lifecycle Playback Verified (6 Distinct Storms)
1. **Genevieve (`EP072014`, 2014, 367 overpasses, Cat 5, antimeridian crossing):** Verified multi-day lifecycle span (`2014-07-22` to `2014-08-13`), clean `MultiLineString` antimeridian split (`max_lon_jump = 1.30°`), deterministic Play/Pause advancement (`1 / 367` $\to$ `6 / 367`), Auto-Follow ON/OFF, Reset Map, synchronized $V_{\max}$/$P_{\min}$ SVG curves, Peak `140 kt`, Max 24h RI `+84 kt in 29.2h`.
2. **Jo (`SH072000`, 2000, 26 overpasses, Southern Hemisphere antimeridian crossing):** Verified clean `MultiLineString` split (`max_lon_jump = 4.71°`) and Southern Hemisphere coordinate formatting (`°S`).
3. **Mitch (`AL131998`, 1998, 94 overpasses, Cat 5):** Verified in Storm Explorer and as flagship case in Sensor Explorer (24 genuine TRMM PR Ku-band radar fixes).
4. **Laura (`AL122008`, 2008, 128 overpasses), Maria (`WP102018`, 2018, 156 overpasses), Lupit (`WP262003`, 2003, 153 overpasses):** Verified authoritative IBTrACS/ATCF names in Storm Explorer and calibrated sensor case exports.

### Forecast Horizon & Inference Verification
- **Strict Ground-Truth Isolation:** Confirmed observed future tracks, winds, track errors, and RI outcomes remain completely hidden until **Reveal Ground Truth** is clicked.
- **Discrete Horizon + Visual Interpolation:** Verified `+0h`, `+6h`, `+12h`, `+18h`, `+24h` horizon controls, dynamic wind evolution chart, and explicit *"Visual interpolation between discrete 6h forecast horizons"* banner during playback.
- **Rolling 24h Stepping & Bidirectional Navigation:** Verified **Next Fix** advances cleanly to a distinct subsequent overpass and **Back to Storm Lifecycle** restores `?storm=EP072014` cleanly in `/storms/`.
- **Live PyTorch Computation & Parity:** Verified end-to-end live forward pass through local FastAPI (`S24_Ep10`, CPU latency `p50 = 44.45–47.24 ms`, `p95 = 53.00–61.33 ms`, `91.2 ms` browser round-trip) and exact numerical parity across all 25 bundled fixtures (`Vmax MAE diff = 0.0031 kt`, `Pmin MAE diff = 0.0027 hPa`, `RI prob diff = 0.000033`, `Track max diff = 0.0117 km`).
- **Graceful Offline Fallback:** Verified pointing the client at an unreachable endpoint (`127.0.0.1:9999`) displays **"Model Compute Service Unavailable"** without silently substituting archived results as newly computed, while keeping **Replay Historical Forecast** operational.

### Case-Specific Calibrated Sensor Imagery Provenance
- **Source:** Local processed TC-PRIMED NetCDF-4 containers under `data/processed/tcprimed_100gb/`.
- **Exported Bundle:** `88` calibrated PNG files (`6,462.0 KB` / `6.31 MB`) + `index.json` across `5` representative VAL storms (`AL131998` Mitch, `EP072014` Genevieve, `WP102018` Maria, `AL122008` Laura, `WP262003` Lupit; `4` curated overpasses each = `20` overpasses).
- **Honest Missingness:** Every storm includes genuine Ku-band radar overpasses (`TRMM PR` or `GPM DPR`) AND non-radar overpasses that render an explicit **"RADAR: Not observed"** card (never synthesized or filled). Out-of-swath PMW/GPROF/Radar pixels use diagonal hatching.

---

## 5. Automated Verification Results

| Check Suite | Command | Result |
| :--- | :--- | :--- |
| **TypeScript Type Check** | `cd web; npx tsc --noEmit` | **PASS** (0 errors) |
| **ESLint Check** | `cd web; npm run lint` | **PASS** (`✔ No ESLint warnings or errors`) |
| **Next.js Static Production Build** | `cd web; npm run build` | **PASS** (`10/10` static routes; `web/out/`: `1,988` files, `36.52 MB` total, largest file `1.72 MB`) |
| **Playwright E2E Suite (Desktop + Mobile)** | `node scripts/run_browser_tests.js` | **PASS — 57 / 57 assertions**, `0` console errors, `0` page errors, `6` routes, `6` storms, `11` screenshots |
| **Web, Exporter & Inference Parity Tests** | `python -m unittest tests/test_web_data_exporter.py tests/test_web_static_site.py tests/test_inference_service.py` | **PASS — 27 / 27 tests** (`2.312s`), exact parity across all 25 fixtures |
| **Full Python Regression Suite** | `python -m unittest discover -s tests -p "test_*.py"` | **PASS — 322 / 322 tests** (`6` skipped, `0` failures, `73.526s`) |
| **Security, Provenance & Antimeridian Audit** | `python scripts/audit_phase4a.py` | **PASS** (`0` local path leaks, `0` secrets, `0` forbidden claims, `25` input-only HF fixtures with `0` forbidden target keys, `0` bad coords across `1,815` forecasts) |
| **Stale Storm Name Sweep** | Regex check on `README.md` & `TC_GraphFormer_Research_Report.md` | **PASS** (`0` stale mislabeled storm names) |

---

## 6. Known Limitations & Transparent Scientific Boundaries

1. **Compute Fixture Coverage (`25` of `1,815`):** All `1,815` validation overpasses are replayable with verified `S24_Ep10` outputs, while fresh PyTorch forward passes are supported on `25` curated input-only `.npz` tensor fixtures (`~112 MB` total raw tensors for full 1,815 would exceed free-tier static/Space budgets). The UI explicitly labels this boundary and provides one-click jump buttons to compute-ready fixes.
2. **Case-Specific Sensor Imagery Coverage (`5` of `17` VAL Storms):** `88` calibrated PNGs (`6.31 MB`) across `5` multi-basin storms (`Mitch`, `Genevieve`, `Maria`, `Laura`, `Lupit`) were exported to keep the complete static bundle (`36.52 MB`, `1,988` files) comfortably below free-tier hosting caps while still covering Atlantic, Eastern Pacific, and Western Pacific basins with genuine TRMM PR / GPM DPR radar swaths.
3. **Single Serving Checkpoint vs. 3-Seed Ensemble:** Interactive replays and live CPU execution run the single `S24_Ep10` (`Seed 42, Epoch 10`, `2,977,797` unique trainable params) checkpoint for sub-100 ms latency, whereas headline research tables report the `3-Seed Ensemble` (`FINAL_TEST` Wind MAE `9.09 kt`, Pmin MAE `4.90 hPa`). Both are explicitly documented side-by-side on `/` and `/research/`.
4. **Rapid Intensification (RI) Output Calibration:** The RI head outputs an uncalibrated diagnostic score evaluated by PR-AUC (`0.3222` ensemble on `FINAL_TEST`) and is explicitly labeled *"Uncalibrated model output; not an operational probability."*
5. **Non-Operational Research Scope:** All data are retrospective historical NOAA TC-PRIMED validation cases; no real-time operational satellite ingestion or emergency guidance is claimed or provided.

---

## 7. Local Startup Commands (For Professor Demonstration)

Start both terminals from the project root (`D:\Hoshik_capstone`):

### Terminal 1 — Local PyTorch FastAPI Inference Backend (`http://127.0.0.1:8000`)
```powershell
& "C:\ProgramData\miniconda3\envs\dl\python.exe" -m uvicorn services.inference.app_fastapi:app --host 127.0.0.1 --port 8000
```
Verify health:
```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### Terminal 2 — Static Production Website (`http://localhost:3000`)
```powershell
$env:PATH = "C:\Users\Koj Sambyo\tools\nodejs;" + $env:PATH
npx serve web/out -p 3000
```
Then open `http://localhost:3000/` in any modern browser. Forecast Studio automatically detects `http://localhost:8000` for live PyTorch execution and degrades cleanly to archived historical replay if Terminal 1 is stopped.

---

## 8. Readiness Assessment

- **Professor Demonstration Readiness (Local):** **READY.** All six routes, full multi-day cyclone lifecycle playback, bidirectional Storm Explorer $\leftrightarrow$ Forecast Studio workflow, live local PyTorch inference (`~45–90 ms`), calibrated NetCDF-4 multi-sensor visual comparisons, and exact frozen research tables have been end-to-end verified locally with zero errors.
- **Public Cloud Deployment Readiness:** **PAUSED BY USER DECISION.** The static export (`36.52 MB`, `1,988` files, largest file `1.72 MB`) and isolated Hugging Face Space bundle (`deployment/huggingface/`) remain clean and ready whenever you choose to authorize public deployment in a future step.

