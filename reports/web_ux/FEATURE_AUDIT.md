# TC-GraphFormer Local Website UX & Scientific Feature Audit (Phase 4D — Part 1)

**Audited Workspace:** `D:\Hoshik_capstone`  
**Branch / Baseline Commit:** `feat/public-forecast-webapp` (`1fbb4b6`)  
**Audit Method:** Direct browser inspection (Desktop 1440×900 & Mobile 390×844 via Playwright against static export `web/out/` + live local FastAPI server `localhost:8000`), visual screenshot review across all 6 routes, source-code inspection, and cross-checks against frozen `research_metrics.json`, `sample_index.csv`, and local processed NetCDF-4 containers.

---

## Executive Diagnosis

The baseline site (`1fbb4b6`) is **functional as a 24-hour saved/live forecast inspector**, with clean dark styling, working OpenFreeMap basemaps, accurate `FINAL_TEST` tables on `/research/`, and working local PyTorch computation on 25 fixtures. However, it is **NOT yet a complete historical cyclone explorer or a case-specific multi-sensor platform**:

1. **Storm Explorer (`/storms/`) is only a static point picker**, not a full-lifecycle historical cyclone player (no Play/Pause/speed controls, no wind or pressure evolution charts, no recorded intensity-change windows, no auto-follow camera or Reset Map).
2. **Home Page (`/`) still contains stale/incorrect benchmark numbers** (`5.09 hPa`, `10-class`, `8.91 kt`, `109.8 km`) that contradict `/research/` and the frozen `research_metrics.json`.
3. **Forecast Studio (`/forecast/`) lacks a dynamic wind-intensity evolution chart**, lacks rolling Previous/Next issue-time stepping and direct return to Storm Lifecycle playback, and lacks visual interpolation labeling during horizon playback.
4. **Sensor Explorer (`/sensors/`) displays only 5 generic research EDA figures** (including non-VAL storm Hurricane Kate `AL122015`), rather than genuine case-specific multi-sensor observations exported from the local processed TC-PRIMED NetCDF-4 containers (`17/17` VAL containers are verified present on disk!).
5. **Research docs (`README.md`, `TC_GraphFormer_Research_Report.md`) still retain old storm names** (`Mangkhut`, `Melor`, `Ike`, `Georges`, `Michael`, `Beatriz`, `Gulab/Shaheen`, `Eline`, `Cempaka`, `Bart`) that disagree with the verified IBTrACS/ATCF names in the web application.

---

## Detailed Feature Audit Matrix

### Route 1: Overview / Home (`/`)
| Feature | Status | Findings | Recommended Improvement |
| :--- | :--- | :--- | :--- |
| Atmospheric dark hero, navigation & non-operational disclaimer | **Already implemented and working** | Renders cleanly on desktop and mobile; zero console errors. | Preserve layout and prominent disclaimer. |
| Dataset & scale metrics (`109` storms, `13,789` obs, `1,815` VAL forecasts) | **Already implemented and working** | Matches `sample_index.csv` and `catalog.json`. | Add explicit badge noting `25` compute-ready fixtures vs `1,815` archived replays. |
| Hero & 6-task metric cards | **Scientifically questionable** | Displays stale/wrong values (`Pmin 5.09 hPa` instead of `5.51 hPa`, `"10-class"` instead of `5-class`, `68.3%` instead of `68.04%`, `ΔV 8.91 kt` instead of `9.63 kt`, `Track 109.8 km` instead of `212.99 km`) and conflates 3-Seed Ensemble metrics with `Seed 42 Ep10` label. | Replace all hardcoded numbers with exact frozen values from `research_metrics.json` and explicitly distinguish the **3-Seed Ensemble** (paper benchmark) from the **Single `S24_Ep10` Checkpoint** (executable Forecast Studio model). |

### Route 2: Storm Explorer (`/storms/`)
| Feature | Status | Findings | Recommended Improvement |
| :--- | :--- | :--- | :--- |
| 17 verified VAL storms, search, basin & season filters | **Already implemented and working** | All 17 storm names match IBTrACS/ATCF; search & filter work cleanly. | Preserve and add quick sort/summary metrics. |
| Antimeridian-safe MapLibre trajectory map (`EP072014` Genevieve, `SH072000` Jo) | **Already implemented and working** | OpenFreeMap Dark vector tiles load cleanly without watermarks; `MultiLineString` splits cleanly across `±180°`. | Add dynamic animated storm-center marker, **Auto-Follow Camera** toggle, and **Reset Map** button. |
| Full-history interactive lifecycle playback | **Missing** | Only a static range slider exists; no Play, Pause, Restart, Prev/Next Observation, or playback speed (`0.5×`, `1×`, `2×`, `4×`). | Implement deterministic playback engine (`setInterval` / cleanup on unmount & storm change) with full transport controls. |
| Observed $V_{\max}$ & $P_{\min}$ time-series evolution charts | **Missing** | Only a single-point text readout for $V_{\max}$; $P_{\min}$ is not displayed at all in the scrubber readout! | Add dual synchronized SVG/interactive charts for observed $V_{\max}$ (kt) and $P_{\min}$ (hPa, marking missing observations honestly as `"Not available"`) with clickable active-time cursor. |
| Developmental stage & recorded intensity-change windows | **Missing** | `stage_raw` is not displayed in the scrubber cards; significant intensification/weakening episodes are not computed or shown. | Display valid `stage_raw` + Saffir-Simpson category and compute exact observed intensity-change events (e.g., max measured 24h intensification / weakening over actual observed timestamp deltas, never interpolated). |
| Data-availability indicators per overpass | **Implemented but incomplete** | Shows only present tags, not absent modalities (`Radar` missingness is invisible). | Show explicit 5-modality availability chips (present vs absent/not observed) plus a compute-fixture badge when the fix is one of the 25 supported PyTorch fixtures. |
| Transition to Forecast Studio | **Implemented but incomplete** | Header button says `"Open in Forecast Studio"`, not tightly coupled to the paused timeline fix; no return path back to the same storm & fix. | Add prominent **"Forecast from This Observation"** action in the lifecycle bar and preserve `storm` + `sample` bidirectionally between `/storms/` and `/forecast/`. |

### Route 3: Forecast Studio (`/forecast/`)
| Feature | Status | Findings | Recommended Improvement |
| :--- | :--- | :--- | :--- |
| 1,815 saved replays vs 25 PyTorch compute fixtures separation | **Already implemented and working** | Phase 4B UX clearly separates **Replay Historical Forecast** from **Compute Forecast**, disables Compute on unsupported fixtures with explanation + Jump button, and verifies real local FastAPI execution (`71.2 ms`). | Preserve strict separation; add rolling **Previous / Next Overpass** issue-time steppers and **"Back to Storm Lifecycle"** link preserving storm & sample. |
| Observed future hidden until explicit reveal | **Already implemented and working** | Map source omits observed future track and cards hide ground truth until user clicks **Reveal Ground Truth**. | Preserve strictly; add a post-reveal compact verification summary comparing predicted vs observed wind (kt) and track error (km) per valid horizon, labeling missing future targets as `"Not available"`. |
| Dynamic wind-intensity forecast chart | **Missing** | Intensity trajectory is shown only as a 4-row numeric table; no visual time-series chart connecting causal past observations (`≤ 72h`) $\to$ `+0h` $\to$ `+6/+12/+18/+24h` predictions (and revealed observed future). | Add an interactive multi-series **Intensity Evolution & 24h Forecast Chart** with clear axes, units (`kt`), active horizon highlight, and strictly conditional observed overlay. |
| Horizon playback & visual interpolation | **Implemented but incomplete** | Playback jumps discretely between 0, 6, 12, 18, 24h without smooth visual marker interpolation or clear labeling of interpolated frames. | Add smooth requestAnimationFrame visual position/horizon interpolation between discrete 6h model horizons, explicitly labeled `"Visual interpolation between discrete 6h forecast horizons"`. |
| Pressure diagnosis vs future change distinction | **Already implemented and working** | Card explicitly labels `Pmin Est. (+0h)` and `Current State Diagnosis (+0h)` separately from `+6..+24h` intensity change. | Keep explicit distinction and ensure units/provenance are prominent. |
| RI uncalibrated disclaimer | **Already implemented and working** | Explicit notice: `"Uncalibrated model output; not an operational probability."` | Preserve. |

### Route 4: Satellite & Sensor Explorer (`/sensors/`)
| Feature | Status | Findings | Recommended Improvement |
| :--- | :--- | :--- | :--- |
| Technical sensor reference specifications | **Already implemented and working** | 5 modality cards (IRWIN, PMW, GPROF, Ku Radar, ERA5) with clear descriptions and coverage notes. | Preserve reference specs alongside case-specific imagery. |
| Case-specific satellite & sensor imagery for selected VAL storms | **Missing (scientifically incomplete)** | Displays only 5 generic static EDA figures (including non-VAL storm Hurricane Kate `AL122015`); no storm selector, no observation-time selector, no case-specific physical fields, no missing-data mask rendering, no side-by-side comparison. | Export genuine calibrated physical fields (IRWIN K, PMW K, GPROF mm/h, Ku Radar dBZ where observed, ERA5 SST °C / MSLP hPa / PW kg/m²) directly from local `data/processed/tcprimed_100gb/*_processed.nc` for representative VAL storms (e.g., `AL131998` Mitch, `EP072014` Genevieve, `WP102018` Maria, `AL122008` Laura, `WP262003` Lupit) with colorbars, timestamps, spatial extents, availability matrix, explicit missing-data swath masks, `"Not observed"` radar state, and side-by-side modality comparison. |

### Route 5: Architecture (`/architecture/`)
| Feature | Status | Findings | Recommended Improvement |
| :--- | :--- | :--- | :--- |
| 6-stage interactive tensor & parameter inspector | **Implemented but incomplete** | Exact parameter count (`2,977,797`) is fixed; however Stage 01 displays `(B, T, C_m, 201, 201)` whereas the actual trained pipeline resamples 2D inputs to `64×64` (and 3D radar to `16×32×32`) before encoding, and the schematic preview container looks overly tall/narrow on desktop. | Clarify raw `201×201` TC-PRIMED swath vs resampled `64×64` (and `16×32×32` radar) model input tensors, and improve schematic image presentation/aspect ratio. |

### Route 6: Research Benchmarks (`/research/`) & Repository Documentation
| Feature | Status | Findings | Recommended Improvement |
| :--- | :--- | :--- | :--- |
| Dynamic `FINAL_TEST`, `VAL`, and `GAP` tables + 6 storm-cluster bootstrap CI cards | **Already implemented and working** | All columns render exact frozen numbers from `research_metrics.json`; zero hardcoded wrong numbers. | Add an explicit callout box contrasting the **3-Seed Ensemble** (headline paper benchmark) with the **Single `S24_Ep10` Checkpoint** (used for live Forecast Studio computation) and listing exact parameter breakdown. |
| Storm name consistency across research docs | **Scientifically questionable** | `README.md` (3 hits) and `reports/final/TC_GraphFormer_Research_Report.md` (17 hits) still refer to `WP102018` as *Mangkhut*, `WP262003` as *Melor*, `AL122008` as *Ike*, `AL131998` as *Georges*, `SH072000` as *Eline*, etc. | Update storm display labels consistently across `README.md` and `reports/final/TC_GraphFormer_Research_Report.md` without modifying any frozen numerical benchmark values or rerunning `FINAL_TEST`. |

