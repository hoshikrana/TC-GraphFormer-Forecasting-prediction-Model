# TC-GraphFormer — Phase 4E Design Review & Portable Windows Demo Report

**Date:** 2026-12-01  
**Branch:** `feat/public-forecast-webapp` (committed locally only — **NOT pushed, merged, or deployed**)  
**Scope:** Independent multi-viewport visual design audit, restrained meteorological design system across all six routes, scientific correctness verification, and self-contained portable Windows demonstration bundle.

---

## 1. Visual Design Defects Found in Before Audit

Full audit archived in [`reports/web_ux/PHASE4E_DESIGN_AUDIT.md`](PHASE4E_DESIGN_AUDIT.md) with 24 baseline screenshots in `reports/browser/phase4e_before/`.

1. **Critical Tablet `768×1024` Horizontal Overflow (`935px / 768px`, `+167px` on all 6 routes):** `Navbar.tsx` activated the full horizontal desktop nav bar at Tailwind `md:` (`768px`), wrapping multi-word labels (`Storm Explorer`, `Forecast Studio`) onto multiple lines and clipping `Research` and `GitHub` past the viewport right edge.
2. **Generic AI/SaaS Landing Template Styling:** Bright cyan-to-blue gradient hero headline, glowing gradient CTA button, `.bg-grid-pattern` + `.bg-radial-glow` backgrounds, pulsing decorative status dots, decorative icon boxes, spinning navbar radar icon (`animate-spin-slow` + `shadow-glow`), and no genuine satellite imagery above the fold.
3. **Weak Map-First Proportions on Laptop (`1366×768`):** Heavy top headers and stacked `rounded-2xl` control cards consumed ~300 px vertically before the trajectory map began on `/storms/` and `/forecast/`.
4. **Architecture Portrait Diagram Whitespace Mismatch:** The portrait-aspect schematic (`~1:2.2`) sat inside a full-width `bg-white/95` box, creating large high-glare white sidebars on desktop and laptop screens.
5. **Color-Role Blending & UI Clutter:** Neon cyan served simultaneously for chrome, focus glows, map lines, and buttons; literal `⚡` emoji and decorative `Sparkles` icons appeared inside Forecast Studio selectors and capability badges.
6. **Stale Caption Copy on Research Page:** The Generalization Gap tab subtitle still displayed a pre-reconciliation RI prevalence string (`9.56% vs VAL ~5%`) instead of the audited counts (`7.09% (87/1,227) vs VAL 5.84% (92/1,576)`).

---

## 2. Design System & Page-by-Page Refinements

### Design System (`web/tailwind.config.ts`, `web/src/app/globals.css`, `web/src/app/layout.tsx`, `Navbar.tsx`, `Footer.tsx`)
- **Surface & Text Palette:** Canvas `#0D141C`, panel `#17212C`, recessed surfaces `#131D27`, hairline borders `#263545`, primary text `#E7EDF3`, muted text `#8D9BA8`, single restrained interaction accent `#4CA6A2`.
- **Scientific Data-Color Separation:** Observed past `#6EA8CE` (meteorological blue), predicted future `#4CA6A2` (teal dashed), revealed ground truth `#D99B4E` (warm amber-gold dotted), distinct Saffir-Simpson wind categories on `/storms/`, calibrated physical sensor colormaps on `/sensors/`.
- **Removed Noise:** Deleted `.bg-grid-pattern`, `.bg-radial-glow`, `shadow-glow`, `animate-spin-slow`, pulsing dots, decorative icon boxes, and emojis. Added explicit `2px solid #4CA6A2` `:focus-visible` keyboard outlines and `tabular-nums` alignment across all numeric readouts.
- **Navigation Fix:** Moved desktop navbar breakpoint from `md:` (`768px`) to `lg:` (`1024px`) with `whitespace-nowrap` and compact `h-14` height, eliminating the `768×1024` overflow across every route.

### Six Refined Routes (100% Functionality Preserved)
- **Overview (`/`):** Editorial scientific hero featuring a real calibrated **Hurricane Mitch (`AL131998`, `1998-10-25 02:04 UTC`)** dual-panel preview (**IRWIN 10.8 µm `194–293 K`** + **TRMM Ku Radar `15.5–49.4 dBZ`**) with direct links to `/sensors/` and `/forecast/`, headline VAL/TEST metric strip, dataset scale ribbon (`109 storms · 1997–2025`), restrained 6-task specification grid with explicit `n` counts, 5 physical modalities, and non-operational notice.
- **Storm Lifecycle Explorer (`/storms/`):** Map-first compact header and metadata bar, crisp Saffir-Simpson track map (removed blurred neon glow), full multi-day playback (`Play Lifecycle`, `Pause`, `Restart`, `Prev/Next`, `0.5×`/`1×`/`2×`/`4×`, `Auto-Follow`, `Reset Map`), synchronized observed $V_{\max}$ and $P_{\min}$ SVG charts, intensity-change jump cards (with clean gap spacing verified visually), and direct **Forecast from This Observation** handoff.
- **Forecast Studio (`/forecast/`):** Compact map-first toolbar, clean `[Compute Fixture]` text tags (removed `⚡` emoji and `Sparkles`), distinct observed-past / predicted-future / revealed-ground-truth map & wind chart colors, explicit `"Visual interpolation between discrete 6h forecast horizons"` playback label, strict pre-reveal ground-truth isolation, explicit `+0h`-only $P_{\min}$ note, uncalibrated RI notice, rolling `Prev Fix` / `Next Fix`, and live CPU PyTorch compute + honest offline fallback.
- **Sensors (`/sensors/`):** Restrained `#17212C` panels, compact storm/overpass/view toolbar, Single vs Side-by-Side physical comparison with units, ranges, NetCDF provenance, hatched missing-swath masks, explicit `"RADAR: Not observed"` state, and Sensor Availability Matrix.
- **Architecture (`/architecture/`):** Balanced 2-column desktop split pairing the natural-aspect portrait schematic (`#F3F6F9` crisp frame, Expand Full Width toggle, Vector PDF download) on the left with the interactive 6-stage & tensor dimension inspector on the right (`2,977,797 Parameters`, `(B, T, C_m, 64, 64) [Radar: 16×32×32]`, corrected 5-class WMO stage head).
- **Research (`/research/`):** Publication-style tabular layout with explicit `n (Wind)` column, Task A / Task B section dividers, single `S24_Ep10` vs 3-seed ensemble callout, reconciled RI prevalence (`VAL 92/1,576 = 5.84%`, `FINAL_TEST 87/1,227 = 7.09%`), ensemble averaged-vector + geodesic track footnote (`186.54 / 185.19 km` vs `186.76 km` member-averaged, `n=219`), bootstrap CI cards, honest limitations (including missing-sensor robustness honesty), and convergence/calibration figures.

---

## 3. Before / After Responsive Viewport Evidence

Captured across 4 viewports × 6 routes (24 screenshots each):
- **Before:** `reports/browser/phase4e_before/` (`viewport_metrics.json`)
- **After:** `reports/browser/phase4e_after/` (`viewport_metrics.json`)

| Viewport | Routes Tested | Before Horizontal Overflows | After Horizontal Overflows | Visual Inspection Status |
|---|---|---|---|---|
| Desktop `1440×900` | 6 | 0 | **0** (`w=1440/1440`) | Visually verified (`/storms/`, `/forecast/`, `/sensors/`, `/research/`) |
| Laptop `1366×768` | 6 | 0 | **0** (`w=1366/1366`) | Visually verified (`/`, `/architecture/`) |
| Tablet `768×1024` | 6 | **6 (`935/768`, +167px)** | **0** (`w=768/768`) | Visually verified (`/storms/`) |
| Mobile `390×844` | 6 | 0 | **0** (`w=390/390`) | Visually verified (`/research/`) |

---

## 4. Scientific Correctness Verification Summary (Part D)

Programmatically verified (**11/11 checks passed**):
1. All 17 VAL storm IDs and IBTrACS names match `reports/final/per_storm_val_s24_ep10.csv` with 0 coordinate range errors (`[-90, 90]` lat, `[-180, 180]` lon) and clean antimeridian splits (`EP072014` Genevieve, `SH072000` Jo).
2. Trajectory and horizon playback follow verified historical/model coordinates only; continuous forecast motion explicitly displays `"Visual interpolation between discrete 6h forecast horizons"`.
3. Observed future track and intensity series are strictly gated behind `revealed === true` in both `ForecastMap.tsx` and `ForecastIntensityChart.tsx`.
4. No future (`+6h..+24h`) pressure predictions are claimed anywhere; $P_{\min}$ is explicitly scoped to `+0h` diagnosis.
5. All 88 sensor PNGs in `web/public/data/v1/sensor_cases/` exist on disk and align with verified storm IDs and overpass timestamps.
6. Missing sensor swaths and absent Ku-band radar fixes are preserved honestly (`8` radar-present fixes, `12` radar-absent fixes with zero synthetic images).
7. Frozen VAL (`6.86 kt / 5.51 hPa / 0.6015`) and `FINAL_TEST` (`9.09 kt / 4.90 hPa / 0.3222`) metrics, reconciled RI counts (`5.84%` VAL, `7.09%` TEST), and manifest year spans (`1997–2025`, `1998–2021`, `1998–2019`) remain intact.
8. Zero `FINAL_TEST` reruns were executed.
9. Rapid Intensification output is explicitly marked uncalibrated across Home and Forecast Studio.
10. All 25 serving fixtures contain strictly input-only keys (zero `canonical_*`, target, or ground-truth keys).
11. Zero stale RI prevalence figures (`9.56%`) or emoji clutter remain in the UI.

---

## 5. Portable Windows Demonstration Bundle (Part E)

Created [`scripts/build_portable_demo.py`](../../scripts/build_portable_demo.py) generating `portable-demo/`:

| Deliverable | Path | Purpose |
|---|---|---|
| Packager CLI | `scripts/build_portable_demo.py` | Deterministically builds `portable-demo/`, verifies zero hardcoded host paths, and writes `manifest.json` |
| Environment Setup | `portable-demo/Setup-Demo.ps1` | Pure-ASCII PowerShell 5.1 script resolving relative to `$PSScriptRoot`; creates `.\.venv`, installs CPU-only PyTorch + FastAPI from `requirements-cpu.txt`, and runs `backend\self_check.py` |
| Launcher | `portable-demo/Start-Demo.ps1` | Starts static site (`http://127.0.0.1:3000/`) via zero-dependency Python stdlib server + local FastAPI (`http://127.0.0.1:8000/`) when `.\.venv` is available, or falls back cleanly to **Replay-Only Mode** (`-ReplayOnly` or missing `.venv`) |
| Shutdown | `portable-demo/Stop-Demo.ps1` | Cleanly terminates recorded PIDs from `.demo_pids.json` |
| Dependencies | `portable-demo/requirements-cpu.txt` | Minimal pinned CPU wheels (`torch==2.5.1+cpu`, `safetensors`, `numpy`, `fastapi`, `uvicorn`, `pydantic`) |
| Documentation | `portable-demo/README.md` | Windows quickstart, Replay-Only instructions, and explicit OpenFreeMap tile internet notice |
| Manifest | `portable-demo/manifest.json` | SHA-256 inventory (**2,046 files, 52.95 MB**, `model.safetensors` SHA-256 `c80323a760d521a85d325d37d487e86ac3308556f7128982601aaf52b5eadde7`) |

**Excluded Strictly:** 100 GB TC-PRIMED NetCDF archive (`processed_dataset/`), training scripts, training `.pt` checkpoints, virtual environments, `.git` metadata, secrets/credentials, and hardcoded authoring-machine paths (`D:\Hoshik_capstone`, `Enjula`, `Koj Sambyo`, `miniconda3`).

**Git Hygiene:** `scripts/build_portable_demo.py` and the portable scripts/docs/manifest (`Setup-Demo.ps1`, `Start-Demo.ps1`, `Stop-Demo.ps1`, `README.md`, `requirements-cpu.txt`, `manifest.json`) are tracked in Git, while the heavy duplicated runtime mirrors (`portable-demo/site/`, `model/`, `fixtures/`, `backend/`, `.venv/`, `.logs/`, `.demo_pids.json`) are `.gitignore`d and regenerated in ~10 seconds via `python scripts/build_portable_demo.py`.

---

## 6. Relocated Portable Demo Test Evidence

**Important Transparency Statement:** This package was **not** physically tested on a second laptop. It was copied to an independent relocated directory on this Windows machine (`C:\TCGraphFormerDemoTest`, outside `D:\Hoshik_capstone`) and verified end-to-end:

1. **PowerShell 5.1 AST Validation:** Strict `[System.Management.Automation.Language.Parser]::ParseFile` passed with **0 syntax errors** on `Setup-Demo.ps1`, `Start-Demo.ps1`, and `Stop-Demo.ps1` (after catching and fixing a real Windows-1252/UTF-8 em-dash parsing trap in PowerShell 5.1!).
2. **Relocated Model Self-Check (`backend\self_check.py`):** Passed on CPU with strict Safetensors SHA-256 verification (`model=S24_Ep10, fixtures=25, sha256=c80323a760d5`).
3. **Replay-Only Mode (`Start-Demo.ps1 -ReplayOnly -NoBrowser -SitePort 3456`):** Returned `HTTP 200` on `/`, `/storms/`, `/forecast/`, `/sensors/`, `/architecture/`, `/research/`, and `/data/v1/catalog.json`; `Stop-Demo.ps1` cleanly stopped PID and removed `.demo_pids.json`.
4. **Full Live-Compute Mode (`Start-Demo.ps1 -NoBrowser -SitePort 3456 -ApiPort 8456`):** `/health` returned `status=healthy, model=S24_Ep10, fixtures=25`; `POST /predict` on `SMP_AL122008_AMSRE_AQUA_20080930165433` returned `storm=AL122008, vmax=45.28 kt, pmin=999.1 hPa, sha=c80323a760d5` in `95.4 ms`; `Stop-Demo.ps1` cleanly stopped both processes.
5. **Cleanup:** Temporary folder `C:\TCGraphFormerDemoTest` was removed after verification.

---

## 7. Complete Automated Test & Build Verification (Part F)

| Verification Step | Result | Details |
|---|---|---|
| TypeScript (`npx tsc --noEmit`) | **PASS** | 0 type errors |
| ESLint (`npm run lint`) | **PASS** | 0 warnings, 0 errors |
| Static Export (`npm run build`) | **PASS** | 10/10 static pages generated cleanly (`web/out/`) |
| Playwright E2E (`node scripts/run_browser_tests.js`) | **PASS** | **57/57 assertions passed**, 6 storms verified, live FastAPI + offline fallback verified, **0 console errors, 0 page errors** |
| Multi-Viewport Capture (`capture_phase4e_shots.js after`) | **PASS** | 24/24 AFTER screenshots captured, **0 horizontal overflows** across `1440×900`, `1366×768`, `768×1024`, `390×844` |
| Phase 4A Release Audit (`scripts/audit_phase4a.py`) | **PASS** | 17 storms, 1,815 forecasts, 0 bad coords, 0 leaked Windows paths/secrets, 25 input-only HF fixtures, clean antimeridian MultiLineStrings |
| Python Unit & Integration Suite (`unittest discover`) | **PASS** | **322/322 tests passed** (`OK`, 6 skipped); 25-fixture parity `Vmax MAE diff 0.0031 kt`, `Pmin MAE diff 0.0027 hPa`, CPU p50 `46.99 ms` |
| Relocated Portable Demo (`C:\TCGraphFormerDemoTest`) | **PASS** | AST check, self-check, Replay-Only Mode, Full Live-Compute Mode, and clean shutdown all verified |

---

## 8. Remaining Constraints & User Release Gate

- **Map Basemap Internet Dependency:** External OpenFreeMap vector tiles require internet connectivity on the target laptop; all storm tracks, 1,815 archived forecasts, 88 sensor PNGs, and local CPU PyTorch inference run 100% locally.
- **Target Laptop Physical Test:** `Setup-Demo.ps1` wheel installation on a fresh machine without pre-installed Python packages has not been executed on a second physical laptop; PowerShell 5.1 AST syntax and `backend\self_check.py` were verified locally.
- **Deployment Status:** All Phase 4E work is committed **locally only** on `feat/public-forecast-webapp`. **Nothing has been pushed, merged, or deployed**, awaiting explicit user approval.
