import React from "react";
import Link from "next/link";
import {
  Radar,
  Activity,
  Wind,
  Gauge,
  Compass,
  Zap,
  TrendingUp,
  Layers,
  ArrowRight,
  ShieldAlert,
  Database,
  Cpu,
  CheckCircle2,
  AlertTriangle,
} from "lucide-react";

export default function HomePage() {
  return (
    <div className="flex flex-col min-h-screen">
      {/* Hero Section */}
      <section className="relative overflow-hidden pt-12 pb-20 lg:pt-20 lg:pb-28 border-b border-slate-800/80 bg-slate-950">
        {/* Subtle decorative radial glow & grid */}
        <div className="absolute inset-0 bg-radial-glow opacity-75 pointer-events-none" />
        <div className="absolute inset-0 bg-grid-pattern opacity-40 pointer-events-none" />

        <div className="relative max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 items-center">
            {/* Left Column: Headline and CTAs */}
            <div className="lg:col-span-7 space-y-6">
              <div className="inline-flex items-center gap-2 px-3 py-1.5 rounded-full bg-cyan-950/60 border border-cyan-800/50 text-cyan-300 text-xs font-medium">
                <span className="w-2 h-2 rounded-full bg-cyan-400 animate-pulse" />
                <span>TC-GraphFormer Research Platform</span>
                <span className="text-slate-500">|</span>
                <span className="text-slate-400">100 GB TC-PRIMED Dataset</span>
              </div>

              <h1 className="text-4xl sm:text-5xl lg:text-6xl font-extrabold tracking-tight text-white leading-tight">
                Multi-Modal Spatiotemporal{" "}
                <span className="text-transparent bg-clip-text bg-gradient-to-r from-cyan-400 via-sky-300 to-blue-500">
                  Tropical Cyclone
                </span>{" "}
                Forecasting
              </h1>

              <p className="text-lg text-slate-300 max-w-2xl leading-relaxed">
                A two-tower neural architecture combining 16-sector polar spatial graph networks and causal temporal Transformers to estimate cyclone intensity, predict rapid intensification, and project 24-hour geodetic track displacements.
              </p>

              {/* Action Buttons */}
              <div className="flex flex-wrap items-center gap-4 pt-2">
                <Link
                  href="/forecast/"
                  className="inline-flex items-center justify-center gap-2 px-6 py-3.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-semibold text-sm shadow-lg shadow-cyan-500/20 hover:shadow-cyan-500/30 transition-all duration-200"
                >
                  <Activity className="w-4 h-4" />
                  <span>Launch Forecast Studio</span>
                  <ArrowRight className="w-4 h-4" />
                </Link>

                <Link
                  href="/storms/"
                  className="inline-flex items-center justify-center gap-2 px-6 py-3.5 rounded-xl bg-slate-900 hover:bg-slate-800 text-slate-200 font-medium text-sm border border-slate-700/80 hover:border-slate-600 transition-all duration-200"
                >
                  <Compass className="w-4 h-4 text-slate-400" />
                  <span>Explore 17 Historical Storms</span>
                </Link>

                <Link
                  href="/research/"
                  className="inline-flex items-center justify-center gap-2 px-5 py-3.5 rounded-xl text-slate-400 hover:text-cyan-300 font-medium text-sm transition-colors"
                >
                  <span>Benchmarks & Papers</span>
                  <ArrowRight className="w-4 h-4" />
                </Link>
              </div>

              {/* Research Disclaimer Pill */}
              <div className="flex items-start gap-2.5 p-3.5 rounded-lg bg-slate-900/60 border border-slate-800 text-xs text-slate-400">
                <ShieldAlert className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
                <div>
                  <strong className="text-slate-300">Non-Operational Scientific Notice:</strong>{" "}
                  This system is a retrospective research demonstration evaluated on archived satellite overpasses. It is not an active forecasting office. For emergency warnings, refer to NOAA NHC or JTWC.
                </div>
              </div>
            </div>

            {/* Right Column: Interactive Decorative Visual & Stat Card */}
            <div className="lg:col-span-5">
              <div className="relative rounded-2xl border border-slate-800 bg-slate-900/50 p-6 shadow-2xl backdrop-blur-sm">
                <div className="flex items-center justify-between pb-4 border-b border-slate-800/80">
                  <div className="flex items-center gap-2">
                    <span className="w-3 h-3 rounded-full bg-cyan-500" />
                    <span className="text-xs font-semibold text-slate-200 uppercase tracking-wider">
                      Architecture Overview
                    </span>
                  </div>
                  <span className="text-xs px-2 py-0.5 rounded bg-slate-800 text-cyan-400 font-mono">
                    2.98M params
                  </span>
                </div>

                {/* Model Flow Schematic Summary */}
                <div className="py-6 space-y-4">
                  <div className="grid grid-cols-2 gap-3 text-xs">
                    <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800/80">
                      <div className="text-slate-400 mb-1">5 Modality Encoders</div>
                      <div className="font-semibold text-slate-200">IR, PMW, GPROF, Ku, ERA5</div>
                    </div>
                    <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800/80">
                      <div className="text-slate-400 mb-1">Spatial Graph Tower</div>
                      <div className="font-semibold text-cyan-300">16 Polar Nodes, 8D Edges</div>
                    </div>
                    <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800/80">
                      <div className="text-slate-400 mb-1">Temporal Tower</div>
                      <div className="font-semibold text-sky-300">4 Frames over ≤ 72h</div>
                    </div>
                    <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800/80">
                      <div className="text-slate-400 mb-1">Simultaneous Heads</div>
                      <div className="font-semibold text-emerald-400">6 Multi-Task Outputs</div>
                    </div>
                  </div>

                  {/* Representative Metric Snapshot */}
                  <div className="p-4 rounded-xl bg-gradient-to-br from-slate-950 via-slate-900 to-cyan-950/30 border border-cyan-900/40">
                    <div className="text-xs text-slate-400 mb-2">
                      S24 3-Seed Ensemble — Validation (1,815 obs)
                    </div>
                    <div className="grid grid-cols-3 gap-3 text-center">
                      <div>
                        <div className="text-xl font-bold text-white font-mono">6.86</div>
                        <div className="text-[11px] text-slate-400">Vmax MAE (kt)</div>
                      </div>
                      <div>
                        <div className="text-xl font-bold text-white font-mono">5.51</div>
                        <div className="text-[11px] text-slate-400">Pmin MAE (hPa)</div>
                      </div>
                      <div>
                        <div className="text-xl font-bold text-cyan-400 font-mono">0.6015</div>
                        <div className="text-[11px] text-slate-400">RI PR-AUC</div>
                      </div>
                    </div>
                    <div className="mt-2.5 pt-2 border-t border-slate-800/70 text-[11px] text-slate-400 font-mono flex flex-wrap justify-between gap-1">
                      <span>FINAL_TEST (1,429 obs): 9.09 kt • 4.90 hPa</span>
                      <span>Interactive Compute: S24_Ep10</span>
                    </div>
                  </div>
                </div>

                <div className="pt-2 flex items-center justify-between text-xs text-slate-500 border-t border-slate-800/60">
                  <span>3-Seed Ensemble Benchmark | S24_Ep10 Serving</span>
                  <Link href="/architecture/" className="text-cyan-400 hover:underline">
                    View tensor pipeline &rarr;
                  </Link>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Dataset & Scale Metrics Ribbon */}
      <section className="border-b border-slate-800 bg-slate-900/30 py-8">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-6">
            <div className="border-l-2 border-cyan-500 pl-4">
              <div className="text-2xl sm:text-3xl font-extrabold text-white font-mono">109</div>
              <div className="text-xs text-slate-400 uppercase tracking-wider font-medium">Total Historical Storms</div>
              <div className="text-[11px] text-slate-500 mt-0.5">75 Train / 17 Val / 17 Test</div>
            </div>

            <div className="border-l-2 border-blue-500 pl-4">
              <div className="text-2xl sm:text-3xl font-extrabold text-white font-mono">13,789</div>
              <div className="text-xs text-slate-400 uppercase tracking-wider font-medium">Overpass Sequences</div>
              <div className="text-[11px] text-slate-500 mt-0.5">100 GB Multi-Sensor TC-PRIMED</div>
            </div>

            <div className="border-l-2 border-emerald-500 pl-4">
              <div className="text-2xl sm:text-3xl font-extrabold text-white font-mono">1,815</div>
              <div className="text-xs text-slate-400 uppercase tracking-wider font-medium">Supported Val Forecasts</div>
              <div className="text-[11px] text-slate-500 mt-0.5">1,815 archived replays • 25 PyTorch compute fixtures</div>
            </div>

            <div className="border-l-2 border-purple-500 pl-4">
              <div className="text-2xl sm:text-3xl font-extrabold text-white font-mono">6 Heads</div>
              <div className="text-xs text-slate-400 uppercase tracking-wider font-medium">Multi-Task Architecture</div>
              <div className="text-[11px] text-slate-500 mt-0.5">Wind, Pmin, Stage, dV, RI, Track</div>
            </div>
          </div>
        </div>
      </section>

      {/* Six Prediction Tasks Section */}
      <section className="py-16 sm:py-24 bg-slate-950 border-b border-slate-800">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="text-center max-w-3xl mx-auto mb-16">
            <h2 className="text-xs font-semibold text-cyan-400 uppercase tracking-wider mb-2">
              Multi-Task Formulation
            </h2>
            <h3 className="text-3xl sm:text-4xl font-bold text-white tracking-tight">
              Six Meteorological Predictions in One Forward Pass
            </h3>
            <p className="mt-4 text-base text-slate-400">
              Rather than training isolated models for each diagnostic variable, TC-GraphFormer optimizes a unified spatiotemporal representation across continuous physical variables and discrete meteorological regimes.
            </p>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-6">
            {/* Task 1: Wind */}
            <div className="p-6 rounded-xl bg-slate-900/60 border border-slate-800 hover:border-cyan-800/60 transition-all group">
              <div className="w-10 h-10 rounded-lg bg-cyan-500/10 border border-cyan-500/20 flex items-center justify-center text-cyan-400 mb-4 group-hover:scale-105 transition-transform">
                <Wind className="w-5 h-5" />
              </div>
              <h4 className="text-lg font-semibold text-white">Current Intensity (Vmax)</h4>
              <p className="mt-2 text-sm text-slate-400">
                Continuous regression estimating 1-minute maximum sustained wind speed in knots.
              </p>
              <div className="mt-4 pt-4 border-t border-slate-800/80 flex items-center justify-between text-xs">
                <span className="text-slate-500">Ens VAL / TEST MAE:</span>
                <span className="font-mono text-cyan-400 font-semibold">6.86 / 9.09 kt</span>
              </div>
            </div>

            {/* Task 2: Pressure */}
            <div className="p-6 rounded-xl bg-slate-900/60 border border-slate-800 hover:border-cyan-800/60 transition-all group">
              <div className="w-10 h-10 rounded-lg bg-blue-500/10 border border-blue-500/20 flex items-center justify-center text-blue-400 mb-4 group-hover:scale-105 transition-transform">
                <Gauge className="w-5 h-5" />
              </div>
              <h4 className="text-lg font-semibold text-white">Minimum Central Pressure (Pmin)</h4>
              <p className="mt-2 text-sm text-slate-400">
                Instantaneous (+0h) sea-level pressure minimum diagnosis at the vortex center in hPa.
              </p>
              <div className="mt-4 pt-4 border-t border-slate-800/80 flex items-center justify-between text-xs">
                <span className="text-slate-500">Ens VAL / TEST MAE:</span>
                <span className="font-mono text-blue-400 font-semibold">5.51 / 4.90 hPa</span>
              </div>
            </div>

            {/* Task 3: Development Stage */}
            <div className="p-6 rounded-xl bg-slate-900/60 border border-slate-800 hover:border-cyan-800/60 transition-all group">
              <div className="w-10 h-10 rounded-lg bg-emerald-500/10 border border-emerald-500/20 flex items-center justify-center text-emerald-400 mb-4 group-hover:scale-105 transition-transform">
                <Layers className="w-5 h-5" />
              </div>
              <h4 className="text-lg font-semibold text-white">Cyclone Development Stage</h4>
              <p className="mt-2 text-sm text-slate-400">
                5-class categorical classification over WMO developmental stages (TD, TS, HU/TY, EX, DB/LO/WV).
              </p>
              <div className="mt-4 pt-4 border-t border-slate-800/80 flex items-center justify-between text-xs">
                <span className="text-slate-500">Ens VAL / TEST Bal. Acc:</span>
                <span className="font-mono text-emerald-400 font-semibold">68.04% / 57.23%</span>
              </div>
            </div>

            {/* Task 4: Intensity Change dV */}
            <div className="p-6 rounded-xl bg-slate-900/60 border border-slate-800 hover:border-cyan-800/60 transition-all group">
              <div className="w-10 h-10 rounded-lg bg-purple-500/10 border border-purple-500/20 flex items-center justify-center text-purple-400 mb-4 group-hover:scale-105 transition-transform">
                <TrendingUp className="w-5 h-5" />
              </div>
              <h4 className="text-lg font-semibold text-white">Future Intensity Change (ΔV)</h4>
              <p className="mt-2 text-sm text-slate-400">
                Multi-horizon intensity trend regression at +6h, +12h, +18h, and +24h into the future.
              </p>
              <div className="mt-4 pt-4 border-t border-slate-800/80 flex items-center justify-between text-xs">
                <span className="text-slate-500">+24h VAL / TEST MAE:</span>
                <span className="font-mono text-purple-400 font-semibold">9.63 / 10.16 kt</span>
              </div>
            </div>

            {/* Task 5: Rapid Intensification */}
            <div className="p-6 rounded-xl bg-slate-900/60 border border-slate-800 hover:border-cyan-800/60 transition-all group">
              <div className="w-10 h-10 rounded-lg bg-amber-500/10 border border-amber-500/20 flex items-center justify-center text-amber-400 mb-4 group-hover:scale-105 transition-transform">
                <Zap className="w-5 h-5" />
              </div>
              <h4 className="text-lg font-semibold text-white">Rapid Intensification (RI)</h4>
              <p className="mt-2 text-sm text-slate-400">
                Uncalibrated 24h diagnostic score for extreme intensification (ΔV ≥ 30 kt), evaluated via PR-AUC.
              </p>
              <div className="mt-4 pt-4 border-t border-slate-800/80 flex items-center justify-between text-xs">
                <span className="text-slate-500">Ens VAL / TEST PR-AUC:</span>
                <span className="font-mono text-amber-400 font-semibold">0.6015 / 0.3222</span>
              </div>
            </div>

            {/* Task 6: Track Displacement */}
            <div className="p-6 rounded-xl bg-slate-900/60 border border-slate-800 hover:border-cyan-800/60 transition-all group">
              <div className="w-10 h-10 rounded-lg bg-sky-500/10 border border-sky-500/20 flex items-center justify-center text-sky-400 mb-4 group-hover:scale-105 transition-transform">
                <Compass className="w-5 h-5" />
              </div>
              <h4 className="text-lg font-semibold text-white">Track Displacement (Δx, Δy)</h4>
              <p className="mt-2 text-sm text-slate-400">
                Tangent-plane geodetic displacement offsets in kilometers for +6h, +12h, +18h, and +24h.
              </p>
              <div className="mt-4 pt-4 border-t border-slate-800/80 flex items-center justify-between text-xs">
                <span className="text-slate-500">+24h VAL / TEST Error:</span>
                <span className="font-mono text-sky-400 font-semibold">212.99 / 186.76 km</span>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Sensor Modalities Grid */}
      <section className="py-16 bg-slate-900/40 border-b border-slate-800">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex flex-col md:flex-row md:items-end justify-between mb-12">
            <div>
              <span className="text-xs font-semibold text-cyan-400 uppercase tracking-wider">
                Multi-Sensor Inputs
              </span>
              <h3 className="text-2xl sm:text-3xl font-bold text-white mt-1">
                Five Complementary Physical Modalities
              </h3>
            </div>
            <Link
              href="/sensors/"
              className="mt-4 md:mt-0 inline-flex items-center gap-1.5 text-sm text-cyan-400 hover:text-cyan-300 font-medium"
            >
              <span>Explore sensor swaths & physics</span>
              <ArrowRight className="w-4 h-4" />
            </Link>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800">
              <div className="text-xs font-mono text-cyan-400 font-semibold">01. IRWIN</div>
              <div className="font-bold text-white mt-1">Geostationary IR</div>
              <div className="text-xs text-slate-400 mt-1">10.8 µm cloud-top brightness temperature; 100% temporal continuity.</div>
            </div>

            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800">
              <div className="text-xs font-mono text-cyan-400 font-semibold">02. PMW</div>
              <div className="font-bold text-white mt-1">Passive Microwave</div>
              <div className="text-xs text-slate-400 mt-1">19–85 GHz low-frequency deep convection and eyewall inner-core structure.</div>
            </div>

            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800">
              <div className="text-xs font-mono text-cyan-400 font-semibold">03. GPROF</div>
              <div className="font-bold text-white mt-1">Goddard Profiling</div>
              <div className="text-xs text-slate-400 mt-1">Surface precipitation rate and liquid/ice water path estimates.</div>
            </div>

            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800">
              <div className="text-xs font-mono text-cyan-400 font-semibold">04. Ku Radar</div>
              <div className="font-bold text-white mt-1">Precipitation Radar</div>
              <div className="text-xs text-slate-400 mt-1">3D CAPPI volumetric reflectivity slices (TRMM/GPM); rare high-resolution view.</div>
            </div>

            <div className="p-4 rounded-xl bg-slate-950 border border-slate-800">
              <div className="text-xs font-mono text-cyan-400 font-semibold">05. Synoptic ERA5</div>
              <div className="font-bold text-white mt-1">Environmental Reanalysis</div>
              <div className="text-xs text-slate-400 mt-1">Deep-layer vertical wind shear, sea-surface temperature, and mid-troposphere humidity.</div>
            </div>
          </div>
        </div>
      </section>

      {/* Honest Scientific Evaluation Banner */}
      <section className="py-12 bg-slate-950">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-8">
            <div className="flex flex-col md:flex-row items-start md:items-center justify-between gap-6">
              <div className="space-y-2 max-w-3xl">
                <div className="inline-flex items-center gap-2 text-xs font-semibold text-emerald-400">
                  <CheckCircle2 className="w-4 h-4" />
                  <span>Strict Scientific Audit & Rigorous Benchmarks</span>
                </div>
                <h3 className="text-xl font-bold text-white">
                  Audited Validation & Held-Out Final Test Evaluations
                </h3>
                <p className="text-sm text-slate-400 leading-relaxed">
                  All comparisons adhere to strict partition separation: Task A (instantaneous multi-modal estimation) and Task B (lagged nowcasting). Paired storm-cluster bootstrap confidence intervals (N=2000) are reported without cherry-picking.
                </p>
              </div>

              <Link
                href="/research/"
                className="shrink-0 px-5 py-3 rounded-xl bg-slate-800 hover:bg-slate-700 text-white font-medium text-sm border border-slate-700 transition-colors"
              >
                Inspect Research Tables
              </Link>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}

