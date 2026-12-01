import React from "react";
import Link from "next/link";
import { ArrowRight } from "lucide-react";

const PREDICTION_TASKS = [
  {
    code: "HEAD 01",
    title: "Current Intensity (Vmax)",
    description:
      "Continuous regression estimating 1-minute maximum sustained wind speed in knots at overpass time (+0h).",
    metricLabel: "Ens VAL / TEST MAE (n=1,815 / 1,429)",
    metricValue: "6.86 / 9.09 kt",
  },
  {
    code: "HEAD 02",
    title: "Minimum Central Pressure (Pmin)",
    description:
      "Instantaneous (+0h) sea-level pressure minimum diagnosis at the vortex center in hPa.",
    metricLabel: "Ens VAL / TEST MAE (n=1,604 / 1,173)",
    metricValue: "5.51 / 4.90 hPa",
  },
  {
    code: "HEAD 03",
    title: "Cyclone Development Stage",
    description:
      "5-class categorical classification over WMO developmental stages (TD, TS, HU/TY, EX, DB/LO/WV).",
    metricLabel: "Ens VAL / TEST Bal. Acc (n=1,549 / 1,170)",
    metricValue: "68.04% / 57.23%",
  },
  {
    code: "HEAD 04",
    title: "Future Intensity Change (ΔV)",
    description:
      "Multi-horizon wind intensity trend regression at +6h, +12h, +18h, and +24h lead times.",
    metricLabel: "+24h VAL / TEST MAE (n=1,576 / 1,227)",
    metricValue: "9.63 / 10.16 kt",
  },
  {
    code: "HEAD 05",
    title: "Rapid Intensification (RI)",
    description:
      "Uncalibrated 24h diagnostic score for extreme intensification (ΔV ≥ 30 kt), evaluated via PR-AUC.",
    metricLabel: "Ens VAL / TEST PR-AUC (5.84% / 7.09% pos)",
    metricValue: "0.6015 / 0.3222",
  },
  {
    code: "HEAD 06",
    title: "Track Displacement (Δx, Δy)",
    description:
      "Tangent-plane geodetic displacement offsets in kilometers at +6h, +12h, +18h, and +24h horizons.",
    metricLabel: "+24h VAL / TEST Error (n=270 / 219)",
    metricValue: "212.99 / 186.76 km",
  },
];

const MODALITIES = [
  {
    code: "01",
    id: "IRWIN",
    title: "Geostationary IR",
    units: "K (10.8 µm)",
    summary: "Cloud-top brightness temperature with continuous temporal coverage.",
  },
  {
    code: "02",
    id: "PMW",
    title: "Passive Microwave",
    units: "K (19–91 GHz)",
    summary: "Penetrates cirrus canopy to expose eyewall and inner-core convection.",
  },
  {
    code: "03",
    id: "GPROF",
    title: "Goddard Profiling",
    units: "mm/hr, kg/m²",
    summary: "Surface precipitation rate and integrated hydrometeor water paths.",
  },
  {
    code: "04",
    id: "Ku Radar",
    title: "Precipitation Radar",
    units: "dBZ (13.8 GHz)",
    summary: "Sparse TRMM PR / GPM DPR 3D reflectivity swaths; never synthesized when absent.",
  },
  {
    code: "05",
    id: "ERA5",
    title: "Synoptic Reanalysis",
    units: "hPa, °C, m/s",
    summary: "Causal deep-layer shear, SST, moisture, and mean sea-level pressure fields.",
  },
];

export default function HomePage() {
  return (
    <div className="flex flex-col flex-1 bg-[#0D141C]">
      {/* Editorial Hero with Genuine Calibrated Multi-Sensor Preview */}
      <section className="border-b border-[#263545] py-10 lg:py-14">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 lg:gap-10 items-start">
            {/* Left Column: Scientific Introduction & Primary Navigation */}
            <div className="lg:col-span-7 space-y-5">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs font-mono text-[#8D9BA8]">
                <span className="text-[#4CA6A2] font-semibold uppercase tracking-wider">
                  TC-GraphFormer Research Platform
                </span>
                <span aria-hidden="true">·</span>
                <span>NOAA TC-PRIMED (1997–2025)</span>
                <span aria-hidden="true">·</span>
                <span>2,977,797 Parameters</span>
              </div>

              <h1 className="text-3xl sm:text-4xl lg:text-[42px] font-semibold tracking-tight text-[#E7EDF3] leading-[1.15]">
                Multi-Modal Spatiotemporal Tropical Cyclone Forecasting
              </h1>

              <p className="text-base text-[#B8C5D1] max-w-2xl leading-relaxed">
                A two-tower neural architecture combining 16-sector polar spatial graph networks and
                causal temporal Transformers to diagnose vortex intensity, score rapid
                intensification, and forecast 24-hour geodetic track displacements from archived
                multi-sensor satellite overpasses.
              </p>

              {/* Primary Workflow Actions */}
              <div className="flex flex-wrap items-center gap-3 pt-1">
                <Link
                  href="/storms/"
                  className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[#4CA6A2] hover:bg-[#5CB8B4] text-[#0D141C] font-semibold text-sm transition-colors"
                >
                  <span>Explore 17 Historical Storms</span>
                  <ArrowRight className="w-4 h-4" />
                </Link>

                <Link
                  href="/forecast/"
                  className="inline-flex items-center gap-2 px-5 py-2.5 rounded-lg bg-[#17212C] hover:bg-[#1D2936] text-[#E7EDF3] font-medium text-sm border border-[#263545] hover:border-[#3D546B] transition-colors"
                >
                  <span>Open Forecast Studio</span>
                </Link>

                <Link
                  href="/research/"
                  className="inline-flex items-center gap-1.5 px-3 py-2.5 text-sm font-medium text-[#8D9BA8] hover:text-[#E7EDF3] transition-colors"
                >
                  <span>Benchmarks &amp; Audit</span>
                  <ArrowRight className="w-3.5 h-3.5" />
                </Link>
              </div>

              {/* Frozen Headline Performance Strip */}
              <div className="grid grid-cols-3 gap-3 pt-2">
                <div className="p-3 rounded-lg bg-[#17212C] border border-[#263545]">
                  <div className="text-[11px] font-mono text-[#8D9BA8]">
                    Vmax MAE (VAL / TEST)
                  </div>
                  <div className="text-lg font-semibold font-mono text-[#E7EDF3] tabular-nums mt-0.5">
                    6.86 / 9.09 <span className="text-xs font-normal text-[#8D9BA8]">kt</span>
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-[#17212C] border border-[#263545]">
                  <div className="text-[11px] font-mono text-[#8D9BA8]">
                    Pmin MAE (VAL / TEST)
                  </div>
                  <div className="text-lg font-semibold font-mono text-[#E7EDF3] tabular-nums mt-0.5">
                    5.51 / 4.90 <span className="text-xs font-normal text-[#8D9BA8]">hPa</span>
                  </div>
                </div>
                <div className="p-3 rounded-lg bg-[#17212C] border border-[#263545]">
                  <div className="text-[11px] font-mono text-[#8D9BA8]">
                    RI PR-AUC (VAL / TEST)
                  </div>
                  <div className="text-lg font-semibold font-mono text-[#4CA6A2] tabular-nums mt-0.5">
                    0.6015 / 0.3222
                  </div>
                </div>
              </div>

              {/* Non-Operational Notice */}
              <div className="p-3.5 rounded-lg bg-[#131D27] border border-[#263545] text-xs text-[#8D9BA8] leading-relaxed">
                <strong className="text-[#E7EDF3] font-medium">
                  Non-Operational Scientific Notice:
                </strong>{" "}
                This system is a retrospective research demonstration evaluated on archived
                satellite overpasses. Headline metrics reflect the frozen 3-seed S24 ensemble;
                interactive replay and live CPU compute serve the single{" "}
                <code className="text-[#B8C5D1] font-mono">S24_Ep10</code> checkpoint. For active
                cyclones, consult NOAA NHC, JTWC, or JMA.
              </div>
            </div>

            {/* Right Column: Real Calibrated Satellite Observation Preview */}
            <div className="lg:col-span-5">
              <div className="rounded-lg border border-[#263545] bg-[#17212C] overflow-hidden">
                <div className="px-4 py-2.5 border-b border-[#263545] bg-[#131D27] flex items-center justify-between gap-2 text-xs">
                  <span className="font-semibold text-[#E7EDF3]">
                    Hurricane Mitch (AL131998) — Calibrated Overpass
                  </span>
                  <span className="font-mono text-[11px] text-[#8D9BA8] tabular-nums">
                    1998-10-25 02:04 UTC
                  </span>
                </div>

                <div className="p-3 bg-[#0D141C] grid grid-cols-2 gap-2.5">
                  <figure className="space-y-1.5">
                    <div className="rounded border border-[#263545] bg-[#0B1118] overflow-hidden aspect-[4/3] flex items-center justify-center">
                      <img
                        src="/data/v1/sensor_cases/AL131998/SMP_AL131998_TMI_TRMM_19981025020441/irwin.png"
                        alt="Calibrated 10.8 micron geostationary infrared brightness temperature for Hurricane Mitch on 1998-10-25 02:04 UTC"
                        className="w-full h-full object-contain"
                      />
                    </div>
                    <figcaption className="text-[11px] font-mono text-[#8D9BA8] flex justify-between">
                      <span className="text-[#E7EDF3]">IRWIN 10.8 µm</span>
                      <span>194–293 K</span>
                    </figcaption>
                  </figure>

                  <figure className="space-y-1.5">
                    <div className="rounded border border-[#263545] bg-[#0B1118] overflow-hidden aspect-[4/3] flex items-center justify-center">
                      <img
                        src="/data/v1/sensor_cases/AL131998/SMP_AL131998_TMI_TRMM_19981025020441/radar.png"
                        alt="Calibrated TRMM PR Ku-band precipitation radar reflectivity for Hurricane Mitch on 1998-10-25 02:04 UTC"
                        className="w-full h-full object-contain"
                      />
                    </div>
                    <figcaption className="text-[11px] font-mono text-[#8D9BA8] flex justify-between">
                      <span className="text-[#E7EDF3]">TRMM Ku Radar</span>
                      <span>15.5–49.4 dBZ</span>
                    </figcaption>
                  </figure>
                </div>

                <div className="px-4 py-3 border-t border-[#263545] bg-[#131D27] space-y-2 text-xs">
                  <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px] text-[#8D9BA8] tabular-nums">
                    <span>Best Track: 102 kt · 960 hPa · HU</span>
                    <span>TRMM / TMI · 15.69°N, 78.55°W</span>
                  </div>
                  <div className="flex items-center justify-between pt-1.5 border-t border-[#1D2936]">
                    <Link
                      href="/sensors/?storm=AL131998"
                      className="text-[#4CA6A2] hover:text-[#5CB8B4] font-medium"
                    >
                      Inspect all 5 sensor fields &rarr;
                    </Link>
                    <Link
                      href="/forecast/?storm=AL131998&sample=SMP_AL131998_TMI_TRMM_19981025020441"
                      className="text-[#6EA8CE] hover:text-[#E7EDF3] font-medium"
                    >
                      Open forecast fix &rarr;
                    </Link>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Dataset & Scale Specification Strip */}
      <section className="border-b border-[#263545] bg-[#131D27] py-6">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="grid grid-cols-2 lg:grid-cols-4 gap-6">
            <div className="border-l-2 border-[#4CA6A2] pl-3.5">
              <div className="text-2xl font-semibold text-[#E7EDF3] font-mono tabular-nums">
                109
              </div>
              <div className="text-xs text-[#E7EDF3] font-medium">Historical Storms (1997–2025)</div>
              <div className="text-[11px] text-[#8D9BA8] font-mono mt-0.5">
                75 Train · 17 Val · 17 Test
              </div>
            </div>

            <div className="border-l-2 border-[#6EA8CE] pl-3.5">
              <div className="text-2xl font-semibold text-[#E7EDF3] font-mono tabular-nums">
                13,789
              </div>
              <div className="text-xs text-[#E7EDF3] font-medium">Overpass Sequences</div>
              <div className="text-[11px] text-[#8D9BA8] font-mono mt-0.5">
                100 GB Multi-Sensor TC-PRIMED
              </div>
            </div>

            <div className="border-l-2 border-[#D99B4E] pl-3.5">
              <div className="text-2xl font-semibold text-[#E7EDF3] font-mono tabular-nums">
                1,815
              </div>
              <div className="text-xs text-[#E7EDF3] font-medium">Supported Val Forecasts</div>
              <div className="text-[11px] text-[#8D9BA8] font-mono mt-0.5">
                1,815 archived · 25 PyTorch fixtures
              </div>
            </div>

            <div className="border-l-2 border-[#8D9BA8] pl-3.5">
              <div className="text-2xl font-semibold text-[#E7EDF3] font-mono tabular-nums">
                6 Heads
              </div>
              <div className="text-xs text-[#E7EDF3] font-medium">Multi-Task Outputs</div>
              <div className="text-[11px] text-[#8D9BA8] font-mono mt-0.5">
                Wind, Pmin, Stage, ΔV, RI, Track
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Six Prediction Tasks Section */}
      <section className="py-12 lg:py-14 border-b border-[#263545]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-8">
            <div className="max-w-2xl">
              <div className="text-xs font-mono text-[#4CA6A2] uppercase tracking-wider mb-1">
                Multi-Task Formulation
              </div>
              <h2 className="text-2xl font-semibold text-[#E7EDF3] tracking-tight">
                Six Meteorological Predictions in One Forward Pass
              </h2>
              <p className="mt-1.5 text-sm text-[#8D9BA8]">
                A single 2.98M-parameter spatiotemporal backbone jointly predicts instantaneous
                intensity diagnostics and 6–24h trajectory and intensity evolution.
              </p>
            </div>
            <Link
              href="/architecture/"
              className="inline-flex items-center gap-1.5 text-xs font-mono text-[#4CA6A2] hover:text-[#5CB8B4] whitespace-nowrap"
            >
              <span>Inspect architecture &amp; tensors</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
            {PREDICTION_TASKS.map((task) => (
              <div
                key={task.code}
                className="p-5 rounded-lg bg-[#17212C] border border-[#263545] flex flex-col justify-between"
              >
                <div>
                  <div className="text-[10px] font-mono text-[#8D9BA8] uppercase tracking-wider">
                    {task.code}
                  </div>
                  <h3 className="text-base font-semibold text-[#E7EDF3] mt-1">{task.title}</h3>
                  <p className="mt-2 text-xs text-[#8D9BA8] leading-relaxed">{task.description}</p>
                </div>
                <div className="mt-4 pt-3 border-t border-[#263545] flex items-center justify-between gap-2 text-xs">
                  <span className="text-[#8D9BA8] text-[11px]">{task.metricLabel}</span>
                  <span className="font-mono font-semibold text-[#E7EDF3] tabular-nums whitespace-nowrap">
                    {task.metricValue}
                  </span>
                </div>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Five Physical Modalities Strip */}
      <section className="py-12 border-b border-[#263545] bg-[#131D27]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 mb-6">
            <div>
              <div className="text-xs font-mono text-[#4CA6A2] uppercase tracking-wider mb-1">
                Multi-Sensor Inputs
              </div>
              <h2 className="text-xl font-semibold text-[#E7EDF3] tracking-tight">
                Five Complementary Physical Modalities
              </h2>
            </div>
            <Link
              href="/sensors/"
              className="inline-flex items-center gap-1.5 text-xs font-mono text-[#4CA6A2] hover:text-[#5CB8B4]"
            >
              <span>Explore calibrated swaths &amp; masks</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </Link>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
            {MODALITIES.map((mod) => (
              <div
                key={mod.id}
                className="p-4 rounded-lg bg-[#0D141C] border border-[#263545] space-y-1.5"
              >
                <div className="flex items-center justify-between text-[11px] font-mono">
                  <span className="text-[#4CA6A2] font-semibold">
                    {mod.code}. {mod.id}
                  </span>
                  <span className="text-[#8D9BA8]">{mod.units}</span>
                </div>
                <div className="text-sm font-semibold text-[#E7EDF3]">{mod.title}</div>
                <p className="text-xs text-[#8D9BA8] leading-relaxed">{mod.summary}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* Scientific Audit Callout */}
      <section className="py-10 bg-[#0D141C]">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
          <div className="rounded-lg border border-[#263545] bg-[#17212C] p-6 flex flex-col md:flex-row items-start md:items-center justify-between gap-5">
            <div className="space-y-1.5 max-w-3xl">
              <div className="text-xs font-mono text-[#4CA6A2] uppercase tracking-wider">
                Audited Evaluation Protocol
              </div>
              <h2 className="text-lg font-semibold text-[#E7EDF3]">
                Validation (1998–2021) &amp; Held-Out FINAL_TEST (1998–2019)
              </h2>
              <p className="text-xs text-[#8D9BA8] leading-relaxed">
                All comparisons enforce strict Task A (lag-free multi-modal estimation) vs. Task B
                (lagged best-track nowcasting) separation with paired storm-cluster bootstrap
                confidence intervals (N = 2,000), explicit sample counts, and honest negative
                findings.
              </p>
            </div>
            <Link
              href="/research/"
              className="shrink-0 px-4 py-2.5 rounded-lg bg-[#0D141C] hover:bg-[#1D2936] text-[#E7EDF3] font-medium text-xs border border-[#263545] hover:border-[#4CA6A2] transition-colors"
            >
              Inspect Research Tables
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
