"use client";

import React, { useState } from "react";
import Image from "next/image";
import {
  Layers,
  Radio,
  Wind,
  CloudRain,
  Eye,
  Activity,
  AlertCircle,
  CheckCircle2,
  ExternalLink,
  ShieldAlert,
} from "lucide-react";
import { cn } from "@/lib/utils";

interface SensorModalityInfo {
  id: string;
  name: string;
  category: string;
  instrument: string;
  resolution: string;
  channels: string;
  cadence: string;
  physicalQuantity: string;
  figureUrl: string;
  figureCaption: string;
  coverageNote: string;
  keyRole: string;
}

const MODALITIES: SensorModalityInfo[] = [
  {
    id: "irwin",
    name: "IRWIN Geostationary Infrared",
    category: "Cloud-Top Thermodynamics",
    instrument: "GOES / Meteosat / Himawari (Merged IR)",
    resolution: "4 km grid (201 x 201 pixels, 800 km box)",
    channels: "10.8 µm Clean Longwave Window",
    cadence: "Continuous (30–60 min interval)",
    physicalQuantity: "Brightness Temperature (Kelvin, 180 K – 310 K)",
    figureUrl: "/figures/fig01_irwin_brightness_temp.png",
    figureCaption: "Standardized IRWIN 10.8 µm brightness temperature field centered on cyclone vortex. Cold cirrus cloud tops (< 210 K) trace convective burst cores and spiral rainbands.",
    coverageNote: "100% temporal continuity across all 13,789 overpasses. Serves as the primary spatial reference and temporal anchor.",
    keyRole: "Extracts cloud-top morphology, eye temperature relative to eyewall, and azimuthal symmetry of deep convection.",
  },
  {
    id: "pmw",
    name: "Passive Microwave (PMW)",
    category: "Precipitation & Inner-Core Structure",
    instrument: "SSMI/S, TMI, AMSR-E/2, GMI (LEO Constellation)",
    resolution: "Resampled to 4 km (201 x 201 pixels)",
    channels: "19H, 19V, 37H, 37V, 85/89H, 89V GHz",
    cadence: "3–6 hours (constellation swath revisit)",
    physicalQuantity: "Polarized Brightness Temperatures (Kelvin)",
    figureUrl: "/figures/fig02_passive_microwave_channels.png",
    figureCaption: "Multi-frequency passive microwave radiance channels capturing ice scattering (85-89 GHz) and liquid emission over ocean (19-37 GHz).",
    coverageNote: "High revisit rate via LEO constellation. Pierces cloud tops to reveal hidden eyewalls and secondary eyewall formation.",
    keyRole: "Detects internal eye formation, eyewall replacement cycles (ERC), and convective asymmetric vigor before visible in infrared.",
  },
  {
    id: "gprof",
    name: "GPROF Hydrometeor Profiles",
    category: "Quantitative Precipitation Estimation",
    instrument: "Goddard Profiling Algorithm on PMW radiances",
    resolution: "4 km grid (201 x 201 pixels)",
    channels: "Surface Rain Rate, Total Precipitable Water, Liquid & Ice Water Paths",
    cadence: "Matched to PMW overpass swaths",
    physicalQuantity: "Surface rain rate (mm/h), Integrated column water (kg/m²)",
    figureUrl: "/figures/fig03_gprof_surface_precip.png",
    figureCaption: "GPROF surface precipitation rate and rain/ice column water paths depicting the convective rainbands and core precipitation rate.",
    coverageNote: "Computed synchronously with passive microwave overpasses where Bayesian retrieval converges over ocean surfaces.",
    keyRole: "Quantifies latent heat release and core precipitation vigor driving vortex intensification and pressure falls.",
  },
  {
    id: "radar",
    name: "Spaceborne Precipitation Radar (Ku)",
    category: "3D Volumetric Reflectivity",
    instrument: "TRMM PR / GPM DPR (Ku-band 13.8 GHz)",
    resolution: "5 km horizontal, 250 m vertical (4 CAPPI levels: 2, 4, 6, 8 km)",
    channels: "4 2D horizontal slices (CAPPI) + nadir vertical cross section",
    cadence: "Sparse (~7% of dataset; narrow 250 km swath)",
    physicalQuantity: "Radar Reflectivity Factor (dBZ, 12 dBZ – 55 dBZ)",
    figureUrl: "/figures/fig05_radar_reflectivity_ku.png",
    figureCaption: "3D Constant Altitude Plan Position Indicator (CAPPI) reflectivity fields revealing vertical precipitation towers and eyewall slopes.",
    coverageNote: "Inherently sparse due to narrow radar swath width. Zero-padded with validity mask in TC-GraphFormer when absent.",
    keyRole: "Provides the highest-fidelity 3D structural ground truth for hot convective towers and convective tilt.",
  },
  {
    id: "era5",
    name: "Synoptic ERA5 Reanalysis",
    category: "Large-Scale Environmental Forcing",
    instrument: "ECMWF ERA5 Reanalysis (0.25° grid)",
    resolution: "Interpolated to 4 km storm box (201 x 201 pixels)",
    channels: "Deep-layer shear (850-200 hPa), SST, 700 hPa RH, 200 hPa divergence",
    cadence: "6-hourly reanalysis interpolated to overpass timestamp",
    physicalQuantity: "Shear vector (m/s), Sea surface temperature (°C), Relative humidity (%)",
    figureUrl: "/figures/fig08_environmental_era5_fields.png",
    figureCaption: "Environmental dynamic and thermodynamic fields surrounding the cyclone: vertical wind shear, environmental moisture, and ocean boundary conditions.",
    coverageNote: "100% available via ECMWF global reanalysis. Evaluated causally up to the observation timestamp.",
    keyRole: "Determines thermodynamic potential intensity (MPI) and ventilation shear constraining or enabling rapid intensification.",
  },
];

export default function SensorExplorerPage() {
  const [activeModalityId, setActiveModalityId] = useState<string>("irwin");

  const activeModality = MODALITIES.find((m) => m.id === activeModalityId) || MODALITIES[0];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full flex-1 flex flex-col space-y-8">
      {/* Header */}
      <div>
        <div className="flex items-center gap-2 text-xs font-semibold text-cyan-400 uppercase tracking-wider mb-1">
          <Layers className="w-4 h-4" />
          <span>Multi-Sensor Modality Catalog</span>
        </div>
        <h1 className="text-3xl font-bold text-white tracking-tight">
          Satellite & Environmental Sensor Modalities
        </h1>
        <p className="text-sm text-slate-400 mt-1 max-w-3xl">
          TC-GraphFormer ingests five complementary physical observation streams. Inspect the physical characteristics, spectral channels, spatial resolutions, and realistic coverage constraints of each sensor.
        </p>
      </div>

      {/* Honest Coverage Notice Banner */}
      <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 flex items-start gap-3 text-xs text-slate-300">
        <ShieldAlert className="w-5 h-5 text-cyan-400 shrink-0 mt-0.5" />
        <div>
          <strong className="text-white">Strict Physical Realism:</strong>{" "}
          Satellite swaths and precipitation fields are displayed directly from real peer-reviewed TC-PRIMED observations. Narrow or missing swaths (such as spaceborne Ku radar, available in ~7% of cases) are explicitly represented as sparse inputs with binary mask tokens, never fabricated with artificial radar fills or synthetic future satellite imagery.
        </div>
      </div>

      {/* Modality Selector Tabs */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
        {MODALITIES.map((mod) => {
          const isActive = mod.id === activeModalityId;
          return (
            <button
              key={mod.id}
              onClick={() => setActiveModalityId(mod.id)}
              className={cn(
                "p-3.5 rounded-xl border text-left transition-all",
                isActive
                  ? "bg-slate-900 border-cyan-500 shadow-md shadow-cyan-500/10 text-white"
                  : "bg-slate-950/60 border-slate-800 text-slate-400 hover:bg-slate-900 hover:text-slate-200"
              )}
            >
              <div className="text-[11px] font-mono text-cyan-400 uppercase font-semibold">
                {mod.id.toUpperCase()}
              </div>
              <div className="text-sm font-bold mt-1 truncate">{mod.name.split(" ")[0]}</div>
              <div className="text-[11px] text-slate-500 mt-0.5 truncate">{mod.category}</div>
            </button>
          );
        })}
      </div>

      {/* Selected Modality Deep-Dive Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left: Scientific Figure & Caption (7 cols) */}
        <div className="lg:col-span-7 space-y-4">
          <div className="rounded-2xl border border-slate-800 bg-slate-900/80 overflow-hidden shadow-xl">
            <div className="relative w-full h-[400px] sm:h-[480px] bg-slate-950 flex items-center justify-center p-2">
              <img
                src={activeModality.figureUrl}
                alt={activeModality.name}
                className="max-h-full max-w-full object-contain rounded-lg"
              />
            </div>
            <div className="p-4 border-t border-slate-800 bg-slate-950/60 text-xs text-slate-400">
              <span className="font-semibold text-slate-200">Scientific Figure: </span>
              {activeModality.figureCaption}
            </div>
          </div>
        </div>

        {/* Right: Technical Specifications & Atmospheric Physics (5 cols) */}
        <div className="lg:col-span-5 space-y-4">
          <div className="p-6 rounded-xl bg-slate-900/70 border border-slate-800 space-y-4">
            <div className="border-b border-slate-800 pb-3">
              <div className="text-xs font-mono text-cyan-400 font-semibold">{activeModality.category}</div>
              <h2 className="text-xl font-bold text-white mt-0.5">{activeModality.name}</h2>
              <div className="text-xs text-slate-400 mt-1">{activeModality.instrument}</div>
            </div>

            <div className="space-y-3 text-xs">
              <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                <span className="text-slate-500 block mb-0.5 font-medium">Physical Quantity & Units</span>
                <span className="font-semibold text-slate-200">{activeModality.physicalQuantity}</span>
              </div>

              <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                <span className="text-slate-500 block mb-0.5 font-medium">Spatial Resolution & Box Size</span>
                <span className="font-semibold text-slate-200">{activeModality.resolution}</span>
              </div>

              <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                <span className="text-slate-500 block mb-0.5 font-medium">Spectral Channels / Layers</span>
                <span className="font-semibold text-slate-200">{activeModality.channels}</span>
              </div>

              <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                <span className="text-slate-500 block mb-0.5 font-medium">Temporal Sampling Cadence</span>
                <span className="font-semibold text-slate-200">{activeModality.cadence}</span>
              </div>

              <div className="p-3 rounded-lg bg-cyan-950/20 border border-cyan-900/40">
                <span className="text-cyan-400 block mb-0.5 font-semibold">Role in Model Architecture</span>
                <p className="text-slate-300 leading-relaxed">{activeModality.keyRole}</p>
              </div>

              <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                <span className="text-slate-400 block mb-0.5 font-medium">Dataset Coverage & Missingness Handling</span>
                <p className="text-slate-400 leading-relaxed">{activeModality.coverageNote}</p>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

