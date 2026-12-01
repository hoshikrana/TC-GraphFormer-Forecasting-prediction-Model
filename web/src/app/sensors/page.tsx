"use client";

import React, { useEffect, useState, useMemo, Suspense } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import {
  Layers,
  ShieldAlert,
  Columns2,
  Maximize2,
  CheckCircle2,
  XCircle,
  Activity,
  ArrowRight,
  Clock,
  Info,
} from "lucide-react";
import { cn, formatUtcIso } from "@/lib/utils";

interface ModalitySpec {
  id: "irwin" | "pmw" | "gprof" | "radar" | "era5";
  shortLabel: string;
  name: string;
  category: string;
  instrument: string;
  resolution: string;
  channels: string;
  cadence: string;
  physicalQuantity: string;
  coverageNote: string;
  keyRole: string;
}

const MODALITIES: ModalitySpec[] = [
  {
    id: "irwin",
    shortLabel: "IRWIN",
    name: "IRWIN Geostationary Infrared",
    category: "Cloud-Top Thermodynamics",
    instrument: "GOES / Meteosat / Himawari (Merged IR)",
    resolution: "4 km native grid (±400 km box)",
    channels: "10.8 µm Clean Longwave Window",
    cadence: "Continuous (30–60 min interval)",
    physicalQuantity: "Brightness Temperature (K)",
    coverageNote:
      "Near-100% continuity across overpasses; serves as primary cloud-top spatial reference.",
    keyRole:
      "Captures eyewall symmetry, cold convective tops (< 210 K), and eye-to-eyewall thermal contrast.",
  },
  {
    id: "pmw",
    shortLabel: "PMW",
    name: "Passive Microwave (PMW)",
    category: "Precipitation & Inner-Core Structure",
    instrument: "TMI, SSMI/S, AMSR-E/2, GMI, MHS, ATMS",
    resolution: "Swath-native ~10–15 km (±500 km box)",
    channels: "19–91 GHz polarized radiances (instrument dependent)",
    cadence: "3–6 hours (LEO constellation revisit)",
    physicalQuantity: "Polarized Brightness Temperatures (K)",
    coverageNote:
      "Partial swath coverage is preserved explicitly with hatched missing-data masks.",
    keyRole:
      "Penetrates cirrus canopy to reveal hidden eyewalls, rainband structure, and convective vigor.",
  },
  {
    id: "gprof",
    shortLabel: "GPROF",
    name: "GPROF Hydrometeor Profiles",
    category: "Quantitative Precipitation Estimation",
    instrument: "Goddard Profiling Algorithm on PMW",
    resolution: "Swath-matched (±500 km box)",
    channels: "Surface Rain Rate, Convective Precip, Rain/Ice Water Paths",
    cadence: "Synchronous with LEO PMW overpasses",
    physicalQuantity: "Surface Rain Rate (mm/hr), Column Water (kg/m²)",
    coverageNote:
      "Out-of-swath pixels remain strictly masked; no spatial fill is fabricated.",
    keyRole:
      "Quantifies latent heat release and core rain rate linked to intensity change.",
  },
  {
    id: "radar",
    shortLabel: "RADAR",
    name: "Spaceborne Precipitation Radar (Ku)",
    category: "3D Volumetric Reflectivity",
    instrument: "TRMM PR / GPM DPR (Ku-band 13.8 GHz)",
    resolution: "5 km horizontal, 250 m vertical (±350 km box)",
    channels: "Column-maximum & CAPPI reflectivity (dBZ)",
    cadence: "Sparse (~7–15% of overpasses; narrow ~250 km swath)",
    physicalQuantity: "Radar Reflectivity Factor (dBZ)",
    coverageNote:
      "Displays 'Not observed' whenever PR/DPR did not cover the overpass; never synthesized.",
    keyRole:
      "Provides direct volumetric measurements of deep convective towers and eyewall reflectivity.",
  },
  {
    id: "era5",
    shortLabel: "ERA5",
    name: "Synoptic ERA5 Reanalysis",
    category: "Large-Scale Environmental Forcing",
    instrument: "ECMWF ERA5 Reanalysis (0.25° grid)",
    resolution: "0.25° synoptic box (30° × 30°)",
    channels: "Precipitable Water, MSLP, SST, 2m Temp, Vertical Shear",
    cadence: "6-hourly causal reanalysis interpolated to issue time",
    physicalQuantity: "PW (kg/m²), MSLP (hPa), SST (°C)",
    coverageNote:
      "100% synoptic coverage, evaluated strictly causally at or prior to overpass time.",
    keyRole:
      "Characterizes oceanic thermodynamic energy (SST), moisture envelope, and synoptic steering.",
  },
];

interface CaseModalityData {
  available: boolean;
  image_url?: string;
  variable?: string;
  units?: string;
  value_min?: number;
  value_max?: number;
  mean_sst_c?: number | null;
  valid_coverage_pct?: number;
  spatial_extent?: string;
  colormap_label?: string;
  provenance?: string;
  reason?: string;
}

interface CaseObservation {
  sample_id: string;
  storm_id: string;
  timestamp_utc: string;
  instrument: string;
  platform: string;
  lat: number;
  lon: number;
  vmax_kt: number | null;
  pmin_hpa: number | null;
  stage_raw: string | null;
  modalities: Record<string, CaseModalityData>;
}

interface CaseStorm {
  storm_id: string;
  storm_name: string;
  basin: string;
  season: number;
  highlight: string;
  availability_summary: {
    total_overpasses: number;
    ir_count: number;
    pmw_count: number;
    gprof_count: number;
    radar_count: number;
    era5_count: number;
  };
  observations: CaseObservation[];
}

interface SensorCaseIndex {
  schema_version: string;
  source_dataset: string;
  provenance_note: string;
  total_png_files: number;
  total_size_kb: number;
  storms: CaseStorm[];
}

function SensorExplorerContent() {
  const searchParams = useSearchParams();
  const queryStorm = searchParams.get("storm");

  const [caseIndex, setCaseIndex] = useState<SensorCaseIndex | null>(null);
  const [loading, setLoading] = useState(true);
  const [selectedStormId, setSelectedStormId] = useState<string>("AL131998");
  const [selectedObsIdx, setSelectedObsIdx] = useState<number>(0);

  const [activeModalityId, setActiveModalityId] = useState<ModalitySpec["id"]>("irwin");
  const [compareMode, setCompareMode] = useState<boolean>(false);
  const [compareModalityId, setCompareModalityId] = useState<ModalitySpec["id"]>("radar");

  useEffect(() => {
    fetch("/data/v1/sensor_cases/index.json")
      .then((res) => (res.ok ? res.json() : null))
      .then((data: SensorCaseIndex | null) => {
        setCaseIndex(data);
        if (data && data.storms.length > 0) {
          const matched =
            queryStorm && data.storms.some((s) => s.storm_id === queryStorm)
              ? queryStorm
              : data.storms[0].storm_id;
          setSelectedStormId(matched);
        }
        setLoading(false);
      })
      .catch(() => setLoading(false));
  }, [queryStorm]);

  const activeStorm = useMemo(() => {
    if (!caseIndex) return null;
    return (
      caseIndex.storms.find((s) => s.storm_id === selectedStormId) ||
      caseIndex.storms[0] ||
      null
    );
  }, [caseIndex, selectedStormId]);

  const activeObs: CaseObservation | null = useMemo(() => {
    if (!activeStorm || activeStorm.observations.length === 0) return null;
    return activeStorm.observations[selectedObsIdx] || activeStorm.observations[0];
  }, [activeStorm, selectedObsIdx]);

  const activeModSpec =
    MODALITIES.find((m) => m.id === activeModalityId) || MODALITIES[0];
  const compareModSpec =
    MODALITIES.find((m) => m.id === compareModalityId) || MODALITIES[3];

  const activeModData: CaseModalityData | null =
    activeObs?.modalities?.[activeModalityId] || null;
  const compareModData: CaseModalityData | null =
    activeObs?.modalities?.[compareModalityId] || null;

  const renderModalityPanel = (
    spec: ModalitySpec,
    data: CaseModalityData | null,
    panelLabel?: string
  ) => (
    <div className="rounded-2xl border border-slate-800 bg-slate-900/80 overflow-hidden shadow-xl flex flex-col">
      <div className="px-4 py-3 border-b border-slate-800 bg-slate-950/70 flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2">
          {panelLabel && (
            <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 font-mono text-[10px]">
              {panelLabel}
            </span>
          )}
          <span className="font-bold text-white">{spec.name}</span>
        </div>
        {data?.available ? (
          <span className="inline-flex items-center gap-1 text-[11px] font-mono text-emerald-400">
            <CheckCircle2 className="w-3.5 h-3.5" />
            <span>Observed ({data.valid_coverage_pct}% box coverage)</span>
          </span>
        ) : (
          <span className="inline-flex items-center gap-1 text-[11px] font-mono text-amber-400">
            <XCircle className="w-3.5 h-3.5" />
            <span>Not observed</span>
          </span>
        )}
      </div>

      <div className="relative w-full min-h-[340px] sm:min-h-[380px] bg-slate-950 flex items-center justify-center p-3">
        {data?.available && data.image_url ? (
          <img
            src={data.image_url}
            alt={`${spec.name} calibrated observation for ${activeStorm?.storm_name} (${activeObs?.timestamp_utc})`}
            className="max-h-[400px] w-auto object-contain rounded-lg"
          />
        ) : (
          <div className="max-w-md text-center p-6 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
            <XCircle className="w-8 h-8 text-amber-400 mx-auto" />
            <div className="text-sm font-bold text-white">
              {spec.shortLabel}: Not observed
            </div>
            <p className="text-xs text-slate-400 leading-relaxed">
              {data?.reason ||
                "This sensor did not observe the cyclone during the selected overpass. Missing swaths are represented with binary zero-masks in TC-GraphFormer and are never fabricated."}
            </p>
          </div>
        )}
      </div>

      {/* Physical Provenance & Colorbar Metadata Footer */}
      <div className="p-4 border-t border-slate-800 bg-slate-950/60 text-[11px] text-slate-400 space-y-1.5">
        {data?.available ? (
          <>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>
                <strong className="text-slate-200">Variable:</strong>{" "}
                <code className="text-cyan-300">{data.variable}</code> ({data.units})
              </span>
              <span className="font-mono text-slate-300">
                Range: {data.value_min} – {data.value_max}
                {data.mean_sst_c !== undefined && data.mean_sst_c !== null
                  ? ` • Mean SST ${data.mean_sst_c}°C`
                  : ""}
              </span>
            </div>
            <div>
              <strong className="text-slate-200">Extent &amp; Mask:</strong>{" "}
              {data.spatial_extent} • <strong className="text-slate-200">Colormap:</strong>{" "}
              {data.colormap_label}
            </div>
            <div className="font-mono text-[10px] text-slate-500 truncate">
              NetCDF Provenance: {data.provenance}
            </div>
          </>
        ) : (
          <div>
            <strong className="text-slate-200">Missing-Data Policy:</strong> Unobserved
            modalities receive an explicit zero validity mask token inside TC-GraphFormer.
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full flex-1 flex flex-col space-y-7">
      {/* Header */}
      <div>
        <div className="flex items-center gap-2 text-xs font-semibold text-cyan-400 uppercase tracking-wider mb-1">
          <Layers className="w-4 h-4" />
          <span>Case-Specific Multi-Sensor Observation Explorer</span>
        </div>
        <h1 className="text-3xl font-bold text-white tracking-tight">
          Satellite &amp; Environmental Sensor Modalities
        </h1>
        <p className="text-sm text-slate-400 mt-1 max-w-3xl">
          Inspect genuine calibrated physical satellite swaths and ERA5 synoptic fields exported directly from local processed NOAA TC-PRIMED NetCDF-4 validation containers — with real swath masks and honest missing-radar handling.
        </p>
      </div>

      {/* Honest Physical Provenance Notice */}
      <div className="p-4 rounded-xl bg-slate-900/60 border border-slate-800 flex items-start gap-3 text-xs text-slate-300">
        <ShieldAlert className="w-5 h-5 text-cyan-400 shrink-0 mt-0.5" />
        <div>
          <strong className="text-white">Strict Physical Realism &amp; Calibrated Units:</strong>{" "}
          These plots render calibrated physical observations (Kelvin, mm/hr, dBZ, kg/m², hPa) directly from processed NetCDF-4 storm containers — NOT normalized neural-network tensors or generic EDA figures. Hatched regions mark genuinely unmeasured / out-of-swath pixels, and spaceborne Ku-band radar displays <strong>&ldquo;Not observed&rdquo;</strong> whenever absent.
        </div>
      </div>

      {loading ? (
        <div className="py-16 text-center text-slate-400 text-sm">
          Loading case-specific multi-sensor observation index...
        </div>
      ) : !caseIndex || !activeStorm || !activeObs ? (
        <div className="p-6 rounded-xl bg-amber-950/30 border border-amber-900/50 text-amber-300 text-sm">
          Case-specific sensor imagery index not found. Run{" "}
          <code>python scripts/export_case_sensor_imagery.py</code> to generate calibrated assets.
        </div>
      ) : (
        <>
          {/* Storm & Observation-Time Selector Bar */}
          <div className="p-5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-4">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-4 items-end">
              {/* Curated Storm Selector (4 cols) */}
              <div className="lg:col-span-4">
                <label
                  htmlFor="sensor-storm-select"
                  className="block text-xs font-medium text-slate-400 mb-1"
                >
                  Select Curated Validation Storm ({caseIndex.storms.length} storms exported)
                </label>
                <select
                  id="sensor-storm-select"
                  value={activeStorm.storm_id}
                  onChange={(e) => {
                    setSelectedStormId(e.target.value);
                    setSelectedObsIdx(0);
                  }}
                  className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-sm text-slate-200 focus:outline-none focus:border-cyan-500 font-medium"
                >
                  {caseIndex.storms.map((st) => (
                    <option key={st.storm_id} value={st.storm_id}>
                      {st.storm_name} ({st.storm_id}) — {st.season} {st.basin} ({st.availability_summary.radar_count} radar fixes)
                    </option>
                  ))}
                </select>
              </div>

              {/* Observation Time Selector (5 cols) */}
              <div className="lg:col-span-5">
                <label
                  htmlFor="sensor-obs-select"
                  className="block text-xs font-medium text-slate-400 mb-1"
                >
                  Verified Overpass Timestamp ({activeStorm.observations.length} curated fixes)
                </label>
                <select
                  id="sensor-obs-select"
                  value={selectedObsIdx}
                  onChange={(e) => setSelectedObsIdx(Number(e.target.value))}
                  className="w-full px-3 py-2 bg-slate-950 border border-slate-800 rounded-lg text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                >
                  {activeStorm.observations.map((obs, idx) => {
                    const hasRad = obs.modalities?.radar?.available;
                    return (
                      <option key={obs.sample_id} value={idx}>
                        [{idx + 1}] {formatUtcIso(obs.timestamp_utc)} | {obs.instrument} ({obs.platform}) | Vmax: {obs.vmax_kt ?? "N/A"} kt | {hasRad ? "Radar: YES" : "Radar: Not observed"}
                      </option>
                    );
                  })}
                </select>
              </div>

              {/* View Mode & Forecast Jump (3 cols) */}
              <div className="lg:col-span-3 flex flex-wrap items-center justify-end gap-2">
                <button
                  onClick={() => setCompareMode((v) => !v)}
                  className={cn(
                    "px-3 py-2 rounded-lg border text-xs font-semibold flex items-center gap-1.5 transition-colors",
                    compareMode
                      ? "bg-cyan-500 text-slate-950 border-cyan-400"
                      : "bg-slate-800 hover:bg-slate-700 text-slate-200 border-slate-700"
                  )}
                >
                  {compareMode ? (
                    <>
                      <Maximize2 className="w-3.5 h-3.5" />
                      <span>Single View</span>
                    </>
                  ) : (
                    <>
                      <Columns2 className="w-3.5 h-3.5 text-cyan-400" />
                      <span>Side-by-Side</span>
                    </>
                  )}
                </button>

                <Link
                  href={`/forecast/?storm=${activeStorm.storm_id}&sample=${activeObs.sample_id}`}
                  className="px-3 py-2 rounded-lg bg-slate-950 hover:bg-slate-800 border border-slate-800 text-cyan-300 text-xs font-medium inline-flex items-center gap-1"
                >
                  <Activity className="w-3.5 h-3.5" />
                  <span>Forecast</span>
                  <ArrowRight className="w-3 h-3" />
                </Link>
              </div>
            </div>

            {/* Selected Overpass Context Strip */}
            <div className="pt-3 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                <span className="inline-flex items-center gap-1 text-slate-200 font-mono">
                  <Clock className="w-3.5 h-3.5 text-cyan-400" />
                  {formatUtcIso(activeObs.timestamp_utc)}
                </span>
                <span>•</span>
                <span>
                  Sensor: <strong className="text-slate-200">{activeObs.instrument}</strong> ({activeObs.platform})
                </span>
                <span>•</span>
                <span>
                  Observed Vmax:{" "}
                  <strong className="text-cyan-300 font-mono">
                    {activeObs.vmax_kt !== null ? `${activeObs.vmax_kt} kt` : "Not available"}
                  </strong>
                </span>
                <span>•</span>
                <span>
                  Pmin:{" "}
                  <strong className="text-blue-300 font-mono">
                    {activeObs.pmin_hpa !== null ? `${activeObs.pmin_hpa} hPa` : "Not available"}
                  </strong>
                </span>
              </div>
              <span className="text-[11px] font-mono text-slate-500">
                {activeObs.sample_id}
              </span>
            </div>
          </div>

          {/* Modality Selector Tabs */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
            {MODALITIES.map((mod) => {
              const isActive = mod.id === activeModalityId;
              const isAvail = Boolean(activeObs.modalities?.[mod.id]?.available);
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
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[11px] font-mono text-cyan-400 uppercase font-semibold">
                      {mod.shortLabel}
                    </span>
                    <span
                      className={cn(
                        "text-[10px] font-mono px-1.5 py-0.5 rounded",
                        isAvail
                          ? "bg-emerald-950/70 text-emerald-300"
                          : "bg-slate-900 text-amber-400"
                      )}
                    >
                      {isAvail ? "OBS" : "N/O"}
                    </span>
                  </div>
                  <div className="text-sm font-bold mt-1 truncate">
                    {mod.name.split(" ")[0]}
                  </div>
                  <div className="text-[11px] text-slate-500 mt-0.5 truncate">
                    {mod.category}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Primary Visualization Area: Single Modality OR Side-by-Side Comparison */}
          {compareMode ? (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3 p-3 rounded-xl bg-slate-900/60 border border-slate-800 text-xs">
                <span className="font-semibold text-slate-200">
                  Side-by-Side Physical Comparison ({activeStorm.storm_name} • {formatUtcIso(activeObs.timestamp_utc)})
                </span>
                <div className="flex items-center gap-2">
                  <label htmlFor="compare-right-select" className="text-slate-400">
                    Right Panel Modality:
                  </label>
                  <select
                    id="compare-right-select"
                    value={compareModalityId}
                    onChange={(e) =>
                      setCompareModalityId(e.target.value as ModalitySpec["id"])
                    }
                    className="px-2.5 py-1 bg-slate-950 border border-slate-800 rounded-lg text-slate-200 font-mono text-xs"
                  >
                    {MODALITIES.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.shortLabel} — {m.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {renderModalityPanel(activeModSpec, activeModData, "LEFT")}
                {renderModalityPanel(compareModSpec, compareModData, "RIGHT")}
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-7 items-start">
              {/* Left: Calibrated Case-Specific Sensor Imagery (7 cols) */}
              <div className="lg:col-span-7">
                {renderModalityPanel(activeModSpec, activeModData)}
              </div>

              {/* Right: Technical Specifications (5 cols) */}
              <div className="lg:col-span-5">
                <div className="p-6 rounded-xl bg-slate-900/70 border border-slate-800 space-y-4">
                  <div className="border-b border-slate-800 pb-3">
                    <div className="text-xs font-mono text-cyan-400 font-semibold">
                      {activeModSpec.category}
                    </div>
                    <h2 className="text-xl font-bold text-white mt-0.5">
                      {activeModSpec.name}
                    </h2>
                    <div className="text-xs text-slate-400 mt-1">
                      {activeModSpec.instrument}
                    </div>
                  </div>

                  <div className="space-y-3 text-xs">
                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-slate-500 block mb-0.5 font-medium">
                        Physical Quantity &amp; Units
                      </span>
                      <span className="font-semibold text-slate-200">
                        {activeModSpec.physicalQuantity}
                      </span>
                    </div>

                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-slate-500 block mb-0.5 font-medium">
                        Spatial Resolution &amp; Extent
                      </span>
                      <span className="font-semibold text-slate-200">
                        {activeModSpec.resolution}
                      </span>
                    </div>

                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-slate-500 block mb-0.5 font-medium">
                        Spectral Channels / Layers
                      </span>
                      <span className="font-semibold text-slate-200">
                        {activeModSpec.channels}
                      </span>
                    </div>

                    <div className="p-3 rounded-lg bg-cyan-950/20 border border-cyan-900/40">
                      <span className="text-cyan-400 block mb-0.5 font-semibold">
                        Role in TC-GraphFormer
                      </span>
                      <p className="text-slate-300 leading-relaxed">
                        {activeModSpec.keyRole}
                      </p>
                    </div>

                    <div className="p-3 rounded-lg bg-slate-950 border border-slate-800">
                      <span className="text-slate-400 block mb-0.5 font-medium">
                        Missing-Data Mask Handling
                      </span>
                      <p className="text-slate-400 leading-relaxed">
                        {activeModSpec.coverageNote}
                      </p>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* Sensor Availability Matrix for Selected Storm */}
          <div className="p-5 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold text-white">
                  Sensor Availability Matrix — {activeStorm.storm_name} ({activeStorm.storm_id})
                </h3>
                <p className="text-xs text-slate-400 mt-0.5">
                  Full-storm modality coverage across all {activeStorm.availability_summary.total_overpasses} verified overpasses, plus per-fix status for curated observation times.
                </p>
              </div>
              <span className="text-[11px] font-mono text-slate-500">
                Click any row to inspect that overpass
              </span>
            </div>

            {/* Full-storm coverage bars */}
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3 text-xs">
              {(
                [
                  ["IRWIN", activeStorm.availability_summary.ir_count],
                  ["PMW", activeStorm.availability_summary.pmw_count],
                  ["GPROF", activeStorm.availability_summary.gprof_count],
                  ["Ku Radar", activeStorm.availability_summary.radar_count],
                  ["ERA5", activeStorm.availability_summary.era5_count],
                ] as [string, number][]
              ).map(([label, count]) => {
                const pct =
                  activeStorm.availability_summary.total_overpasses > 0
                    ? Math.round(
                        (count / activeStorm.availability_summary.total_overpasses) * 100
                      )
                    : 0;
                return (
                  <div
                    key={label}
                    className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-1.5"
                  >
                    <div className="flex items-center justify-between font-mono">
                      <span className="text-slate-300 font-semibold">{label}</span>
                      <span className={pct < 40 ? "text-amber-400" : "text-cyan-400"}>
                        {pct}%
                      </span>
                    </div>
                    <div className="w-full h-1.5 rounded-full bg-slate-900 overflow-hidden">
                      <div
                        className={cn(
                          "h-full",
                          pct < 40 ? "bg-amber-400" : "bg-cyan-400"
                        )}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <div className="text-[10px] font-mono text-slate-500">
                      {count} / {activeStorm.availability_summary.total_overpasses} fixes
                    </div>
                  </div>
                );
              })}
            </div>

            {/* Curated Overpasses Availability Table */}
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="text-slate-500 border-b border-slate-800 font-mono">
                    <th className="py-2 pr-3">Overpass UTC</th>
                    <th className="py-2 px-2">Instrument</th>
                    <th className="py-2 px-2 text-right">Vmax</th>
                    <th className="py-2 px-2 text-center">IRWIN</th>
                    <th className="py-2 px-2 text-center">PMW</th>
                    <th className="py-2 px-2 text-center">GPROF</th>
                    <th className="py-2 px-2 text-center">Ku Radar</th>
                    <th className="py-2 px-2 text-center">ERA5</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/50 font-mono">
                  {activeStorm.observations.map((obs, idx) => (
                    <tr
                      key={obs.sample_id}
                      onClick={() => setSelectedObsIdx(idx)}
                      className={cn(
                        "cursor-pointer transition-colors",
                        idx === selectedObsIdx
                          ? "bg-cyan-950/30 text-white"
                          : "hover:bg-slate-800/40 text-slate-300"
                      )}
                    >
                      <td className="py-2 pr-3">{formatUtcIso(obs.timestamp_utc)}</td>
                      <td className="py-2 px-2 text-slate-400">
                        {obs.instrument} ({obs.platform})
                      </td>
                      <td className="py-2 px-2 text-right text-cyan-300">
                        {obs.vmax_kt !== null ? `${obs.vmax_kt} kt` : "N/A"}
                      </td>
                      {(["irwin", "pmw", "gprof", "radar", "era5"] as const).map((m) => {
                        const ok = obs.modalities?.[m]?.available;
                        return (
                          <td key={m} className="py-2 px-2 text-center">
                            {ok ? (
                              <span className="text-emerald-400">✓</span>
                            ) : (
                              <span className="text-slate-600">—</span>
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="flex items-start gap-2 text-[11px] text-slate-500 pt-1">
              <Info className="w-3.5 h-3.5 shrink-0 mt-0.5 text-slate-400" />
              <span>
                {caseIndex.provenance_note} Exported visual bundle: {caseIndex.total_png_files} PNGs ({(caseIndex.total_size_kb / 1024).toFixed(2)} MB) covering 5 representative VAL storms across Atlantic, Eastern Pacific, and Western Pacific basins.
              </span>
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export default function SensorExplorerPage() {
  return (
    <Suspense
      fallback={
        <div className="min-h-screen flex items-center justify-center bg-slate-950 text-slate-400">
          Loading Satellite &amp; Sensor Explorer...
        </div>
      }
    >
      <SensorExplorerContent />
    </Suspense>
  );
}
