"use client";

import React, { useEffect, useState, useMemo, Suspense } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Columns2, Maximize2, ArrowRight } from "lucide-react";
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
    <div className="rounded-lg border border-[#263545] bg-[#17212C] overflow-hidden flex flex-col">
      <div className="px-4 py-2.5 border-b border-[#263545] bg-[#131D27] flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-2">
          {panelLabel && (
            <span className="px-1.5 py-0.5 rounded bg-[#0D141C] border border-[#263545] text-[#8D9BA8] font-mono text-[10px]">
              {panelLabel}
            </span>
          )}
          <span className="font-semibold text-[#E7EDF3]">{spec.name}</span>
        </div>
        {data?.available ? (
          <span className="text-[11px] font-mono text-[#4CA6A2] tabular-nums">
            Observed ({data.valid_coverage_pct}% box coverage)
          </span>
        ) : (
          <span className="text-[11px] font-mono text-[#D99B4E]">Not observed</span>
        )}
      </div>

      <div className="relative w-full min-h-[320px] sm:min-h-[360px] bg-[#0B1118] flex items-center justify-center p-3">
        {data?.available && data.image_url ? (
          <img
            src={data.image_url}
            alt={`${spec.name} calibrated observation for ${activeStorm?.storm_name} (${activeObs?.timestamp_utc})`}
            className="max-h-[390px] w-auto object-contain rounded"
          />
        ) : (
          <div className="max-w-md text-center p-5 rounded-lg bg-[#17212C] border border-[#263545] space-y-2">
            <div className="text-sm font-semibold text-[#D99B4E]">
              {spec.shortLabel}: Not observed
            </div>
            <p className="text-xs text-[#8D9BA8] leading-relaxed">
              {data?.reason ||
                "This sensor did not observe the cyclone during the selected overpass. Missing swaths are represented with binary zero-masks in TC-GraphFormer and are never fabricated."}
            </p>
          </div>
        )}
      </div>

      {/* Physical Provenance & Colorbar Metadata Footer */}
      <div className="px-4 py-3 border-t border-[#263545] bg-[#131D27] text-[11px] text-[#8D9BA8] space-y-1">
        {data?.available ? (
          <>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span>
                <strong className="text-[#E7EDF3] font-medium">Variable:</strong>{" "}
                <code className="text-[#6EA8CE] font-mono">{data.variable}</code> ({data.units})
              </span>
              <span className="font-mono text-[#E7EDF3] tabular-nums">
                Range: {data.value_min} – {data.value_max}
                {data.mean_sst_c !== undefined && data.mean_sst_c !== null
                  ? ` · Mean SST ${data.mean_sst_c}°C`
                  : ""}
              </span>
            </div>
            <div>
              <strong className="text-[#E7EDF3] font-medium">Extent &amp; Mask:</strong>{" "}
              {data.spatial_extent} ·{" "}
              <strong className="text-[#E7EDF3] font-medium">Colormap:</strong>{" "}
              {data.colormap_label}
            </div>
            <div className="font-mono text-[10px] text-[#8D9BA8] truncate">
              NetCDF Provenance: {data.provenance}
            </div>
          </>
        ) : (
          <div>
            <strong className="text-[#E7EDF3] font-medium">Missing-Data Policy:</strong> Unobserved
            modalities receive an explicit zero validity mask token inside TC-GraphFormer.
          </div>
        )}
      </div>
    </div>
  );

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 w-full flex-1 flex flex-col space-y-5">
      {/* Compact Header */}
      <div className="border-b border-[#263545] pb-4">
        <div className="text-xs font-mono text-[#4CA6A2] uppercase tracking-wider mb-1">
          Case-Specific Multi-Sensor Observation Explorer
        </div>
        <h1 className="text-2xl sm:text-3xl font-semibold text-[#E7EDF3] tracking-tight">
          Satellite &amp; Environmental Sensor Modalities
        </h1>
        <p className="text-xs sm:text-sm text-[#8D9BA8] mt-1 max-w-3xl">
          Calibrated physical observations (K, mm/hr, dBZ, kg/m², hPa) rendered directly from
          processed NOAA TC-PRIMED NetCDF-4 validation containers — preserving out-of-swath hatched
          masks and explicit &ldquo;Not observed&rdquo; radar states.
        </p>
      </div>

      {loading ? (
        <div className="py-16 text-center text-[#8D9BA8] text-sm">
          Loading case-specific multi-sensor observation index...
        </div>
      ) : !caseIndex || !activeStorm || !activeObs ? (
        <div className="p-5 rounded-lg bg-[#17212C] border border-[#D99B4E]/50 text-[#D99B4E] text-sm">
          Case-specific sensor imagery index not found. Run{" "}
          <code>python scripts/export_case_sensor_imagery.py</code> to generate calibrated assets.
        </div>
      ) : (
        <>
          {/* Compact Control Toolbar */}
          <div className="p-4 rounded-lg bg-[#17212C] border border-[#263545] space-y-3">
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-3 items-end">
              <div className="lg:col-span-4">
                <label
                  htmlFor="sensor-storm-select"
                  className="block text-[11px] font-mono text-[#8D9BA8] mb-1"
                >
                  Validation Storm ({caseIndex.storms.length} curated cases)
                </label>
                <select
                  id="sensor-storm-select"
                  value={activeStorm.storm_id}
                  onChange={(e) => {
                    setSelectedStormId(e.target.value);
                    setSelectedObsIdx(0);
                  }}
                  className="w-full px-3 py-2 bg-[#0D141C] border border-[#263545] rounded-md text-xs text-[#E7EDF3] focus:outline-none focus:border-[#4CA6A2] font-medium"
                >
                  {caseIndex.storms.map((st) => (
                    <option key={st.storm_id} value={st.storm_id}>
                      {st.storm_name} ({st.storm_id}) — {st.season} {st.basin} (
                      {st.availability_summary.radar_count} radar fixes)
                    </option>
                  ))}
                </select>
              </div>

              <div className="lg:col-span-5">
                <label
                  htmlFor="sensor-obs-select"
                  className="block text-[11px] font-mono text-[#8D9BA8] mb-1"
                >
                  Verified Overpass Timestamp ({activeStorm.observations.length} fixes)
                </label>
                <select
                  id="sensor-obs-select"
                  value={selectedObsIdx}
                  onChange={(e) => setSelectedObsIdx(Number(e.target.value))}
                  className="w-full px-3 py-2 bg-[#0D141C] border border-[#263545] rounded-md text-xs font-mono text-[#E7EDF3] focus:outline-none focus:border-[#4CA6A2]"
                >
                  {activeStorm.observations.map((obs, idx) => {
                    const hasRad = obs.modalities?.radar?.available;
                    return (
                      <option key={obs.sample_id} value={idx}>
                        [{idx + 1}] {formatUtcIso(obs.timestamp_utc)} | {obs.instrument} (
                        {obs.platform}) | Vmax: {obs.vmax_kt ?? "N/A"} kt |{" "}
                        {hasRad ? "Radar: YES" : "Radar: Not observed"}
                      </option>
                    );
                  })}
                </select>
              </div>

              <div className="lg:col-span-3 flex flex-wrap items-center lg:justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setCompareMode((v) => !v)}
                  className={cn(
                    "px-3 py-2 rounded-md border text-xs font-medium inline-flex items-center gap-1.5 transition-colors",
                    compareMode
                      ? "bg-[#4CA6A2] text-[#0D141C] border-[#4CA6A2] font-semibold"
                      : "bg-[#0D141C] hover:bg-[#1D2936] text-[#E7EDF3] border-[#263545]"
                  )}
                >
                  {compareMode ? (
                    <>
                      <Maximize2 className="w-3.5 h-3.5" />
                      <span>Single View</span>
                    </>
                  ) : (
                    <>
                      <Columns2 className="w-3.5 h-3.5 text-[#4CA6A2]" />
                      <span>Side-by-Side</span>
                    </>
                  )}
                </button>

                <Link
                  href={`/forecast/?storm=${activeStorm.storm_id}&sample=${activeObs.sample_id}`}
                  className="px-3 py-2 rounded-md bg-[#0D141C] hover:bg-[#1D2936] border border-[#263545] hover:border-[#4CA6A2] text-[#4CA6A2] text-xs font-medium inline-flex items-center gap-1"
                >
                  <span>Forecast</span>
                  <ArrowRight className="w-3 h-3" />
                </Link>
              </div>
            </div>

            {/* Selected Overpass Context Strip */}
            <div className="pt-2.5 border-t border-[#263545] flex flex-wrap items-center justify-between gap-2 text-xs text-[#8D9BA8]">
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono tabular-nums">
                <span className="text-[#E7EDF3]">{formatUtcIso(activeObs.timestamp_utc)}</span>
                <span>·</span>
                <span>
                  {activeObs.instrument} ({activeObs.platform})
                </span>
                <span>·</span>
                <span>
                  Vmax:{" "}
                  <strong className="text-[#E7EDF3]">
                    {activeObs.vmax_kt !== null ? `${activeObs.vmax_kt} kt` : "N/A"}
                  </strong>
                </span>
                <span>·</span>
                <span>
                  Pmin:{" "}
                  <strong className="text-[#6EA8CE]">
                    {activeObs.pmin_hpa !== null ? `${activeObs.pmin_hpa} hPa` : "N/A"}
                  </strong>
                </span>
              </div>
              <span className="text-[11px] font-mono text-[#8D9BA8]">{activeObs.sample_id}</span>
            </div>
          </div>

          {/* Modality Selector Tabs */}
          <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
            {MODALITIES.map((mod) => {
              const isActive = mod.id === activeModalityId;
              const isAvail = Boolean(activeObs.modalities?.[mod.id]?.available);
              return (
                <button
                  type="button"
                  key={mod.id}
                  onClick={() => setActiveModalityId(mod.id)}
                  className={cn(
                    "p-3 rounded-lg border text-left transition-colors",
                    isActive
                      ? "bg-[#17212C] border-[#4CA6A2] text-[#E7EDF3]"
                      : "bg-[#131D27] border-[#263545] text-[#8D9BA8] hover:bg-[#17212C] hover:text-[#E7EDF3]"
                  )}
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[11px] font-mono text-[#4CA6A2] uppercase font-semibold">
                      {mod.shortLabel}
                    </span>
                    <span
                      className={cn(
                        "text-[10px] font-mono px-1.5 py-0.5 rounded",
                        isAvail
                          ? "bg-[#0D141C] text-[#4CA6A2] border border-[#263545]"
                          : "bg-[#0D141C] text-[#D99B4E] border border-[#263545]"
                      )}
                    >
                      {isAvail ? "OBS" : "N/O"}
                    </span>
                  </div>
                  <div className="text-xs font-semibold text-[#E7EDF3] mt-1 truncate">
                    {mod.name.split(" ")[0]}
                  </div>
                  <div className="text-[11px] text-[#8D9BA8] mt-0.5 truncate">{mod.category}</div>
                </button>
              );
            })}
          </div>

          {/* Primary Visualization Area */}
          {compareMode ? (
            <div className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-3 px-4 py-2.5 rounded-lg bg-[#17212C] border border-[#263545] text-xs">
                <span className="font-semibold text-[#E7EDF3]">
                  Side-by-Side Physical Comparison ({activeStorm.storm_name} ·{" "}
                  {formatUtcIso(activeObs.timestamp_utc)})
                </span>
                <div className="flex items-center gap-2">
                  <label htmlFor="compare-right-select" className="text-[#8D9BA8]">
                    Right Panel:
                  </label>
                  <select
                    id="compare-right-select"
                    value={compareModalityId}
                    onChange={(e) =>
                      setCompareModalityId(e.target.value as ModalitySpec["id"])
                    }
                    className="px-2.5 py-1 bg-[#0D141C] border border-[#263545] rounded-md text-[#E7EDF3] font-mono text-xs"
                  >
                    {MODALITIES.map((m) => (
                      <option key={m.id} value={m.id}>
                        {m.shortLabel} — {m.name}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                {renderModalityPanel(activeModSpec, activeModData, "LEFT")}
                {renderModalityPanel(compareModSpec, compareModData, "RIGHT")}
              </div>
            </div>
          ) : (
            <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
              <div className="lg:col-span-7">
                {renderModalityPanel(activeModSpec, activeModData)}
              </div>

              <div className="lg:col-span-5">
                <div className="p-5 rounded-lg bg-[#17212C] border border-[#263545] space-y-3.5">
                  <div className="border-b border-[#263545] pb-3">
                    <div className="text-[11px] font-mono text-[#4CA6A2] uppercase">
                      {activeModSpec.category}
                    </div>
                    <h2 className="text-lg font-semibold text-[#E7EDF3] mt-0.5">
                      {activeModSpec.name}
                    </h2>
                    <div className="text-xs text-[#8D9BA8] mt-0.5">{activeModSpec.instrument}</div>
                  </div>

                  <dl className="space-y-2.5 text-xs">
                    <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                      <dt className="text-[#8D9BA8] text-[11px]">Physical Quantity &amp; Units</dt>
                      <dd className="font-medium text-[#E7EDF3] mt-0.5">
                        {activeModSpec.physicalQuantity}
                      </dd>
                    </div>
                    <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                      <dt className="text-[#8D9BA8] text-[11px]">Spatial Resolution &amp; Extent</dt>
                      <dd className="font-medium text-[#E7EDF3] mt-0.5">
                        {activeModSpec.resolution}
                      </dd>
                    </div>
                    <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                      <dt className="text-[#8D9BA8] text-[11px]">Spectral Channels / Layers</dt>
                      <dd className="font-medium text-[#E7EDF3] mt-0.5">{activeModSpec.channels}</dd>
                    </div>
                    <div className="p-2.5 rounded bg-[#131D27] border border-[#4CA6A2]/40">
                      <dt className="text-[#4CA6A2] text-[11px] font-medium">
                        Role in TC-GraphFormer
                      </dt>
                      <dd className="text-[#B8C5D1] mt-0.5 leading-relaxed">
                        {activeModSpec.keyRole}
                      </dd>
                    </div>
                    <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                      <dt className="text-[#8D9BA8] text-[11px]">Missing-Data Mask Handling</dt>
                      <dd className="text-[#8D9BA8] mt-0.5 leading-relaxed">
                        {activeModSpec.coverageNote}
                      </dd>
                    </div>
                  </dl>
                </div>
              </div>
            </div>
          )}

          {/* Sensor Availability Matrix */}
          <div className="p-5 rounded-lg bg-[#17212C] border border-[#263545] space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-semibold text-[#E7EDF3]">
                  Sensor Availability Matrix — {activeStorm.storm_name} ({activeStorm.storm_id})
                </h3>
                <p className="text-xs text-[#8D9BA8] mt-0.5">
                  Full-storm modality coverage across all{" "}
                  {activeStorm.availability_summary.total_overpasses} verified overpasses; click
                  any curated fix below to inspect.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-2 sm:grid-cols-5 gap-2.5 text-xs">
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
                    className="p-3 rounded bg-[#0D141C] border border-[#263545] space-y-1.5"
                  >
                    <div className="flex items-center justify-between font-mono tabular-nums">
                      <span className="text-[#E7EDF3] font-medium">{label}</span>
                      <span className={pct < 40 ? "text-[#D99B4E]" : "text-[#4CA6A2]"}>
                        {pct}%
                      </span>
                    </div>
                    <div className="w-full h-1.5 rounded-full bg-[#1D2936] overflow-hidden">
                      <div
                        className={cn("h-full", pct < 40 ? "bg-[#D99B4E]" : "bg-[#4CA6A2]")}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                    <div className="text-[10px] font-mono text-[#8D9BA8] tabular-nums">
                      {count} / {activeStorm.availability_summary.total_overpasses} fixes
                    </div>
                  </div>
                );
              })}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead>
                  <tr className="text-[#8D9BA8] border-b border-[#263545] font-mono">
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
                <tbody className="divide-y divide-[#263545]/60 font-mono tabular-nums">
                  {activeStorm.observations.map((obs, idx) => (
                    <tr
                      key={obs.sample_id}
                      onClick={() => setSelectedObsIdx(idx)}
                      className={cn(
                        "cursor-pointer transition-colors",
                        idx === selectedObsIdx
                          ? "bg-[#4CA6A2]/15 text-[#E7EDF3]"
                          : "hover:bg-[#1D2936]/60 text-[#B8C5D1]"
                      )}
                    >
                      <td className="py-2 pr-3 whitespace-nowrap">
                        {formatUtcIso(obs.timestamp_utc)}
                      </td>
                      <td className="py-2 px-2 text-[#8D9BA8] whitespace-nowrap">
                        {obs.instrument} ({obs.platform})
                      </td>
                      <td className="py-2 px-2 text-right text-[#E7EDF3]">
                        {obs.vmax_kt !== null ? `${obs.vmax_kt} kt` : "N/A"}
                      </td>
                      {(["irwin", "pmw", "gprof", "radar", "era5"] as const).map((m) => {
                        const ok = obs.modalities?.[m]?.available;
                        return (
                          <td key={m} className="py-2 px-2 text-center">
                            {ok ? (
                              <span className="text-[#4CA6A2]">✓</span>
                            ) : (
                              <span className="text-[#54667A]">—</span>
                            )}
                          </td>
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <p className="text-[11px] text-[#8D9BA8] pt-1">
              {caseIndex.provenance_note} Exported visual bundle: {caseIndex.total_png_files} PNGs (
              {(caseIndex.total_size_kb / 1024).toFixed(2)} MB) covering 5 representative VAL
              storms across Atlantic, Eastern Pacific, and Western Pacific basins.
            </p>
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
        <div className="min-h-screen flex items-center justify-center bg-[#0D141C] text-[#8D9BA8]">
          Loading Satellite &amp; Sensor Explorer...
        </div>
      }
    >
      <SensorExplorerContent />
    </Suspense>
  );
}
