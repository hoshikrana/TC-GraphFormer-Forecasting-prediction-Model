"use client";

import React, { useState } from "react";
import { Download, Maximize2, Minimize2 } from "lucide-react";
import { cn } from "@/lib/utils";

interface PipelineStage {
  id: string;
  name: string;
  stageNumber: string;
  category: string;
  inputShape: string;
  outputShape: string;
  parameters: string;
  summary: string;
  mechanics: string[];
}

const PIPELINE_STAGES: PipelineStage[] = [
  {
    id: "encoders",
    name: "Modality-Specific Encoders",
    stageNumber: "01",
    category: "2D Spatial Feature Extraction",
    inputShape: "(B, T, C_m, 64, 64) [Radar: 16×32×32]",
    outputShape: "(B, T, d_model, H', W')",
    parameters: "~1.12M params (5 stems)",
    summary:
      "Five independent convolutional stems ingesting storm-centered 64×64 tensors resampled from native TC-PRIMED swaths (and 16×32×32 3D radar CAPPI volumes).",
    mechanics: [
      "IR Encoder: 1 channel (10.8 µm brightness temperature) through Conv7×7 stem and residual blocks with GELU.",
      "PMW Encoder: 4 channels (19H, 19V, 37H, 89V GHz) extracting inner-core convective scattering features.",
      "GPROF Encoder: 4 channels (surface rain rate, convective precipitation, liquid and ice water paths).",
      "Radar Encoder: 1 channel (Ku 3D CAPPI volumetric reflectivity) with mask-aware zero preservation.",
      "Env Encoder: 6 channels (ERA5 deep-layer shear, SST, 700 hPa RH, 200 hPa divergence, MSLP).",
    ],
  },
  {
    id: "polar_pooling",
    name: "Polar Sector Pooling",
    stageNumber: "02",
    category: "Physical Coordinate Discretization",
    inputShape: "(B, T, d_model, H', W')",
    outputShape: "(B, T, 16, d_model)",
    parameters: "~66K params",
    summary:
      "Maps Cartesian feature grids into 16 storm-centered physical polar sectors aligned with cyclone vortex geometry.",
    mechanics: [
      "4 concentric radial rings: [0–50 km] eye, [50–150 km] eyewall, [150–300 km] inner rainbands, [300–500 km] outer circulation.",
      "4 azimuthal quadrants per ring: Northeast (NE), Southeast (SE), Southwest (SW), Northwest (NW).",
      "Valid area-weighted pooling masks out sectors with < 5% valid sensor swath coverage.",
      "Projects each sector representation into a unified d_model = 128 embedding.",
    ],
  },
  {
    id: "cross_modal_fusion",
    name: "Mask-Aware Cross-Modal Fusion",
    stageNumber: "03",
    category: "Multi-Modal Token Attention",
    inputShape: "(B, T, 80, d_model)",
    outputShape: "(B, T, 80, d_model)",
    parameters: "~395K params (2 layers, 4 heads)",
    summary:
      "Cross-attends across all 5 modalities (80 tokens total) with hard binary masking for missing sensors and partial swaths.",
    mechanics: [
      "Constructs 80 tokens per time frame: 5 modalities × 16 polar sectors.",
      "Injects learnable modality embeddings and polar geometric positional encodings.",
      "Mask-aware scaled dot-product attention prevents absent sensors (e.g., Ku radar absent in ~93% of fixes) from leaking spurious activations.",
      "Stochastic depth and modality dropout during training regularize cross-sensor dependencies.",
    ],
  },
  {
    id: "spatial_graph",
    name: "Polar Spatial Graph Network",
    stageNumber: "04",
    category: "Topological Vortex Message Passing",
    inputShape: "(B, T, 16, d_model)",
    outputShape: "(B, T, d_model)",
    parameters: "~420K params (2 MPNN layers)",
    summary:
      "Propagates vortex structural context across 16 polar nodes connected by 8D geometric and cyclonic edge attributes.",
    mechanics: [
      "Aggregates 80 fused modality tokens into 16 unified polar graph nodes.",
      "8-dimensional edge attributes encode radial offset (dr), azimuthal angle (dtheta), Coriolis parameter (f), and tangential alignment.",
      "Edge-conditioned message passing couples eye, eyewall, rainband, and outer-core nodes.",
      "Attention readout pools the 16 spatial nodes into one state vector per overpass.",
    ],
  },
  {
    id: "temporal_transformer",
    name: "Continuous-Time Causal Transformer",
    stageNumber: "05",
    category: "Causal History & Trend Modeling",
    inputShape: "(B, T ≤ 4, d_model)",
    outputShape: "(B, d_model)",
    parameters: "~395K params (2 layers, 4 heads)",
    summary:
      "Models temporal evolution across up to 4 historical overpasses spanning ≤ 72 hours using continuous-time elapsed intervals.",
    mechanics: [
      "Handles irregular satellite revisit times (1–24 hours) via continuous-time relative encodings from elapsed dt in hours.",
      "Lower-triangular causal mask enforces zero future information leakage.",
      "Captures multi-overpass convective bursts, structural symmetrization, and shear trends.",
      "Single-seed ablation confirms temporal attention is the most critical architectural module (+1.08 loss penalty when removed).",
    ],
  },
  {
    id: "task_heads",
    name: "Six Multi-Task Prediction Heads",
    stageNumber: "06",
    category: "Multi-Task Specialized MLPs",
    inputShape: "(B, d_model)",
    outputShape: "6 Task Outputs",
    parameters: "~580K params",
    summary:
      "Simultaneously outputs 6 physical, categorical, and kinematic predictions in one forward pass.",
    mechanics: [
      "Head 1 (Current Wind): 2-layer MLP → Vmax (kt) [Smooth L1 Loss].",
      "Head 2 (Current Pressure): 2-layer MLP → Pmin (hPa) at +0h [Smooth L1 Loss].",
      "Head 3 (Development Stage): Linear classifier → 5-class WMO stage logits (TD, TS, HU/TY, EX, DB/LO/WV) [Cross-Entropy].",
      "Head 4 (Intensity Change ΔV): Multi-horizon MLP → +6h, +12h, +18h, +24h kt offsets [Smooth L1 Loss].",
      "Head 5 (Rapid Intensification): 2-layer MLP → uncalibrated +24h RI score (ΔV ≥ 30 kt) [BCE pos_weight=18.10].",
      "Head 6 (Track Displacement): Multi-horizon MLP → 4 × (dx, dy) km tangent-plane offsets [Huber Loss].",
    ],
  },
];

export default function ArchitecturePage() {
  const [activeStageId, setActiveStageId] = useState<string>("encoders");
  const [isDiagramExpanded, setIsDiagramExpanded] = useState<boolean>(false);

  const activeStage =
    PIPELINE_STAGES.find((s) => s.id === activeStageId) || PIPELINE_STAGES[0];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 w-full flex-1 flex flex-col space-y-6">
      {/* Compact Header */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-4 border-b border-[#263545] pb-4">
        <div>
          <div className="text-xs font-mono text-[#4CA6A2] uppercase tracking-wider mb-1">
            Neural Architecture Specification
          </div>
          <h1 className="text-2xl sm:text-3xl font-semibold text-[#E7EDF3] tracking-tight">
            Two-Tower Spatiotemporal Architecture
          </h1>
          <p className="text-xs sm:text-sm text-[#8D9BA8] mt-1 max-w-3xl">
            Verified directly from{" "}
            <code className="text-[#E7EDF3] font-mono">src/models/tc_graphformer.py</code> ·{" "}
            <span className="font-mono text-[#E7EDF3]">2,977,797 Parameters</span> · S24 Recipe (lr=3e-4, wd=1e-4, cosine T_max=24).
          </p>
        </div>

        <a
          href="/images/tc_graphformer_architecture.pdf"
          download="tc_graphformer_architecture.pdf"
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#17212C] hover:bg-[#1D2936] text-[#E7EDF3] font-medium text-xs border border-[#263545] hover:border-[#4CA6A2] transition-colors self-start md:self-auto whitespace-nowrap"
        >
          <Download className="w-3.5 h-3.5 text-[#4CA6A2]" />
          <span>Download Vector PDF</span>
        </a>
      </div>

      {/* Main Split Workspace: Left = Natural-Aspect Portrait Schematic, Right = Stage & Tensor Inspector */}
      <div
        className={cn(
          "grid gap-6 items-start",
          isDiagramExpanded ? "grid-cols-1" : "grid-cols-1 lg:grid-cols-12"
        )}
      >
        {/* Architecture Schematic Panel */}
        <div
          className={cn(
            "rounded-lg border border-[#263545] bg-[#17212C] overflow-hidden",
            isDiagramExpanded ? "col-span-1" : "lg:col-span-5"
          )}
        >
          <div className="px-4 py-2.5 border-b border-[#263545] bg-[#131D27] flex items-center justify-between gap-2 text-xs">
            <span className="font-semibold text-[#E7EDF3]">
              End-to-End Computational Graph
            </span>
            <button
              type="button"
              onClick={() => setIsDiagramExpanded(!isDiagramExpanded)}
              className="inline-flex items-center gap-1.5 text-xs text-[#8D9BA8] hover:text-[#E7EDF3] transition-colors"
            >
              {isDiagramExpanded ? (
                <>
                  <Minimize2 className="w-3.5 h-3.5" />
                  <span>Compact View</span>
                </>
              ) : (
                <>
                  <Maximize2 className="w-3.5 h-3.5" />
                  <span>Expand Full Width</span>
                </>
              )}
            </button>
          </div>

          <div className="bg-[#0D141C] p-3 flex items-center justify-center overflow-auto">
            <div
              className={cn(
                "bg-[#F3F6F9] rounded border border-[#263545] p-2 flex items-center justify-center",
                isDiagramExpanded ? "max-w-4xl w-full" : "w-full max-w-[440px]"
              )}
            >
              <img
                src="/images/tc_graphformer_architecture.png"
                alt="TC-GraphFormer Two-Tower Multi-Modal Architecture Diagram"
                className={cn(
                  "w-full h-auto object-contain",
                  isDiagramExpanded ? "max-h-[1400px]" : "max-h-[700px]"
                )}
              />
            </div>
          </div>

          <div className="px-4 py-2.5 border-t border-[#263545] bg-[#131D27] text-[11px] text-[#8D9BA8] flex items-center justify-between gap-2">
            <span>Publication schematic matching inspected PyTorch modules.</span>
            <span className="font-mono text-[#E7EDF3] shrink-0">2,977,797 params</span>
          </div>
        </div>

        {/* Interactive Stage & Tensor Dimension Inspector */}
        <div
          className={cn(
            "space-y-4",
            isDiagramExpanded ? "col-span-1" : "lg:col-span-7"
          )}
        >
          <div>
            <h2 className="text-base font-semibold text-[#E7EDF3]">
              Pipeline Stage &amp; Tensor Dimension Inspector
            </h2>
            <p className="text-xs text-[#8D9BA8] mt-0.5">
              Select any stage to inspect tensor dimensions, parameter budgets, and mathematical
              operations.
            </p>
          </div>

          {/* Stage Selector Grid */}
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-2">
            {PIPELINE_STAGES.map((stage) => {
              const isActive = stage.id === activeStageId;
              return (
                <button
                  type="button"
                  key={stage.id}
                  onClick={() => setActiveStageId(stage.id)}
                  className={cn(
                    "p-3 rounded-lg border text-left transition-colors",
                    isActive
                      ? "bg-[#17212C] border-[#4CA6A2] text-[#E7EDF3]"
                      : "bg-[#131D27] border-[#263545] text-[#8D9BA8] hover:bg-[#17212C] hover:text-[#E7EDF3]"
                  )}
                >
                  <div className="text-[10px] font-mono text-[#4CA6A2] font-semibold">
                    STAGE {stage.stageNumber}
                  </div>
                  <div className="text-xs font-semibold mt-0.5 truncate text-[#E7EDF3]">
                    {stage.name}
                  </div>
                  <div className="text-[10px] font-mono text-[#8D9BA8] mt-0.5 truncate">
                    {stage.inputShape}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Active Stage Specification Card */}
          <div className="p-5 rounded-lg bg-[#17212C] border border-[#263545] space-y-5">
            <div className="border-b border-[#263545] pb-4 space-y-3">
              <div>
                <div className="text-[11px] font-mono text-[#4CA6A2] uppercase">
                  Stage {activeStage.stageNumber} · {activeStage.category}
                </div>
                <h3 className="text-xl font-semibold text-[#E7EDF3] mt-0.5">
                  {activeStage.name}
                </h3>
                <p className="text-xs text-[#8D9BA8] mt-1 leading-relaxed">
                  {activeStage.summary}
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 font-mono text-xs">
                <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                  <span className="text-[#8D9BA8] block text-[10px]">Parameters</span>
                  <span className="font-semibold text-[#4CA6A2]">{activeStage.parameters}</span>
                </div>
                <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                  <span className="text-[#8D9BA8] block text-[10px]">Input Tensor</span>
                  <span className="text-[#E7EDF3] break-all">{activeStage.inputShape}</span>
                </div>
                <div className="p-2.5 rounded bg-[#0D141C] border border-[#263545]">
                  <span className="text-[#8D9BA8] block text-[10px]">Output Tensor</span>
                  <span className="font-semibold text-[#6EA8CE] break-all">
                    {activeStage.outputShape}
                  </span>
                </div>
              </div>
            </div>

            <div className="space-y-2.5">
              <h4 className="text-[11px] font-mono text-[#8D9BA8] uppercase tracking-wider">
                Algorithmic &amp; Physical Mechanics
              </h4>
              <ul className="space-y-2">
                {activeStage.mechanics.map((mech, idx) => (
                  <li
                    key={idx}
                    className="p-3 rounded bg-[#0D141C] border border-[#263545] text-xs text-[#B8C5D1] leading-relaxed flex items-start gap-2.5"
                  >
                    <span className="font-mono text-[10px] text-[#4CA6A2] mt-0.5 shrink-0">
                      0{idx + 1}
                    </span>
                    <span>{mech}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
