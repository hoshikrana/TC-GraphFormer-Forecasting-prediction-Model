"use client";

import React, { useState } from "react";
import Link from "next/link";
import {
  Cpu,
  Layers,
  Network,
  Clock,
  Activity,
  Download,
  ExternalLink,
  ChevronRight,
  Maximize2,
  Minimize2,
  Eye,
  CheckCircle2,
  FileText,
} from "lucide-react";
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
    parameters: "~1.12M params (across 5 stems)",
    summary: "Five independent convolutional stems ingesting storm-centered 64×64 tensors resampled from native TC-PRIMED swaths (and 16×32×32 3D radar CAPPI volumes).",
    mechanics: [
      "IR Encoder: 1 channel (10.8 µm brightness temp) -> Conv7x7 stem -> 3 Residual stages with GELU.",
      "PMW Encoder: 4 channels (19H, 19V, 37H, 89V GHz) -> Dual-band multi-scale feature extractor.",
      "GPROF Encoder: 4 channels (Rain rate, total precipitable water, liquid/ice paths).",
      "Radar Encoder: 1 channel (Ku 3D CAPPI composite) -> Mask-aware conv stem with zero-preservation.",
      "Env Encoder: 6 channels (ERA5 shear vector, SST, 700 hPa RH, 200 hPa divergence).",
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
    summary: "Maps Cartesian feature maps into 16 storm-centered physical polar sectors matching cyclone atmospheric dynamics.",
    mechanics: [
      "Discretizes cyclone vortex into 4 concentric radial rings: [0–50 km] eye, [50–150 km] eyewall, [150–300 km] inner rainbands, [300–500 km] outer circulation.",
      "Subdivides each radial ring into 4 azimuthal quadrants: Northeast (NE), Southeast (SE), Southwest (SW), Northwest (NW).",
      "Computes valid area-weighted pooling: sectors with < 5% valid sensor coverage are masked out.",
      "Projects each sector feature map into a unified d_model = 128 dimensional representation.",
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
    summary: "Cross-attends across all 5 modalities (80 tokens total) with hard masking for missing sensors and partial swaths.",
    mechanics: [
      "Constructs 80 tokens per time frame: 5 modalities x 16 polar sectors.",
      "Injects learnable modality type embeddings + polar coordinate positional encodings.",
      "Applies mask-aware scaled dot-product attention: absent sensors (e.g. Ku radar missing in 93% of overpasses) are strictly zeroed out.",
      "Stochastic Depth (DropPath) and modality dropout during training enforce cross-sensor resilience.",
    ],
  },
  {
    id: "spatial_graph",
    name: "Polar Spatial Graph Network",
    stageNumber: "04",
    category: "Topological Vortex Message Passing",
    inputShape: "(B, T, 16, d_model)",
    outputShape: "(B, T, d_model) (readout)",
    parameters: "~420K params (2 MPNN layers)",
    summary: "Simulates cyclonic vortex circulation via edge-conditioned graph attention over 16 polar nodes connected by 8D physical edges.",
    mechanics: [
      "Spatial Node Aggregator: projects 80 fused multimodal tokens into 16 unified polar graph nodes via MLP.",
      "Graph Edges: 8-dimensional geometric edge attributes encoding radial separation (dr), azimuthal angle (dtheta), Coriolis parameter (f), and cyclonic tangential alignment.",
      "Edge-Conditioned Message Passing: nodes communicate along the physical cyclonic tangential wind vector.",
      "Global Readout: multi-head attention pooling aggregates 16 nodes into a single comprehensive spatial representation per overpass.",
    ],
  },
  {
    id: "temporal_transformer",
    name: "Continuous-Time Causal Transformer",
    stageNumber: "05",
    category: "Causal History & Trend Modeling",
    inputShape: "(B, T <= 4, d_model)",
    outputShape: "(B, d_model)",
    parameters: "~395K params (2 layers, 4 heads)",
    summary: "Models temporal vortex evolution over up to 4 historical overpasses spanning <= 72 hours using continuous-time elapsed intervals.",
    mechanics: [
      "Handles irregular satellite revisit intervals (1 to 24 hours between fixes) via continuous-time rotary/relative positional encodings based on dt in hours.",
      "Strictly causal lower-triangular attention mask guarantees zero future information leakage.",
      "Aggregates multi-day vortex structural trends, core convective bursts, and environmental shear trajectories.",
      "Extracts the final contextualized state vector for multi-task prediction.",
    ],
  },
  {
    id: "task_heads",
    name: "Six Multi-Task Prediction Heads",
    stageNumber: "06",
    category: "Multi-Task Specialized MLPs",
    inputShape: "(B, d_model)",
    outputShape: "6 Task Outputs (Continuous & Discrete)",
    parameters: "~580K params",
    summary: "Simultaneously outputs 6 physical and diagnostic predictions in a single forward pass without task interference.",
    mechanics: [
      "Head 1 (Current Wind): 2-layer MLP -> Vmax (kt) [Smooth L1 Loss].",
      "Head 2 (Current Pressure): 2-layer MLP -> Pmin (hPa) [Smooth L1 Loss].",
      "Head 3 (Development Stage): Linear classifier -> 10-class stage logits [Cross-Entropy Loss].",
      "Head 4 (Intensity Change dV): Multi-horizon MLP -> 4 values (+6, +12, +18, +24h) [Smooth L1 Loss].",
      "Head 5 (Rapid Intensification): 2-layer MLP -> RI probability logit (+24h dV >= 30 kt) [BCE Loss with pos_weight=18.10].",
      "Head 6 (Track Displacement): Multi-horizon MLP -> 4 x (dx, dy) tangent-plane km displacements [Huber Loss].",
    ],
  },
];

export default function ArchitecturePage() {
  const [activeStageId, setActiveStageId] = useState<string>("encoders");
  const [isDiagramExpanded, setIsDiagramExpanded] = useState<boolean>(false);

  const activeStage = PIPELINE_STAGES.find((s) => s.id === activeStageId) || PIPELINE_STAGES[0];

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full flex-1 flex flex-col space-y-8">
      {/* Header */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-6">
        <div>
          <div className="flex items-center gap-2 text-xs font-semibold text-cyan-400 uppercase tracking-wider mb-1">
            <Cpu className="w-4 h-4" />
            <span>Neural Architecture Specification</span>
          </div>
          <h1 className="text-3xl font-bold text-white tracking-tight">
            Two-Tower Spatiotemporal Architecture
          </h1>
          <p className="text-sm text-slate-400 mt-1 max-w-3xl">
            Inspected directly from <code className="text-cyan-300 font-mono">src/models/tc_graphformer.py</code>. Explores the 2.98M parameter pipeline from raw multi-sensor swaths through polar graph convolutions and causal temporal Transformers to 6 prediction heads.
          </p>
        </div>

        {/* Action Button: Download Vector Architecture PDF */}
        <a
          href="/images/tc_graphformer_architecture.pdf"
          download="tc_graphformer_architecture.pdf"
          className="inline-flex items-center gap-2 px-4 py-2.5 rounded-xl bg-slate-800 hover:bg-slate-700 text-white font-medium text-xs border border-slate-700 transition-colors shadow-sm self-start md:self-auto"
        >
          <Download className="w-4 h-4 text-cyan-400" />
          <span>Download Publication PDF (Vector)</span>
        </a>
      </div>

      {/* Main Diagram Viewer Card */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/80 overflow-hidden shadow-2xl">
        <div className="p-4 border-b border-slate-800/80 bg-slate-950/80 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <span className="w-2.5 h-2.5 rounded-full bg-cyan-400 animate-pulse" />
            <span className="text-xs font-semibold text-slate-200">
              Complete End-to-End Computational Graph
            </span>
            <span className="text-slate-500 text-xs">|</span>
            <span className="text-xs font-mono text-cyan-400">2,977,797 Parameters</span>
          </div>

          <button
            onClick={() => setIsDiagramExpanded(!isDiagramExpanded)}
            className="flex items-center gap-1.5 text-xs text-slate-400 hover:text-white transition-colors"
          >
            {isDiagramExpanded ? (
              <>
                <Minimize2 className="w-3.5 h-3.5" />
                <span>Collapse Diagram</span>
              </>
            ) : (
              <>
                <Maximize2 className="w-3.5 h-3.5" />
                <span>Expand Fullscreen</span>
              </>
            )}
          </button>
        </div>

        <div
          className={cn(
            "relative w-full bg-slate-950 flex items-center justify-center p-6 overflow-auto transition-all duration-300",
            isDiagramExpanded ? "min-h-[920px]" : "min-h-[540px]"
          )}
        >
          <div className="bg-white/95 rounded-xl p-3 shadow-2xl border border-slate-700/60 max-w-5xl w-full flex items-center justify-center">
            <img
              src="/images/tc_graphformer_architecture.png"
              alt="TC-GraphFormer Two-Tower Multi-Modal Architecture Diagram"
              className={cn(
                "w-full h-auto object-contain rounded",
                isDiagramExpanded ? "max-h-[1400px]" : "max-h-[560px]"
              )}
            />
          </div>
        </div>

        <div className="p-4 border-t border-slate-800 bg-slate-950/60 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-400">
          <span>Source: Verified publication schematic derived from inspected PyTorch model definition.</span>
          <span className="font-mono text-slate-500">S24 Recipe: lr=3e-4, wd=1e-4, cosine T_max=24, fp16</span>
        </div>
      </div>

      {/* Pipeline Stepper & Tensor Shape Inspector */}
      <div className="space-y-6">
        <div>
          <h2 className="text-xl font-bold text-white">Pipeline Stage & Tensor Dimension Inspector</h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Select a computational stage below to inspect mathematical formulations, tensor dimensions, and parameter allocations.
          </p>
        </div>

        {/* Stage Selector Tabs */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
          {PIPELINE_STAGES.map((stage) => {
            const isActive = stage.id === activeStageId;
            return (
              <button
                key={stage.id}
                onClick={() => setActiveStageId(stage.id)}
                className={cn(
                  "p-3 rounded-xl border text-left transition-all",
                  isActive
                    ? "bg-slate-900 border-cyan-500 shadow-md shadow-cyan-500/10 text-white"
                    : "bg-slate-950/60 border-slate-800 text-slate-400 hover:bg-slate-900 hover:text-slate-200"
                )}
              >
                <div className="text-[10px] font-mono text-cyan-400 font-bold">
                  STAGE {stage.stageNumber}
                </div>
                <div className="text-xs font-bold mt-1 truncate">{stage.name}</div>
                <div className="text-[10px] font-mono text-slate-500 mt-0.5 truncate">{stage.inputShape}</div>
              </button>
            );
          })}
        </div>

        {/* Detailed Stage Deep-Dive Card */}
        <div className="p-6 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-6">
          <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 border-b border-slate-800 pb-4">
            <div>
              <div className="text-xs font-mono text-cyan-400 font-semibold uppercase">
                Stage {activeStage.stageNumber} • {activeStage.category}
              </div>
              <h3 className="text-2xl font-bold text-white mt-1">{activeStage.name}</h3>
              <p className="text-xs text-slate-400 mt-1">{activeStage.summary}</p>
            </div>

            <div className="flex items-center gap-3 self-start md:self-auto font-mono text-xs">
              <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                <span className="text-slate-500 block text-[10px]">Parameters</span>
                <span className="font-semibold text-cyan-400">{activeStage.parameters}</span>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                <span className="text-slate-500 block text-[10px]">Input Tensor</span>
                <span className="text-slate-300">{activeStage.inputShape}</span>
              </div>
              <div className="p-2.5 rounded-lg bg-slate-950 border border-slate-800">
                <span className="text-slate-500 block text-[10px]">Output Tensor</span>
                <span className="font-semibold text-emerald-400">{activeStage.outputShape}</span>
              </div>
            </div>
          </div>

          {/* Detailed Mechanics List */}
          <div className="space-y-3">
            <h4 className="text-xs font-semibold text-slate-300 uppercase tracking-wider">
              Mathematical & Algorithmic Mechanics
            </h4>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              {activeStage.mechanics.map((mech, idx) => (
                <div
                  key={idx}
                  className="p-3.5 rounded-xl bg-slate-950/80 border border-slate-800/80 flex items-start gap-2.5 text-xs text-slate-300 leading-relaxed"
                >
                  <CheckCircle2 className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />
                  <span>{mech}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

