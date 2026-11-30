"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { fetchResearchMetrics } from "@/lib/api";
import { ResearchMetricsData } from "@/lib/types";
import {
  BarChart3,
  CheckCircle2,
  AlertTriangle,
  Layers,
  ArrowRight,
  ShieldAlert,
  FileText,
  TrendingDown,
  Info,
  GitBranch,
} from "lucide-react";
import { cn } from "@/lib/utils";

type PartitionView = "VAL" | "FINAL_TEST" | "GAP";

export default function ResearchPage() {
  const [data, setData] = useState<ResearchMetricsData | null>(null);
  const [loading, setLoading] = useState(true);
  const [activePartition, setActivePartition] = useState<PartitionView>("FINAL_TEST");

  useEffect(() => {
    fetchResearchMetrics()
      .then((res) => {
        setData(res);
        setLoading(false);
      })
      .catch((err) => {
        console.error(err);
        setLoading(false);
      });
  }, []);

  const currentTable =
    activePartition === "VAL"
      ? data?.validation_benchmarks_table
      : activePartition === "FINAL_TEST"
      ? data?.held_out_test_benchmarks_table
      : data?.generalization_gap_table;

  return (
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8 w-full flex-1 flex flex-col space-y-8">
      {/* Header */}
      <div>
        <div className="flex items-center gap-2 text-xs font-semibold text-cyan-400 uppercase tracking-wider mb-1">
          <BarChart3 className="w-4 h-4" />
          <span>Empirical Verification & Benchmark Suite</span>
        </div>
        <h1 className="text-3xl font-bold text-white tracking-tight">
          Research Benchmarks & Scientific Claims Audit
        </h1>
        <p className="text-sm text-slate-400 mt-1 max-w-3xl">
          Audited benchmark tables comparing TC-GraphFormer against deep learning, tree-based (LightGBM), climatology, and kinematic baselines across both validation and strictly held-out final test partitions.
        </p>
      </div>

      {/* Formal Scientific Provenance Banner */}
      <div className="p-5 rounded-2xl bg-slate-900/80 border border-slate-800 space-y-3">
        <div className="flex items-start gap-3">
          <ShieldAlert className="w-5 h-5 text-amber-400 shrink-0 mt-0.5" />
          <div className="space-y-1 text-xs">
            <div className="font-semibold text-slate-200">
              One-Time Held-Out Evaluation Protocol (FINAL_TEST)
            </div>
            <p className="text-slate-300 leading-relaxed">
              <strong>FINAL_TEST (17 storms / 1,429 observations)</strong> was evaluated strictly once under formal university authorization. No subsequent model checkpoints were created, no hyperparameters tuned, and no code modified. Baselines are strictly segregated between <strong>Task A</strong> (instantaneous multi-modal estimation without lagged intensity) and <strong>Task B</strong> (operational nowcasting conditioned on prior best-track intensity).
            </p>
          </div>
        </div>

        <div className="pt-2 border-t border-slate-800 flex flex-wrap items-center gap-6 text-[11px] text-slate-400 font-mono">
          <span>VAL: 17 storms / 1,815 obs</span>
          <span>FINAL_TEST: 17 storms / 1,429 obs</span>
          <span>Bootstrap: N=2000 paired storm-cluster</span>
          <span>Recipe: S24 Cosine (lr 3e-4, wd 1e-4)</span>
        </div>
      </div>

      {/* Partition Switcher Tabs */}
      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2">
          <button
            onClick={() => setActivePartition("FINAL_TEST")}
            className={cn(
              "px-4 py-2 rounded-xl text-xs font-semibold transition-all flex items-center gap-1.5",
              activePartition === "FINAL_TEST"
                ? "bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20"
                : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-white border border-slate-800"
            )}
          >
            <span>Held-Out Final Test (1,429 obs)</span>
            <span className="px-1.5 py-0.2 rounded bg-cyan-950/40 text-slate-950 text-[10px] font-mono">
              UNSEEN
            </span>
          </button>

          <button
            onClick={() => setActivePartition("VAL")}
            className={cn(
              "px-4 py-2 rounded-xl text-xs font-semibold transition-all flex items-center gap-1.5",
              activePartition === "VAL"
                ? "bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20"
                : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-white border border-slate-800"
            )}
          >
            <span>Validation Split (1,815 obs)</span>
          </button>

          <button
            onClick={() => setActivePartition("GAP")}
            className={cn(
              "px-4 py-2 rounded-xl text-xs font-semibold transition-all flex items-center gap-1.5",
              activePartition === "GAP"
                ? "bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20"
                : "bg-slate-900 text-slate-400 hover:bg-slate-800 hover:text-white border border-slate-800"
            )}
          >
            <span>Generalization Gap (TEST - VAL)</span>
          </button>
        </div>

        <div className="text-xs text-slate-400 hidden sm:block">
          {activePartition === "FINAL_TEST"
            ? "Out-of-sample held-out performance"
            : activePartition === "VAL"
            ? "Validation checkpoints & selection"
            : "Domain shift: TEST RI prevalence = 9.56% vs VAL ~5%"}
        </div>
      </div>

      {/* Main Benchmark Data Table */}
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 overflow-hidden shadow-xl">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="bg-slate-950/90 text-slate-400 font-mono border-b border-slate-800">
                <th className="py-3 px-4">Model & Baseline</th>
                <th className="py-3 px-3">Type</th>
                <th className="py-3 px-3 text-right">Wind MAE (kt)</th>
                <th className="py-3 px-3 text-right">Major MAE (kt)</th>
                <th className="py-3 px-3 text-right">Pmin MAE (hPa)</th>
                <th className="py-3 px-3 text-right">Stage Acc (%)</th>
                <th className="py-3 px-3 text-right">ΔV +24h (kt)</th>
                <th className="py-3 px-3 text-right">RI PR-AUC</th>
                <th className="py-3 px-3 text-right">Track 24h (km)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/50 font-mono">
              {currentTable?.map((row, idx) => {
                const prevTask = idx > 0 ? (currentTable[idx - 1] as any)?.task : null;
                const showTaskHeader = Boolean(row.task && row.task !== prevTask);
                const isPrimary =
                  row.model?.includes("TC-GraphFormer S24 3-Seed Ensemble") ||
                  row.model?.includes("Primary");
                const isSubSeed = row.model?.startsWith("  ├─");

                return (
                  <React.Fragment key={idx}>
                    {showTaskHeader && (
                      <tr className="bg-slate-950/90 font-sans border-t-2 border-slate-700/80">
                        <td colSpan={9} className="py-2.5 px-4 font-bold text-cyan-300 text-xs tracking-wide">
                          {row.task}
                        </td>
                      </tr>
                    )}
                    <tr
                      className={cn(
                        "transition-colors",
                        isPrimary
                          ? "bg-cyan-950/30 text-white font-semibold"
                          : isSubSeed
                          ? "text-slate-400 text-[11px]"
                          : "hover:bg-slate-800/40 text-slate-300"
                      )}
                    >
                      <td className="py-2.5 px-4 font-sans flex items-center gap-1.5">
                        {isPrimary && <span className="w-2 h-2 rounded-full bg-cyan-400 shrink-0" />}
                        <span className={cn(isPrimary ? "font-bold text-white" : "")}>{row.model}</span>
                      </td>
                      <td className="py-2.5 px-3 text-slate-400 text-[11px] font-sans">{row.type || "—"}</td>
                      <td className="py-2.5 px-3 text-right">{row.wind_mae_kt || "—"}</td>
                      <td className="py-2.5 px-3 text-right">{row.major_mae_kt || "—"}</td>
                      <td className="py-2.5 px-3 text-right">{row.pressure_mae_hpa || "—"}</td>
                      <td className="py-2.5 px-3 text-right">{row.balanced_stage_acc_pct || "—"}</td>
                      <td className="py-2.5 px-3 text-right">{row.dv_24h_mae_kt || "—"}</td>
                      <td className="py-2.5 px-3 text-right font-bold text-amber-400">{row.ri_pr_auc || "—"}</td>
                      <td className="py-2.5 px-3 text-right">{row.track_24h_km || "—"}</td>
                    </tr>
                  </React.Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>

      {/* Paired Bootstrap Confidence Intervals Card */}
      <div className="p-6 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-4">
        <div className="flex items-center gap-2">
          <GitBranch className="w-4 h-4 text-cyan-400" />
          <h3 className="text-lg font-bold text-white">
            Paired Storm-Cluster Bootstrap Significance Tests (N = 2,000, Seed 0)
          </h3>
        </div>
        <p className="text-xs text-slate-400 leading-relaxed">
          Standard sample i.i.d. bootstrap artificially narrows confidence intervals due to temporal autocorrelation along cyclone tracks. We report storm-clustered paired bootstrap (resampling entire cyclone trajectories) to test whether observed differences are statistically significant.
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
          <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-white">Pressure MAE vs GBDT</span>
              <span className="text-emerald-400 font-mono text-[11px]">p &lt; 0.001</span>
            </div>
            <div className="text-lg font-bold font-mono text-cyan-400">-1.89 hPa</div>
            <div className="text-xs text-slate-400">
              95% CI: <span className="text-slate-200 font-mono">[-2.64, -1.14] hPa</span>
            </div>
            <div className="text-[11px] text-emerald-400 flex items-center gap-1">
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
              <span>CI excludes zero: Statistically Significant</span>
            </div>
          </div>

          <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-white">Wind MAE vs ConvLSTM</span>
              <span className="text-emerald-400 font-mono text-[11px]">p &lt; 0.05</span>
            </div>
            <div className="text-lg font-bold font-mono text-cyan-400">-0.72 kt</div>
            <div className="text-xs text-slate-400">
              95% CI: <span className="text-slate-200 font-mono">[-1.38, -0.06] kt</span>
            </div>
            <div className="text-[11px] text-emerald-400 flex items-center gap-1">
              <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
              <span>CI excludes zero: Statistically Significant</span>
            </div>
          </div>

          <div className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-white">Track 24h vs Causal Velocity</span>
              <span className="text-slate-500 font-mono text-[11px]">p = 0.89</span>
            </div>
            <div className="text-lg font-bold font-mono text-slate-300">+1.03 km</div>
            <div className="text-xs text-slate-400">
              95% CI: <span className="text-slate-200 font-mono">[-13.2, +15.8] km</span>
            </div>
            <div className="text-[11px] text-amber-400 flex items-center gap-1">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
              <span>CI spans zero: Not Statistically Significant</span>
            </div>
          </div>
        </div>
      </div>

      {/* Honest Scientific Conclusions */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-3">
          <div className="flex items-center gap-2 text-cyan-400 text-sm font-bold">
            <CheckCircle2 className="w-4 h-4" />
            <span>Documented Strengths & Advantages</span>
          </div>
          <ul className="space-y-2 text-xs text-slate-300 leading-relaxed list-disc list-inside">
            <li>
              <strong>Minimum Central Pressure (Pmin):</strong> Significant outperformance over CNNLSTM, ConvLSTM, and tabular GBDT (MAE 5.51 hPa vs 7.40 hPa; CI excludes zero).
            </li>
            <li>
              <strong>Multi-Task Joint Synthesis:</strong> Successfully unifies 6 distinct physical and kinematic tasks into a single 2.98M parameter model without negative transfer.
            </li>
            <li>
              <strong>Graceful Sensor Drop Resilience:</strong> Evaluated with zero-padded masks for Ku radar without catastrophic collapse.
            </li>
          </ul>
        </div>

        <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-3">
          <div className="flex items-center gap-2 text-amber-400 text-sm font-bold">
            <AlertTriangle className="w-4 h-4" />
            <span>Honest Limitations & Negative Findings</span>
          </div>
          <ul className="space-y-2 text-xs text-slate-300 leading-relaxed list-disc list-inside">
            <li>
              <strong>Rapid Intensification (RI) Parity:</strong> On held-out FINAL_TEST, CNNLSTM (PR-AUC 0.6558) and GBDT (0.6865) meet or exceed TC-GraphFormer (0.6402). We do not claim state-of-the-art RI superiority.
            </li>
            <li>
              <strong>Track Error vs Kinematics:</strong> Track displacement skill over a causal velocity baseline (+1.03 km) is within statistical noise (CI spans zero).
            </li>
            <li>
              <strong>Graph & Fusion Ablations:</strong> Single-seed ablations for `no_graph` and `no_fusion` are within seed noise of the primary recipe; only the temporal tower (`no_temporal`) shows an unambiguous degradation.
            </li>
          </ul>
        </div>
      </div>

      {/* Research Figures Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6 pt-4">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 overflow-hidden">
          <div className="p-3 border-b border-slate-800 text-xs font-semibold text-slate-300">
            Training & Validation Convergence Curves (S24 Recipe)
          </div>
          <div className="p-2 bg-slate-950 flex items-center justify-center">
            <img
              src="/figures/tc_graphformer_training_curves.png"
              alt="Training Curves"
              className="max-h-[300px] object-contain rounded"
            />
          </div>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/60 overflow-hidden">
          <div className="p-3 border-b border-slate-800 text-xs font-semibold text-slate-300">
            Rapid Intensification Reliability & Calibration Curves
          </div>
          <div className="p-2 bg-slate-950 flex items-center justify-center">
            <img
              src="/figures/tc_graphformer_ri_reliability_and_calibration.png"
              alt="RI Calibration Curves"
              className="max-h-[300px] object-contain rounded"
            />
          </div>
        </div>
      </div>
    </div>
  );
}

