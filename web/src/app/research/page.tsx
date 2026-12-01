"use client";

import React, { useEffect, useState } from "react";
import { fetchResearchMetrics } from "@/lib/api";
import { ResearchMetricsData } from "@/lib/types";
import {
  BarChart3,
  CheckCircle2,
  AlertTriangle,
  ShieldAlert,
  GitBranch,
} from "lucide-react";
import { cn } from "@/lib/utils";

type PartitionView = "VAL" | "FINAL_TEST" | "GAP";

interface NormalizedRow {
  task: string | null;
  model: string;
  type: string;
  wind: string;
  major: string;
  pressure: string;
  stage: string;
  dv24: string;
  ri: string;
  track24: string;
}

function fmt(val: any, signed = false, suffix = ""): string {
  if (val === null || val === undefined || val === "" || val === "None") {
    return "—";
  }
  if (typeof val === "number") {
    const prefix = signed && val > 0 ? "+" : "";
    return `${prefix}${val.toFixed(2)}${suffix}`;
  }
  return `${val}${suffix}`;
}

function normalizeRows(
  partition: PartitionView,
  data: ResearchMetricsData | null
): NormalizedRow[] {
  if (!data) return [];
  if (partition === "VAL") {
    return (data.validation_benchmarks_table || []).map((row: any) => ({
      task: row.task || null,
      model: row.model || "—",
      type: row.type || "—",
      wind: fmt(row.wind_mae_kt),
      major: fmt(row.major_mae_kt),
      pressure: fmt(row.pressure_mae_hpa),
      stage: fmt(row.balanced_stage_acc_pct),
      dv24: fmt(row.dv_24h_mae_kt),
      ri: fmt(row.ri_pr_auc),
      track24: fmt(row.track_24h_km),
    }));
  }
  if (partition === "FINAL_TEST") {
    return (data.held_out_test_benchmarks_table || []).map((row: any) => ({
      task: row.task || null,
      model: row.model || "—",
      type: row.mechanism || row.type || "—",
      wind: fmt(row.wind_mae),
      major: fmt(row.maj_mae),
      pressure: fmt(row.press_mae),
      stage: fmt(row.stage_acc),
      dv24: fmt(row.dv24_mae),
      ri: fmt(row.ri_pr_auc),
      track24: fmt(row.track_24h),
    }));
  }
  return (data.generalization_gap_table || []).map((row: any) => ({
    task: row.task_type || null,
    model: row.model || "—",
    type: row.task_type || "—",
    wind: fmt(row.wind_gap_kt, true),
    major: fmt(row.maj_gap_kt, true),
    pressure: fmt(row.press_gap_hpa, true),
    stage: fmt(row.stage_gap_pct),
    dv24: fmt(row.dv24_gap_kt, true),
    ri: fmt(row.ri_gap, true),
    track24: fmt(row.track_gap_km, true),
  }));
}

interface BootstrapCardSpec {
  title: string;
  compKey: string;
  metricKey: string;
  unit: string;
  lowerIsBetter: boolean;
}

const BOOTSTRAP_CARDS: BootstrapCardSpec[] = [
  {
    title: "Pressure MAE vs CNN-LSTM",
    compKey: "TCGraphFormer_S24_Ensemble_minus_CNNLSTM_Ensemble",
    metricKey: "pressure_mae_hpa",
    unit: "hPa",
    lowerIsBetter: true,
  },
  {
    title: "Wind MAE vs ConvLSTM",
    compKey: "TCGraphFormer_S24_Ensemble_minus_ConvLSTM_Ensemble",
    metricKey: "wind_mae_kt",
    unit: "kt",
    lowerIsBetter: true,
  },
  {
    title: "Pressure MAE vs Lag-Free GBDT",
    compKey: "TCGraphFormer_S24_Ensemble_minus_Tabular_GBDT_LagFree",
    metricKey: "pressure_mae_hpa",
    unit: "hPa",
    lowerIsBetter: true,
  },
  {
    title: "Wind MAE vs CNN-LSTM",
    compKey: "TCGraphFormer_S24_Ensemble_minus_CNNLSTM_Ensemble",
    metricKey: "wind_mae_kt",
    unit: "kt",
    lowerIsBetter: true,
  },
  {
    title: "RI PR-AUC vs Lagged GBDT",
    compKey: "TCGraphFormer_S24_Ensemble_minus_Tabular_GBDT",
    metricKey: "ri_pr_auc",
    unit: "",
    lowerIsBetter: false,
  },
  {
    title: "+24h Track Error vs Causal Velocity",
    compKey: "TCGraphFormer_S24_Ensemble_minus_Tabular_GBDT",
    metricKey: "track_24h_km",
    unit: "km",
    lowerIsBetter: true,
  },
];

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

  const rows = normalizeRows(activePartition, data);
  const bootAll = (data as any)?.paired_bootstrap_significance_test || {};
  const takeaways = (data as any)?.scientific_takeaways || {};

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
              <strong>FINAL_TEST (17 storms / 1,429 observations)</strong> was evaluated once after model selection was frozen. No additional FINAL_TEST evaluation was performed during website development. Baselines are strictly segregated between <strong>Task A</strong> (instantaneous multi-modal estimation without lagged intensity) and <strong>Task B</strong> (operational nowcasting conditioned on prior best-track intensity).
            </p>
          </div>
        </div>

        <div className="pt-2 border-t border-slate-800 flex flex-wrap items-center gap-6 text-[11px] text-slate-400 font-mono">
          <span>Dataset: 109 storms (1997–2025)</span>
          <span>VAL: 17 storms / 1,815 obs (1998–2021; RI 92/1,576 = 5.84%)</span>
          <span>FINAL_TEST: 17 storms / 1,429 obs (1998–2019; RI 87/1,227 = 7.09%)</span>
          <span>Bootstrap: N=2,000 paired storm-cluster (Seed 0)</span>
        </div>

        <div className="pt-2 border-t border-slate-800/80 text-xs text-slate-300 leading-relaxed">
          <strong className="text-cyan-300">Ensemble Benchmark vs. Single Serving Checkpoint:</strong>{" "}
          Headline paper metrics report the frozen <strong>3-Seed Ensemble</strong> (Seed 42 Ep10 + Seed 43 Ep6 + Seed 44 Ep12; FINAL_TEST Wind MAE 9.09 kt, Pmin MAE 4.90 hPa). Interactive Forecast Studio replays and executable PyTorch forward passes run the single <strong>S24 Seed 42 Ep10</strong> checkpoint (<strong>2,977,797</strong> unique trainable parameters, SHA-256 <code>352c2dbc...</code>; VAL Wind MAE 6.85 kt, FINAL_TEST Wind MAE 9.18 kt) for low-latency single-model CPU serving.
        </div>
      </div>

      {/* Partition Switcher Tabs */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
        <div className="flex flex-wrap items-center gap-2">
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
            <span className="px-1.5 py-0.5 rounded bg-cyan-950/40 text-slate-950 text-[10px] font-mono">
              FROZEN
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

        <div className="text-xs text-slate-400">
          {activePartition === "FINAL_TEST"
            ? "Out-of-sample held-out performance (evaluated once)"
            : activePartition === "VAL"
            ? "Validation checkpoint & hyperparameter selection split"
            : "Signed shift (TEST − VAL); TEST RI prevalence = 9.56% vs VAL ~5%"}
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
              {loading ? (
                <tr>
                  <td colSpan={9} className="py-8 text-center text-slate-500 font-sans">
                    Loading frozen benchmark tables...
                  </td>
                </tr>
              ) : (
                rows.map((row, idx) => {
                  const prevTask = idx > 0 ? rows[idx - 1].task : null;
                  const showTaskHeader = Boolean(
                    activePartition !== "GAP" && row.task && row.task !== prevTask
                  );
                  const isPrimary =
                    row.model.includes("TC-GraphFormer S24 3-Seed Ens") ||
                    row.model.includes("Primary");
                  const isSubSeed =
                    row.model.startsWith("  ├─") || row.model.startsWith("  └─");

                  return (
                    <React.Fragment key={idx}>
                      {showTaskHeader && (
                        <tr className="bg-slate-950/90 font-sans border-t-2 border-slate-700/80">
                          <td
                            colSpan={9}
                            className="py-2.5 px-4 font-bold text-cyan-300 text-xs tracking-wide"
                          >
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
                          {isPrimary && (
                            <span className="w-2 h-2 rounded-full bg-cyan-400 shrink-0" />
                          )}
                          <span className={cn(isPrimary ? "font-bold text-white" : "")}>
                            {row.model}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 text-slate-400 text-[11px] font-sans">
                          {row.type}
                        </td>
                        <td className="py-2.5 px-3 text-right">{row.wind}</td>
                        <td className="py-2.5 px-3 text-right">{row.major}</td>
                        <td className="py-2.5 px-3 text-right">{row.pressure}</td>
                        <td className="py-2.5 px-3 text-right">{row.stage}</td>
                        <td className="py-2.5 px-3 text-right">{row.dv24}</td>
                        <td className="py-2.5 px-3 text-right font-bold text-amber-400">
                          {row.ri}
                        </td>
                        <td className="py-2.5 px-3 text-right">{row.track24}</td>
                      </tr>
                    </React.Fragment>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>

      {/* Paired Bootstrap Confidence Intervals Card (Populated Dynamically from research_metrics.json) */}
      <div className="p-6 rounded-2xl bg-slate-900/70 border border-slate-800 space-y-4">
        <div className="flex items-center gap-2">
          <GitBranch className="w-4 h-4 text-cyan-400" />
          <h3 className="text-lg font-bold text-white">
            FINAL_TEST Paired Storm-Cluster Bootstrap Significance Tests (N = 2,000, Seed 0)
          </h3>
        </div>
        <p className="text-xs text-slate-400 leading-relaxed">
          Standard i.i.d. sample bootstrap artificially narrows confidence intervals due to temporal autocorrelation along cyclone tracks. Every card below is computed directly from the frozen storm-clustered paired bootstrap (resampling entire 17-storm trajectories, TC-GraphFormer S24 3-Seed Ensemble minus comparator).
        </p>

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2">
          {BOOTSTRAP_CARDS.map((spec) => {
            const metric =
              bootAll?.[spec.compKey]?.paired_deltas_a_minus_b?.[spec.metricKey];
            const delta: number | null = metric?.point_delta_a_minus_b ?? null;
            const lo: number | null = metric?.ci95_low ?? null;
            const hi: number | null = metric?.ci95_high ?? null;
            const excludesZero =
              lo !== null && hi !== null && ((lo < 0 && hi < 0) || (lo > 0 && hi > 0));
            const favorable =
              delta !== null && (spec.lowerIsBetter ? delta < 0 : delta > 0);
            const decimals = spec.metricKey === "ri_pr_auc" ? 3 : 2;
            const unitSuffix = spec.unit ? ` ${spec.unit}` : "";

            return (
              <div
                key={spec.title}
                className="p-4 rounded-xl bg-slate-950 border border-slate-800 space-y-2"
              >
                <div className="flex items-center justify-between text-xs gap-2">
                  <span className="font-semibold text-white">{spec.title}</span>
                  <span
                    className={cn(
                      "font-mono text-[10px] px-1.5 py-0.5 rounded",
                      excludesZero && favorable
                        ? "bg-emerald-950/70 text-emerald-300 border border-emerald-800/50"
                        : "bg-slate-900 text-slate-400 border border-slate-800"
                    )}
                  >
                    {excludesZero && favorable ? "Significant" : "NS"}
                  </span>
                </div>
                <div
                  className={cn(
                    "text-lg font-bold font-mono",
                    excludesZero && favorable ? "text-cyan-400" : "text-slate-300"
                  )}
                >
                  {delta !== null
                    ? `${delta >= 0 ? "+" : ""}${delta.toFixed(decimals)}${unitSuffix}`
                    : "—"}
                </div>
                <div className="text-xs text-slate-400">
                  95% CI:{" "}
                  <span className="text-slate-200 font-mono">
                    {lo !== null && hi !== null
                      ? `[${lo >= 0 ? "+" : ""}${lo.toFixed(decimals)}, ${
                          hi >= 0 ? "+" : ""
                        }${hi.toFixed(decimals)}]${unitSuffix}`
                      : "—"}
                  </span>
                </div>
                <div
                  className={cn(
                    "text-[11px] flex items-center gap-1",
                    excludesZero && favorable ? "text-emerald-400" : "text-amber-400"
                  )}
                >
                  {excludesZero && favorable ? (
                    <>
                      <CheckCircle2 className="w-3.5 h-3.5 shrink-0" />
                      <span>CI excludes zero: Statistically Significant</span>
                    </>
                  ) : (
                    <>
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                      <span>CI spans zero: Not Statistically Significant</span>
                    </>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Honest Scientific Conclusions (Derived directly from research_metrics.json) */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        <div className="p-6 rounded-2xl bg-slate-900/60 border border-slate-800 space-y-3">
          <div className="flex items-center gap-2 text-cyan-400 text-sm font-bold">
            <CheckCircle2 className="w-4 h-4" />
            <span>Documented Strengths & Verified Gains</span>
          </div>
          <ul className="space-y-2 text-xs text-slate-300 leading-relaxed list-disc list-inside">
            <li>
              <strong>Minimum Central Pressure (Pmin):</strong>{" "}
              {takeaways.central_pressure ||
                "TC-GraphFormer achieves statistically significant gains over CNNLSTM (delta -1.14 hPa) and ConvLSTM (delta -0.91 hPa)."}
            </li>
            <li>
              <strong>Maximum Sustained Wind (Vmax):</strong>{" "}
              {takeaways.wind_mae ||
                "TC-GraphFormer achieves statistically significant gains over ConvLSTM (delta -2.00 kt), while difference vs CNNLSTM (delta -0.76 kt) crosses zero."}
            </li>
            <li>
              <strong>Multi-Task Synthesis:</strong> Unifies 6 distinct physical and kinematic tasks inside 2,977,797 unique trainable parameters across five satellite and synoptic modalities.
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
              <strong>Rapid Intensification (RI):</strong>{" "}
              {takeaways.rapid_intensification ||
                "CNNLSTM (0.3698) and Tabular GBDT (0.3363) demonstrate parity or slight point advantage over TC-GraphFormer (0.3222) on TEST; difference is not statistically significant."}
            </li>
            <li>
              <strong>Track Displacement:</strong>{" "}
              {takeaways.track_displacement ||
                "ConvLSTM achieves lowest +24h track error (184.29 km; +9.77 km skill over causal velocity, p=0.009). TC-GraphFormer achieves 186.76 km (+7.31 km skill, p=0.054)."}
            </li>
            <li>
              <strong>Ablation Findings (Single-Seed):</strong>{" "}
              {takeaways.ablation_findings ||
                "Temporal transformer is the single critical architectural module (no_temporal degrades loss by +1.08 above 3-seed mean); graph and fusion modules operate within seed noise."}
            </li>
            <li>
              <strong>Missing-Sensor Robustness (VAL, Seed-42):</strong>{" "}
              {takeaways.missing_sensor_robustness ||
                "Under OOD modality drops, TC-GraphFormer does not degrade less on all-wind MAE (+9.45 kt all-satellite drop vs +9.02 kt CNNLSTM / +7.73 kt ConvLSTM), though major-hurricane MAE (n=245) degrades less (+7.99 kt vs +40.18 / +33.89 kt)."}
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
              alt="Training and validation convergence curves for the TC-GraphFormer S24 recipe"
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
              alt="Rapid intensification reliability and calibration curves"
              className="max-h-[300px] object-contain rounded"
            />
          </div>
        </div>
      </div>
    </div>
  );
}
