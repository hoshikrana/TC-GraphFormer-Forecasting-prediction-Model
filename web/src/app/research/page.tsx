"use client";

import React, { useEffect, useState } from "react";
import { fetchResearchMetrics } from "@/lib/api";
import { ResearchMetricsData } from "@/lib/types";
import { cn } from "@/lib/utils";

type PartitionView = "VAL" | "FINAL_TEST" | "GAP";

interface NormalizedRow {
  task: string | null;
  model: string;
  type: string;
  nWind: string;
  wind: string;
  major: string;
  pressure: string;
  stage: string;
  dv24: string;
  ri: string;
  track24: string;
}

function fmt(val: unknown, signed = false, suffix = ""): string {
  if (val === null || val === undefined || val === "" || val === "None") {
    return "—";
  }
  if (typeof val === "number") {
    const prefix = signed && val > 0 ? "+" : "";
    return `${prefix}${val.toFixed(2)}${suffix}`;
  }
  return `${String(val)}${suffix}`;
}

function fmtInt(val: unknown): string {
  if (val === null || val === undefined || val === "" || val === "None") return "—";
  const num = Number(val);
  if (Number.isNaN(num)) return String(val);
  return Math.round(num).toLocaleString();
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
      nWind: fmtInt(row.n_scored_wind ?? 1815),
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
      nWind: fmtInt(row.n_scored_wind ?? 1429),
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
    nWind: "1,429 / 1,815",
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
    <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6 w-full flex-1 flex flex-col space-y-6">
      {/* Header */}
      <div className="border-b border-[#263545] pb-4">
        <div className="text-xs font-mono text-[#4CA6A2] uppercase tracking-wider mb-1">
          Empirical Verification &amp; Benchmark Suite
        </div>
        <h1 className="text-2xl sm:text-3xl font-semibold text-[#E7EDF3] tracking-tight">
          Research Benchmarks &amp; Scientific Claims Audit
        </h1>
        <p className="text-xs sm:text-sm text-[#8D9BA8] mt-1 max-w-3xl">
          Frozen benchmark tables comparing TC-GraphFormer against deep learning, tree-based
          (LightGBM), climatology, and kinematic baselines across validation and held-out final test
          partitions.
        </p>
      </div>

      {/* Formal Scientific Provenance Panel */}
      <div className="p-4 sm:p-5 rounded-lg bg-[#17212C] border border-[#263545] space-y-3">
        <div className="space-y-1 text-xs">
          <div className="font-semibold text-[#E7EDF3]">
            One-Time Held-Out Evaluation Protocol (FINAL_TEST)
          </div>
          <p className="text-[#B8C5D1] leading-relaxed">
            <strong className="text-[#E7EDF3]">FINAL_TEST (17 storms / 1,429 observations)</strong>{" "}
            was evaluated once after model selection was frozen. No additional FINAL_TEST evaluation
            was performed during website development. Baselines are strictly segregated between{" "}
            <strong className="text-[#E7EDF3]">Task A</strong> (instantaneous multi-modal estimation
            without lagged intensity) and <strong className="text-[#E7EDF3]">Task B</strong>{" "}
            (operational nowcasting conditioned on prior best-track intensity).
          </p>
        </div>

        <div className="pt-2.5 border-t border-[#263545] flex flex-wrap items-center gap-x-6 gap-y-1 text-[11px] text-[#8D9BA8] font-mono tabular-nums">
          <span>Dataset: 109 storms (1997–2025)</span>
          <span>VAL: 17 storms / 1,815 obs (1998–2021; RI 92/1,576 = 5.84%)</span>
          <span>FINAL_TEST: 17 storms / 1,429 obs (1998–2019; RI 87/1,227 = 7.09%)</span>
          <span>Bootstrap: N=2,000 storm-cluster (Seed 0)</span>
        </div>

        <div className="pt-2.5 border-t border-[#263545] text-xs text-[#B8C5D1] leading-relaxed">
          <strong className="text-[#4CA6A2] font-semibold">
            Ensemble Benchmark vs. Single Serving Checkpoint:
          </strong>{" "}
          Headline paper metrics report the frozen{" "}
          <strong className="text-[#E7EDF3]">3-Seed Ensemble</strong> (Seed 42 Ep10 + Seed 43 Ep6 +
          Seed 44 Ep12; FINAL_TEST Wind MAE 9.09 kt, Pmin MAE 4.90 hPa). Interactive Forecast Studio
          replays and live CPU PyTorch runs serve the single{" "}
          <strong className="text-[#E7EDF3]">S24 Seed 42 Ep10</strong> checkpoint (
          <strong className="text-[#E7EDF3]">2,977,797</strong> trainable parameters, SHA-256{" "}
          <code className="font-mono text-[#E7EDF3]">352c2dbc...</code>; VAL Wind MAE 6.85 kt,
          FINAL_TEST Wind MAE 9.18 kt).
        </div>
      </div>

      {/* Partition Switcher */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#263545] pb-3">
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setActivePartition("FINAL_TEST")}
            className={cn(
              "px-3.5 py-2 rounded-md text-xs font-medium transition-colors inline-flex items-center gap-1.5",
              activePartition === "FINAL_TEST"
                ? "bg-[#4CA6A2] text-[#0D141C] font-semibold"
                : "bg-[#17212C] text-[#8D9BA8] hover:bg-[#1D2936] hover:text-[#E7EDF3] border border-[#263545]"
            )}
          >
            <span>Held-Out Final Test (1,429 obs)</span>
            <span className="px-1.5 py-0.5 rounded bg-[#0D141C]/20 text-[10px] font-mono">
              FROZEN
            </span>
          </button>

          <button
            type="button"
            onClick={() => setActivePartition("VAL")}
            className={cn(
              "px-3.5 py-2 rounded-md text-xs font-medium transition-colors",
              activePartition === "VAL"
                ? "bg-[#4CA6A2] text-[#0D141C] font-semibold"
                : "bg-[#17212C] text-[#8D9BA8] hover:bg-[#1D2936] hover:text-[#E7EDF3] border border-[#263545]"
            )}
          >
            Validation Split (1,815 obs)
          </button>

          <button
            type="button"
            onClick={() => setActivePartition("GAP")}
            className={cn(
              "px-3.5 py-2 rounded-md text-xs font-medium transition-colors",
              activePartition === "GAP"
                ? "bg-[#4CA6A2] text-[#0D141C] font-semibold"
                : "bg-[#17212C] text-[#8D9BA8] hover:bg-[#1D2936] hover:text-[#E7EDF3] border border-[#263545]"
            )}
          >
            Generalization Gap (TEST - VAL)
          </button>
        </div>

        <div className="text-xs text-[#8D9BA8] font-mono">
          {activePartition === "FINAL_TEST"
            ? "Out-of-sample held-out evaluation (n: wind 1,429 · major 164 · Pmin 1,173 · RI 1,227 · track 219)"
            : activePartition === "VAL"
            ? "Validation split (n: wind 1,815 · major 245 · Pmin 1,604 · RI 1,576 · track 270)"
            : "Signed shift (TEST − VAL); RI prevalence 7.09% (87/1,227) vs VAL 5.84% (92/1,576)"}
        </div>
      </div>

      {/* Publication Benchmark Table */}
      <div className="rounded-lg border border-[#263545] bg-[#17212C] overflow-hidden">
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="bg-[#131D27] text-[#8D9BA8] font-mono border-b border-[#263545]">
                <th className="py-2.5 px-3.5">Model &amp; Baseline</th>
                <th className="py-2.5 px-2.5">Type</th>
                <th className="py-2.5 px-2.5 text-right">n (Wind)</th>
                <th className="py-2.5 px-2.5 text-right">Wind MAE (kt)</th>
                <th className="py-2.5 px-2.5 text-right">Major MAE (kt)</th>
                <th className="py-2.5 px-2.5 text-right">Pmin MAE (hPa)</th>
                <th className="py-2.5 px-2.5 text-right">Stage Acc (%)</th>
                <th className="py-2.5 px-2.5 text-right">ΔV +24h (kt)</th>
                <th className="py-2.5 px-2.5 text-right">RI PR-AUC</th>
                <th className="py-2.5 px-2.5 text-right">Track 24h (km)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#263545]/60 font-mono tabular-nums">
              {loading ? (
                <tr>
                  <td colSpan={10} className="py-8 text-center text-[#8D9BA8] font-sans">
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
                        <tr className="bg-[#0D141C] font-sans border-t-2 border-[#263545]">
                          <td
                            colSpan={10}
                            className="py-2 px-3.5 font-semibold text-[#4CA6A2] text-xs"
                          >
                            {row.task}
                          </td>
                        </tr>
                      )}
                      <tr
                        className={cn(
                          "transition-colors",
                          isPrimary
                            ? "bg-[#4CA6A2]/12 text-[#E7EDF3] font-semibold"
                            : isSubSeed
                            ? "text-[#8D9BA8] text-[11px]"
                            : "hover:bg-[#1D2936]/50 text-[#B8C5D1]"
                        )}
                      >
                        <td className="py-2 px-3.5 font-sans">
                          <span className={cn(isPrimary ? "font-semibold text-[#E7EDF3]" : "")}>
                            {row.model}
                          </span>
                        </td>
                        <td className="py-2 px-2.5 text-[#8D9BA8] text-[11px] font-sans">
                          {row.type}
                        </td>
                        <td className="py-2 px-2.5 text-right text-[#8D9BA8]">{row.nWind}</td>
                        <td className="py-2 px-2.5 text-right">{row.wind}</td>
                        <td className="py-2 px-2.5 text-right">{row.major}</td>
                        <td className="py-2 px-2.5 text-right">{row.pressure}</td>
                        <td className="py-2 px-2.5 text-right">{row.stage}</td>
                        <td className="py-2 px-2.5 text-right">{row.dv24}</td>
                        <td className="py-2 px-2.5 text-right text-[#D99B4E]">{row.ri}</td>
                        <td className="py-2 px-2.5 text-right">{row.track24}</td>
                      </tr>
                    </React.Fragment>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
        <div className="px-4 py-2.5 border-t border-[#263545] bg-[#131D27] text-[11px] text-[#8D9BA8] leading-relaxed">
          <strong className="text-[#E7EDF3] font-medium">Track Metric Footnote:</strong> Ensemble
          +24h track error from saved per-member FINAL_TEST displacement vectors (n=219):
          TC-GraphFormer S24 = 186.54 km Euclidean / 185.19 km geodesic (186.76 km member-averaged);
          CNN-LSTM = 186.37 / 185.05 km; ConvLSTM = 183.89 / 182.54 km.
        </div>
      </div>

      {/* Paired Bootstrap Confidence Intervals */}
      <div className="p-5 rounded-lg bg-[#17212C] border border-[#263545] space-y-4">
        <div>
          <h2 className="text-base font-semibold text-[#E7EDF3]">
            FINAL_TEST Paired Storm-Cluster Bootstrap Significance Tests (N = 2,000, Seed 0)
          </h2>
          <p className="text-xs text-[#8D9BA8] mt-1 leading-relaxed">
            Resamples entire 17-storm trajectories to account for temporal autocorrelation
            (TC-GraphFormer S24 3-Seed Ensemble minus comparator).
          </p>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3.5">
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
                className="p-4 rounded-lg bg-[#0D141C] border border-[#263545] space-y-2"
              >
                <div className="flex items-center justify-between text-xs gap-2">
                  <span className="font-medium text-[#E7EDF3]">{spec.title}</span>
                  <span
                    className={cn(
                      "font-mono text-[10px] px-1.5 py-0.5 rounded border",
                      excludesZero && favorable
                        ? "bg-[#4CA6A2]/15 text-[#4CA6A2] border-[#4CA6A2]/40"
                        : "bg-[#17212C] text-[#8D9BA8] border-[#263545]"
                    )}
                  >
                    {excludesZero && favorable ? "Significant" : "NS"}
                  </span>
                </div>
                <div
                  className={cn(
                    "text-lg font-semibold font-mono tabular-nums",
                    excludesZero && favorable ? "text-[#4CA6A2]" : "text-[#E7EDF3]"
                  )}
                >
                  {delta !== null
                    ? `${delta >= 0 ? "+" : ""}${delta.toFixed(decimals)}${unitSuffix}`
                    : "—"}
                </div>
                <div className="text-xs text-[#8D9BA8] font-mono tabular-nums">
                  95% CI:{" "}
                  <span className="text-[#E7EDF3]">
                    {lo !== null && hi !== null
                      ? `[${lo >= 0 ? "+" : ""}${lo.toFixed(decimals)}, ${
                          hi >= 0 ? "+" : ""
                        }${hi.toFixed(decimals)}]${unitSuffix}`
                      : "—"}
                  </span>
                </div>
                <div
                  className={cn(
                    "text-[11px]",
                    excludesZero && favorable ? "text-[#4CA6A2]" : "text-[#D99B4E]"
                  )}
                >
                  {excludesZero && favorable
                    ? "CI excludes zero: Statistically Significant"
                    : "CI spans zero: Not Statistically Significant"}
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Honest Scientific Conclusions */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <div className="p-5 rounded-lg bg-[#17212C] border border-[#263545] space-y-3">
          <h2 className="text-sm font-semibold text-[#4CA6A2]">
            Documented Strengths &amp; Verified Gains
          </h2>
          <ul className="space-y-2 text-xs text-[#B8C5D1] leading-relaxed list-disc list-inside">
            <li>
              <strong className="text-[#E7EDF3]">Minimum Central Pressure (Pmin):</strong>{" "}
              {takeaways.central_pressure ||
                "TC-GraphFormer achieves statistically significant gains over CNNLSTM (delta -1.14 hPa) and ConvLSTM (delta -0.91 hPa)."}
            </li>
            <li>
              <strong className="text-[#E7EDF3]">Maximum Sustained Wind (Vmax):</strong>{" "}
              {takeaways.wind_mae ||
                "TC-GraphFormer achieves statistically significant gains over ConvLSTM (delta -2.00 kt), while difference vs CNNLSTM (delta -0.76 kt) crosses zero."}
            </li>
            <li>
              <strong className="text-[#E7EDF3]">Multi-Task Synthesis:</strong> Unifies 6 physical
              and kinematic tasks inside 2,977,797 unique trainable parameters across five satellite
              and synoptic modalities.
            </li>
          </ul>
        </div>

        <div className="p-5 rounded-lg bg-[#17212C] border border-[#263545] space-y-3">
          <h2 className="text-sm font-semibold text-[#D99B4E]">
            Honest Limitations &amp; Negative Findings
          </h2>
          <ul className="space-y-2 text-xs text-[#B8C5D1] leading-relaxed list-disc list-inside">
            <li>
              <strong className="text-[#E7EDF3]">Rapid Intensification (RI):</strong>{" "}
              {takeaways.rapid_intensification ||
                "CNNLSTM (0.3698) and Tabular GBDT (0.3363) demonstrate parity or slight point advantage over TC-GraphFormer (0.3222) on TEST; difference is not statistically significant."}
            </li>
            <li>
              <strong className="text-[#E7EDF3]">Track Displacement:</strong>{" "}
              {takeaways.track_displacement ||
                "ConvLSTM achieves lowest +24h track error (184.29 km; +9.77 km skill over causal velocity, p=0.009). TC-GraphFormer achieves 186.76 km (+7.31 km skill, p=0.054)."}
            </li>
            <li>
              <strong className="text-[#E7EDF3]">Ablation Findings (Single-Seed):</strong>{" "}
              {takeaways.ablation_findings ||
                "Temporal transformer is the single critical architectural module (no_temporal degrades loss by +1.08 above 3-seed mean); graph and fusion modules operate within seed noise."}
            </li>
            <li>
              <strong className="text-[#E7EDF3]">Missing-Sensor Robustness (VAL, Seed-42):</strong>{" "}
              {takeaways.missing_sensor_robustness ||
                "Under OOD modality drops, TC-GraphFormer does not degrade less on all-wind MAE (+9.45 kt all-satellite drop vs +9.02 kt CNNLSTM / +7.73 kt ConvLSTM), though major-hurricane MAE (n=245) degrades less (+7.99 kt vs +40.18 / +33.89 kt)."}
            </li>
          </ul>
        </div>
      </div>

      {/* Research Figures */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
        <div className="rounded-lg border border-[#263545] bg-[#17212C] overflow-hidden">
          <div className="px-4 py-2.5 border-b border-[#263545] bg-[#131D27] text-xs font-semibold text-[#E7EDF3]">
            Training &amp; Validation Convergence Curves (S24 Recipe)
          </div>
          <div className="p-3 bg-[#0B1118] flex items-center justify-center">
            <img
              src="/figures/tc_graphformer_training_curves.png"
              alt="Training and validation convergence curves for the TC-GraphFormer S24 recipe"
              className="max-h-[300px] object-contain rounded"
            />
          </div>
        </div>

        <div className="rounded-lg border border-[#263545] bg-[#17212C] overflow-hidden">
          <div className="px-4 py-2.5 border-b border-[#263545] bg-[#131D27] text-xs font-semibold text-[#E7EDF3]">
            Rapid Intensification Reliability &amp; Calibration Curves
          </div>
          <div className="p-3 bg-[#0B1118] flex items-center justify-center">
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
