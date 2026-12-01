"use client";

import React, { useMemo, useCallback } from "react";
import { SampleTimelineItem } from "@/lib/types";
import { formatUtcIso } from "@/lib/utils";
import { TrendingUp, TrendingDown, Wind, Gauge, Award } from "lucide-react";

const CHART_W = 560;
const CHART_H = 165;
const PAD_L = 44;
const PAD_R = 16;
const PAD_T = 14;
const PAD_B = 26;
const PLOT_W = CHART_W - PAD_L - PAD_R;
const PLOT_H = CHART_H - PAD_T - PAD_B;

interface StormLifecycleChartsProps {
  samples: SampleTimelineItem[];
  selectedIndex: number;
  onSelectIndex: (idx: number) => void;
}

interface IntensityWindowEvent {
  deltaKt: number;
  dtHours: number;
  fromIdx: number;
  toIdx: number;
  fromVmax: number;
  toVmax: number;
  fromUtc: string;
  toUtc: string;
}

/**
 * Computes significant observed intensity-change windows strictly from measured
 * timestamps (18h <= dt <= 30h around nominal 24h window). Never interpolates
 * missing observations.
 */
function computeObservedIntensityChanges(samples: SampleTimelineItem[]) {
  let maxIntensification: IntensityWindowEvent | null = null;
  let maxWeakening: IntensityWindowEvent | null = null;
  let peakFix: { idx: number; vmax: number; utc: string } | null = null;

  for (let i = 0; i < samples.length; i++) {
    const s = samples[i];
    if (s.vmax_kt !== null && (peakFix === null || s.vmax_kt > peakFix.vmax)) {
      peakFix = { idx: i, vmax: s.vmax_kt, utc: s.timestamp_utc };
    }
    if (s.vmax_kt === null) continue;

    for (let j = i + 1; j < samples.length; j++) {
      const t = samples[j];
      if (t.vmax_kt === null) continue;
      const dtHours = (t.timestamp_epoch - s.timestamp_epoch) / 3600;
      if (dtHours < 18) continue;
      if (dtHours > 30) break;

      const deltaKt = t.vmax_kt - s.vmax_kt;
      if (
        maxIntensification === null ||
        deltaKt > maxIntensification.deltaKt
      ) {
        maxIntensification = {
          deltaKt,
          dtHours,
          fromIdx: i,
          toIdx: j,
          fromVmax: s.vmax_kt,
          toVmax: t.vmax_kt,
          fromUtc: s.timestamp_utc,
          toUtc: t.timestamp_utc,
        };
      }
      if (maxWeakening === null || deltaKt < maxWeakening.deltaKt) {
        maxWeakening = {
          deltaKt,
          dtHours,
          fromIdx: i,
          toIdx: j,
          fromVmax: s.vmax_kt,
          toVmax: t.vmax_kt,
          fromUtc: s.timestamp_utc,
          toUtc: t.timestamp_utc,
        };
      }
    }
  }

  return { maxIntensification, maxWeakening, peakFix };
}

function formatShortDate(utc: string): string {
  const m = utc.match(/(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2})/);
  if (!m) return utc.slice(0, 10);
  return `${m[2]}-${m[3]} ${m[4]}Z`;
}

export default function StormLifecycleCharts({
  samples,
  selectedIndex,
  onSelectIndex,
}: StormLifecycleChartsProps) {
  const { maxIntensification, maxWeakening, peakFix } = useMemo(
    () => computeObservedIntensityChanges(samples),
    [samples]
  );

  const timeBounds = useMemo(() => {
    if (samples.length === 0) return { minT: 0, maxT: 1 };
    const minT = samples[0].timestamp_epoch;
    const maxT = Math.max(minT + 3600, samples[samples.length - 1].timestamp_epoch);
    return { minT, maxT };
  }, [samples]);

  const W = CHART_W;
  const H = CHART_H;
  const plotH = PLOT_H;

  const xOf = useCallback(
    (epoch: number) =>
      PAD_L + ((epoch - timeBounds.minT) / (timeBounds.maxT - timeBounds.minT)) * PLOT_W,
    [timeBounds]
  );

  // Wind chart coordinates
  const windPoints = useMemo(() => {
    const validV = samples
      .map((s) => s.vmax_kt)
      .filter((v): v is number => v !== null);
    const maxV = Math.max(80, Math.ceil((Math.max(...validV, 60) + 10) / 20) * 20);
    const minV = 0;
    const yOf = (v: number) => PAD_T + plotH - ((v - minV) / (maxV - minV)) * plotH;

    const pts = samples.map((s, idx) => ({
      idx,
      x: xOf(s.timestamp_epoch),
      y: s.vmax_kt !== null ? yOf(s.vmax_kt) : null,
      val: s.vmax_kt,
      utc: s.timestamp_utc,
    }));

    // Build path segments strictly across consecutive valid observations
    let pathD = "";
    let inSeg = false;
    pts.forEach((p) => {
      if (p.y === null) {
        inSeg = false;
        return;
      }
      pathD += `${inSeg ? "L" : "M"} ${p.x.toFixed(1)} ${p.y.toFixed(1)} `;
      inSeg = true;
    });

    const ticks = [0, 34, 64, 96, 137].filter((t) => t <= maxV);
    return { pts, pathD, maxV, yOf, ticks };
  }, [samples, plotH, xOf]);

  // Pressure chart coordinates
  const pressurePoints = useMemo(() => {
    const validP = samples
      .map((s) => s.pmin_hpa)
      .filter((p): p is number => p !== null);
    if (validP.length === 0) {
      return { hasData: false, pts: [], pathD: "", minP: 900, maxP: 1020, ticks: [] as number[], yOf: () => PAD_T };
    }
    const minP = Math.floor((Math.min(...validP) - 8) / 10) * 10;
    const maxP = Math.ceil((Math.max(...validP) + 6) / 10) * 10;
    const span = Math.max(20, maxP - minP);
    // Meteorological convention: lower pressure (stronger storm) higher on chart?
    // Keep standard numeric ascending Y axis (clearer for non-specialists, labeled explicitly in hPa)
    const yOf = (p: number) => PAD_T + plotH - ((p - minP) / span) * plotH;

    const pts = samples.map((s, idx) => ({
      idx,
      x: xOf(s.timestamp_epoch),
      y: s.pmin_hpa !== null ? yOf(s.pmin_hpa) : null,
      val: s.pmin_hpa,
      utc: s.timestamp_utc,
    }));

    let pathD = "";
    let inSeg = false;
    pts.forEach((p) => {
      if (p.y === null) {
        inSeg = false;
        return;
      }
      pathD += `${inSeg ? "L" : "M"} ${p.x.toFixed(1)} ${p.y.toFixed(1)} `;
      inSeg = true;
    });

    const step = span > 80 ? 30 : span > 40 ? 20 : 10;
    const ticks: number[] = [];
    for (let v = minP; v <= maxP; v += step) ticks.push(v);
    return { hasData: true, pts, pathD, minP, maxP, ticks, yOf };
  }, [samples, plotH, xOf]);

  const activeSample = samples[selectedIndex];
  const activeX = activeSample ? xOf(activeSample.timestamp_epoch) : PAD_L;

  const timeTicks = useMemo(() => {
    if (samples.length === 0) return [];
    const idxs =
      samples.length <= 2
        ? [0, samples.length - 1]
        : [0, Math.floor(samples.length / 2), samples.length - 1];
    return Array.from(new Set(idxs)).map((i) => ({
      x: xOf(samples[i].timestamp_epoch),
      label: formatShortDate(samples[i].timestamp_utc),
    }));
  }, [samples, xOf]);

  return (
    <div className="space-y-4">
      {/* Recorded Significant Intensity Events */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
        <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-1">
          <div className="flex items-center justify-between text-slate-400">
            <span className="flex items-center gap-1.5 font-medium">
              <Award className="w-3.5 h-3.5 text-amber-400" />
              <span>Peak Recorded Intensity</span>
            </span>
            {peakFix && (
              <button
                onClick={() => onSelectIndex(peakFix.idx)}
                className="text-[11px] text-cyan-400 hover:underline font-mono"
              >
                Jump
              </button>
            )}
          </div>
          {peakFix ? (
            <>
              <div className="text-lg font-bold font-mono text-white">
                {peakFix.vmax.toFixed(0)} kt
              </div>
              <div className="text-[11px] text-slate-500 font-mono">
                {formatUtcIso(peakFix.utc)}
              </div>
            </>
          ) : (
            <div className="text-slate-500 font-mono">Not available</div>
          )}
        </div>

        <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-1">
          <div className="flex items-center justify-between text-slate-400">
            <span className="flex items-center gap-1.5 font-medium">
              <TrendingUp className="w-3.5 h-3.5 text-emerald-400" />
              <span>Max Intensification (~24h)</span>
            </span>
            {maxIntensification && (
              <button
                onClick={() => onSelectIndex(maxIntensification.fromIdx)}
                className="text-[11px] text-cyan-400 hover:underline font-mono"
              >
                Jump to onset
              </button>
            )}
          </div>
          {maxIntensification && maxIntensification.deltaKt > 0 ? (
            <>
              <div className="flex items-baseline gap-2">
                <span className="text-lg font-bold font-mono text-emerald-400">
                  +{maxIntensification.deltaKt.toFixed(0)} kt
                </span>
                <span className="text-[11px] font-mono text-slate-400">
                  in {maxIntensification.dtHours.toFixed(1)}h
                </span>
                {maxIntensification.deltaKt >= 30 && (
                  <span className="text-[10px] px-1.5 py-0.5 rounded bg-amber-950/70 border border-amber-700/60 text-amber-300 font-semibold">
                    RI
                  </span>
                )}
              </div>
              <div className="text-[11px] text-slate-500 font-mono">
                {maxIntensification.fromVmax.toFixed(0)} → {maxIntensification.toVmax.toFixed(0)} kt ({formatShortDate(maxIntensification.fromUtc)})
              </div>
            </>
          ) : (
            <div className="text-slate-500 font-mono">Not available (window &lt; 18h or no intensification)</div>
          )}
        </div>

        <div className="p-3.5 rounded-xl bg-slate-900/70 border border-slate-800 space-y-1">
          <div className="flex items-center justify-between text-slate-400">
            <span className="flex items-center gap-1.5 font-medium">
              <TrendingDown className="w-3.5 h-3.5 text-sky-400" />
              <span>Max Weakening (~24h)</span>
            </span>
            {maxWeakening && maxWeakening.deltaKt < 0 && (
              <button
                onClick={() => onSelectIndex(maxWeakening.fromIdx)}
                className="text-[11px] text-cyan-400 hover:underline font-mono"
              >
                Jump
              </button>
            )}
          </div>
          {maxWeakening && maxWeakening.deltaKt < 0 ? (
            <>
              <div className="flex items-baseline gap-2">
                <span className="text-lg font-bold font-mono text-sky-400">
                  {maxWeakening.deltaKt.toFixed(0)} kt
                </span>
                <span className="text-[11px] font-mono text-slate-400">
                  in {maxWeakening.dtHours.toFixed(1)}h
                </span>
              </div>
              <div className="text-[11px] text-slate-500 font-mono">
                {maxWeakening.fromVmax.toFixed(0)} → {maxWeakening.toVmax.toFixed(0)} kt ({formatShortDate(maxWeakening.fromUtc)})
              </div>
            </>
          ) : (
            <div className="text-slate-500 font-mono">Not available (window &lt; 18h or no weakening)</div>
          )}
        </div>
      </div>

      {/* Synchronized Wind & Pressure Evolution Charts */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {/* Chart 1: Observed Vmax */}
        <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-200 flex items-center gap-1.5">
              <Wind className="w-3.5 h-3.5 text-cyan-400" />
              <span>Observed Max Sustained Wind (Vmax)</span>
            </span>
            <span className="text-[11px] font-mono text-slate-500">knots (1-min) • Click point to scrub</span>
          </div>

          <svg
            viewBox={`0 0 ${W} ${H}`}
            className="w-full h-auto overflow-visible"
            role="img"
            aria-label="Observed maximum sustained wind evolution chart in knots"
          >
            {/* Horizontal grid & Saffir-Simpson reference lines */}
            {windPoints.ticks.map((t) => {
              const y = windPoints.yOf(t);
              const isCat = t === 64 || t === 96;
              return (
                <g key={t}>
                  <line
                    x1={PAD_L}
                    x2={W - PAD_R}
                    y1={y}
                    y2={y}
                    stroke={isCat ? "#334155" : "#1e293b"}
                    strokeDasharray={isCat ? "4 3" : undefined}
                    strokeWidth={1}
                  />
                  <text
                    x={PAD_L - 6}
                    y={y + 3.5}
                    textAnchor="end"
                    className="fill-slate-500 text-[10px] font-mono"
                  >
                    {t}
                  </text>
                </g>
              );
            })}

            {/* Active vertical cursor */}
            <line
              x1={activeX}
              x2={activeX}
              y1={PAD_T}
              y2={H - PAD_B}
              stroke="#22d3ee"
              strokeWidth={1.5}
              strokeDasharray="3 2"
              opacity={0.85}
            />

            {/* Measured line */}
            {windPoints.pathD && (
              <path
                d={windPoints.pathD}
                fill="none"
                stroke="#06b6d4"
                strokeWidth={2.2}
                strokeLinejoin="round"
              />
            )}

            {/* Clickable observed fix points */}
            {windPoints.pts.map(
              (p) =>
                p.y !== null && (
                  <circle
                    key={p.idx}
                    cx={p.x}
                    cy={p.y}
                    r={p.idx === selectedIndex ? 5.5 : samples.length > 120 ? 2.2 : 3.2}
                    className="cursor-pointer transition-all"
                    fill={p.idx === selectedIndex ? "#ffffff" : "#22d3ee"}
                    stroke={p.idx === selectedIndex ? "#06b6d4" : "#083344"}
                    strokeWidth={p.idx === selectedIndex ? 2.5 : 0.8}
                    onClick={() => onSelectIndex(p.idx)}
                  >
                    <title>{`${formatUtcIso(p.utc)}: ${p.val} kt`}</title>
                  </circle>
                )
            )}

            {/* X-axis UTC ticks */}
            {timeTicks.map((tk, i) => (
              <text
                key={i}
                x={tk.x}
                y={H - 6}
                textAnchor={i === 0 ? "start" : i === timeTicks.length - 1 ? "end" : "middle"}
                className="fill-slate-500 text-[10px] font-mono"
              >
                {tk.label}
              </text>
            ))}
          </svg>
        </div>

        {/* Chart 2: Observed Pmin */}
        <div className="p-4 rounded-xl bg-slate-900/70 border border-slate-800 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-slate-200 flex items-center gap-1.5">
              <Gauge className="w-3.5 h-3.5 text-blue-400" />
              <span>Observed Minimum Central Pressure (Pmin)</span>
            </span>
            <span className="text-[11px] font-mono text-slate-500">hPa • Lower = Deeper</span>
          </div>

          {pressurePoints.hasData ? (
            <svg
              viewBox={`0 0 ${W} ${H}`}
              className="w-full h-auto overflow-visible"
              role="img"
              aria-label="Observed minimum central pressure evolution chart in hPa"
            >
              {pressurePoints.ticks.map((t) => {
                const y = pressurePoints.yOf(t);
                return (
                  <g key={t}>
                    <line
                      x1={PAD_L}
                      x2={W - PAD_R}
                      y1={y}
                      y2={y}
                      stroke="#1e293b"
                      strokeWidth={1}
                    />
                    <text
                      x={PAD_L - 6}
                      y={y + 3.5}
                      textAnchor="end"
                      className="fill-slate-500 text-[10px] font-mono"
                    >
                      {t}
                    </text>
                  </g>
                );
              })}

              <line
                x1={activeX}
                x2={activeX}
                y1={PAD_T}
                y2={H - PAD_B}
                stroke="#60a5fa"
                strokeWidth={1.5}
                strokeDasharray="3 2"
                opacity={0.85}
              />

              {pressurePoints.pathD && (
                <path
                  d={pressurePoints.pathD}
                  fill="none"
                  stroke="#3b82f6"
                  strokeWidth={2.2}
                  strokeLinejoin="round"
                />
              )}

              {pressurePoints.pts.map(
                (p) =>
                  p.y !== null && (
                    <circle
                      key={p.idx}
                      cx={p.x}
                      cy={p.y}
                      r={p.idx === selectedIndex ? 5.5 : samples.length > 120 ? 2.2 : 3.2}
                      className="cursor-pointer transition-all"
                      fill={p.idx === selectedIndex ? "#ffffff" : "#60a5fa"}
                      stroke={p.idx === selectedIndex ? "#3b82f6" : "#172554"}
                      strokeWidth={p.idx === selectedIndex ? 2.5 : 0.8}
                      onClick={() => onSelectIndex(p.idx)}
                    >
                      <title>{`${formatUtcIso(p.utc)}: ${p.val} hPa`}</title>
                    </circle>
                  )
              )}

              {timeTicks.map((tk, i) => (
                <text
                  key={i}
                  x={tk.x}
                  y={H - 6}
                  textAnchor={i === 0 ? "start" : i === timeTicks.length - 1 ? "end" : "middle"}
                  className="fill-slate-500 text-[10px] font-mono"
                >
                  {tk.label}
                </text>
              ))}
            </svg>
          ) : (
            <div className="h-[140px] flex items-center justify-center rounded-lg bg-slate-950/70 border border-slate-800/80 text-xs text-slate-500 font-mono">
              Central pressure observations: Not available for this storm
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
