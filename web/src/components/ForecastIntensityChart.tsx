"use client";

import React, { useMemo } from "react";
import { ForecastRecord } from "@/lib/types";
import { TrendingUp } from "lucide-react";

interface ForecastIntensityChartProps {
  forecast: ForecastRecord;
  revealed: boolean;
  activeHorizon: number;
  onSelectHorizon: (h: number) => void;
}

export default function ForecastIntensityChart({
  forecast,
  revealed,
  activeHorizon,
  onSelectHorizon,
}: ForecastIntensityChartProps) {
  const W = 580;
  const H = 190;
  const PAD_L = 44;
  const PAD_R = 20;
  const PAD_T = 18;
  const PAD_B = 30;
  const plotW = W - PAD_L - PAD_R;
  const plotH = H - PAD_T - PAD_B;

  const {
    minHour,
    maxHour,
    yTicks,
    xOf,
    yOf,
    pastPts,
    predPts,
    obsFuturePts,
    missingFutureCount,
  } = useMemo(() => {
    // Causal past observations (hours <= 0)
    const past: { h: number; v: number }[] = [];
    (forecast.history || []).forEach((item) => {
      if (item.vmax_kt !== null && item.dt_hours !== null) {
        past.push({ h: -Math.abs(item.dt_hours), v: item.vmax_kt });
      }
    });
    past.sort((a, b) => a.h - b.h);

    // Predicted series (+0h current est -> +6/+12/+18/+24h)
    const pred: { h: number; v: number }[] = [];
    if (forecast.current_estimates.wind_kt !== null) {
      pred.push({ h: 0, v: forecast.current_estimates.wind_kt });
    }
    const horizons = [6, 12, 18, 24];
    horizons.forEach((h, i) => {
      const pv = forecast.forecast.forecast_intensity_kt?.[i];
      if (pv !== null && pv !== undefined) {
        pred.push({ h, v: pv });
      }
    });

    // Observed future series (ONLY computed/rendered when revealed === true)
    const obsFut: { h: number; v: number }[] = [];
    let missingCount = 0;
    if (revealed) {
      if (forecast.observed_outcomes.current_wind_kt !== null) {
        obsFut.push({ h: 0, v: forecast.observed_outcomes.current_wind_kt });
      }
      horizons.forEach((h, i) => {
        const ov = forecast.observed_outcomes.future_intensity_kt?.[i];
        if (ov !== null && ov !== undefined) {
          obsFut.push({ h, v: ov });
        } else {
          missingCount += 1;
        }
      });
    }

    const earliestPast = past.length > 0 ? Math.min(-12, Math.floor(past[0].h / 6) * 6) : -12;
    const minH = Math.max(-72, earliestPast);
    const maxH = 24;

    const allWinds = [
      ...past.map((p) => p.v),
      ...pred.map((p) => p.v),
      ...obsFut.map((p) => p.v),
    ];
    const maxW = Math.max(80, Math.ceil((Math.max(...allWinds, 50) + 12) / 20) * 20);
    const minW = 0;

    const xFn = (h: number) => PAD_L + ((h - minH) / (maxH - minH)) * plotW;
    const yFn = (v: number) => PAD_T + plotH - ((v - minW) / (maxW - minW)) * plotH;
    const ticks = [0, 34, 64, 96, 137].filter((t) => t <= maxW);

    return {
      minHour: minH,
      maxHour: maxH,
      yTicks: ticks,
      xOf: xFn,
      yOf: yFn,
      pastPts: past,
      predPts: pred,
      obsFuturePts: obsFut,
      missingFutureCount: missingCount,
    };
  }, [forecast, revealed, plotW, plotH]);

  const toPath = (pts: { h: number; v: number }[]) =>
    pts
      .map(
        (p, i) => `${i === 0 ? "M" : "L"} ${xOf(p.h).toFixed(1)} ${yOf(p.v).toFixed(1)}`
      )
      .join(" ");

  const xTicks = useMemo(() => {
    const t: number[] = [];
    const step = Math.abs(minHour) >= 48 ? 12 : 6;
    for (let h = minHour; h <= 0; h += step) t.push(h);
    if (!t.includes(0)) t.push(0);
    [6, 12, 18, 24].forEach((h) => t.push(h));
    return Array.from(new Set(t)).sort((a, b) => a - b);
  }, [minHour]);

  return (
    <div className="p-4 rounded-xl bg-slate-900/80 border border-slate-800 space-y-2.5">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-1.5 font-semibold text-slate-200">
          <TrendingUp className="w-3.5 h-3.5 text-cyan-400" />
          <span>Dynamic Wind Intensity Forecast Chart (kt)</span>
        </div>
        <div className="flex flex-wrap items-center gap-3 text-[11px]">
          <span className="flex items-center gap-1.5 text-sky-400">
            <span className="w-3 h-0.5 bg-sky-400 inline-block" />
            <span>Past Obs</span>
          </span>
          <span className="flex items-center gap-1.5 text-cyan-300">
            <span
              className="w-3 h-0.5 inline-block"
              style={{ borderBottom: "2px dashed #22d3ee" }}
            />
            <span>Predicted (+6..+24h)</span>
          </span>
          {revealed ? (
            <span className="flex items-center gap-1.5 text-amber-400">
              <span
                className="w-3 h-0.5 inline-block"
                style={{ borderBottom: "2px dotted #f59e0b" }}
              />
              <span>Observed Future</span>
            </span>
          ) : (
            <span className="text-slate-500 italic">Observed future hidden</span>
          )}
        </div>
      </div>

      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto overflow-visible"
        role="img"
        aria-label="Dynamic wind intensity forecast chart comparing past observations, 24-hour model predictions, and optional revealed observed outcomes in knots"
      >
        {/* Shaded forecast zone (+0h to +24h) */}
        <rect
          x={xOf(0)}
          y={PAD_T}
          width={Math.max(0, xOf(maxHour) - xOf(0))}
          height={plotH}
          fill="#082f49"
          opacity={0.22}
        />

        {/* Horizontal gridlines */}
        {yTicks.map((t) => {
          const y = yOf(t);
          return (
            <g key={t}>
              <line
                x1={PAD_L}
                x2={W - PAD_R}
                y1={y}
                y2={y}
                stroke={t === 64 || t === 96 ? "#334155" : "#1e293b"}
                strokeDasharray={t === 64 || t === 96 ? "4 3" : undefined}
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

        {/* Vertical +0h issue line */}
        <line
          x1={xOf(0)}
          x2={xOf(0)}
          y1={PAD_T}
          y2={H - PAD_B}
          stroke="#64748b"
          strokeWidth={1.2}
          strokeDasharray="3 3"
        />
        <text
          x={xOf(0) + 4}
          y={PAD_T + 10}
          className="fill-slate-400 text-[9px] font-mono"
        >
          Issue +0h
        </text>

        {/* Active horizon vertical cursor */}
        <line
          x1={xOf(activeHorizon)}
          x2={xOf(activeHorizon)}
          y1={PAD_T}
          y2={H - PAD_B}
          stroke="#22d3ee"
          strokeWidth={1.5}
          opacity={0.75}
        />

        {/* Past observed track */}
        {pastPts.length > 1 && (
          <path d={toPath(pastPts)} fill="none" stroke="#38bdf8" strokeWidth={2} />
        )}
        {pastPts.map((p, idx) => (
          <circle
            key={`past-${idx}`}
            cx={xOf(p.h)}
            cy={yOf(p.v)}
            r={3.2}
            fill="#38bdf8"
            stroke="#082f49"
            strokeWidth={1}
          >
            <title>{`Past ${p.h.toFixed(1)}h: ${p.v.toFixed(1)} kt`}</title>
          </circle>
        ))}

        {/* Model predicted forecast (+0h -> +24h) */}
        {predPts.length > 1 && (
          <path
            d={toPath(predPts)}
            fill="none"
            stroke="#22d3ee"
            strokeWidth={2.5}
            strokeDasharray="5 3"
          />
        )}
        {predPts.map((p) => {
          const isActive = p.h === activeHorizon;
          return (
            <circle
              key={`pred-${p.h}`}
              cx={xOf(p.h)}
              cy={yOf(p.v)}
              r={isActive ? 6 : 4.2}
              className="cursor-pointer"
              fill={isActive ? "#ffffff" : "#06b6d4"}
              stroke={isActive ? "#22d3ee" : "#ffffff"}
              strokeWidth={isActive ? 2.5 : 1.3}
              onClick={() => onSelectHorizon(p.h)}
            >
              <title>{`Predicted +${p.h}h: ${p.v.toFixed(1)} kt`}</title>
            </circle>
          );
        })}

        {/* Revealed observed future outcomes (STRICTLY ONLY WHEN revealed === true) */}
        {revealed && obsFuturePts.length > 1 && (
          <path
            d={toPath(obsFuturePts)}
            fill="none"
            stroke="#f59e0b"
            strokeWidth={2.2}
            strokeDasharray="2 3"
          />
        )}
        {revealed &&
          obsFuturePts.map((p) => (
            <rect
              key={`obs-${p.h}`}
              x={xOf(p.h) - 3.5}
              y={yOf(p.v) - 3.5}
              width={7}
              height={7}
              transform={`rotate(45 ${xOf(p.h)} ${yOf(p.v)})`}
              fill="#f59e0b"
              stroke="#ffffff"
              strokeWidth={1}
            >
              <title>{`Observed +${p.h}h: ${p.v.toFixed(1)} kt`}</title>
            </rect>
          ))}

        {/* X-axis horizon ticks */}
        {xTicks.map((h) => (
          <text
            key={h}
            x={xOf(h)}
            y={H - 8}
            textAnchor="middle"
            className={
              h === activeHorizon
                ? "fill-cyan-300 text-[10px] font-mono font-bold"
                : "fill-slate-500 text-[10px] font-mono"
            }
          >
            {h > 0 ? `+${h}h` : `${h}h`}
          </text>
        ))}
      </svg>

      {revealed && missingFutureCount > 0 && (
        <div className="text-[11px] text-amber-300/90 font-mono">
          Note: {missingFutureCount} of 4 future horizons have no observed best-track target (storm dissipated / record ended); missing horizons are not interpolated.
        </div>
      )}
    </div>
  );
}

