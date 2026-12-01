import React from "react";
import Link from "next/link";
import { ExternalLink } from "lucide-react";

export default function Footer() {
  return (
    <footer className="border-t border-[#263545] bg-[#0D141C] text-[#8D9BA8] text-xs">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-8">
          {/* Scientific Disclaimer */}
          <div className="md:col-span-2 space-y-2.5">
            <h4 className="text-[#E7EDF3] font-semibold text-xs uppercase tracking-wider">
              Scientific Evaluation Notice
            </h4>
            <p className="text-[#8D9BA8] leading-relaxed">
              This platform provides a retrospective historical forecasting demonstration for the
              TC-GraphFormer research architecture. Predictions are generated from frozen model
              checkpoints evaluated against NOAA TC-PRIMED historical benchmarks and are{" "}
              <strong className="text-[#E7EDF3] font-medium">
                not official meteorological forecasts or live storm advisories
              </strong>
              . For active cyclones, consult official national weather centers (NOAA NHC, JTWC, JMA).
            </p>
          </div>

          {/* Research & Provenance */}
          <div className="space-y-2.5">
            <h4 className="text-[#E7EDF3] font-semibold text-xs uppercase tracking-wider">
              Research Artifacts
            </h4>
            <ul className="space-y-2">
              <li>
                <a
                  href="/images/tc_graphformer_architecture.pdf"
                  download
                  className="hover:text-[#4CA6A2] transition-colors"
                >
                  Architecture Specification (PDF)
                </a>
              </li>
              <li>
                <Link href="/research/" className="hover:text-[#4CA6A2] transition-colors">
                  Benchmark Tables &amp; Audit
                </Link>
              </li>
              <li>
                <a
                  href="https://github.com/hoshikrana/TC-GraphFormer-Forecasting-prediction-Model"
                  target="_blank"
                  rel="noreferrer"
                  className="inline-flex items-center gap-1.5 hover:text-[#4CA6A2] transition-colors"
                >
                  <span>Source Code (GitHub)</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
              </li>
            </ul>
          </div>

          {/* Model Specification */}
          <div className="space-y-2.5">
            <h4 className="text-[#E7EDF3] font-semibold text-xs uppercase tracking-wider">
              Frozen Model Provenance
            </h4>
            <dl className="text-[11px] font-mono text-[#8D9BA8] space-y-1 tabular-nums">
              <div className="flex justify-between gap-2">
                <dt>Serving Checkpoint</dt>
                <dd className="text-[#E7EDF3]">S24 Seed 42 (Ep10)</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt>Parameters</dt>
                <dd className="text-[#E7EDF3]">2,977,797</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt>Dataset Span</dt>
                <dd className="text-[#E7EDF3]">109 Storms (1997–2025)</dd>
              </div>
              <div className="flex justify-between gap-2">
                <dt>VAL / TEST Loss</dt>
                <dd className="text-[#E7EDF3]">15.9896 / 16.1952</dd>
              </div>
            </dl>
          </div>
        </div>

        <div className="mt-6 pt-5 border-t border-[#1D2936] flex flex-col sm:flex-row items-center justify-between gap-3 text-[11px] text-[#8D9BA8]">
          <p>© 2026 TC-GraphFormer Research Team. Open academic reproducibility.</p>
          <p className="font-mono">NOAA TC-PRIMED · ECMWF ERA5 · NASA GPM / TRMM</p>
        </div>
      </div>
    </footer>
  );
}

