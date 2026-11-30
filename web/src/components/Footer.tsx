import React from "react";
import Link from "next/link";
import { ShieldAlert, ExternalLink, GitBranch, Database, FileText } from "lucide-react";

export default function Footer() {
  return (
    <footer className="border-t border-slate-900 bg-slate-950 text-slate-400 text-xs">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-10">
        <div className="grid grid-cols-1 md:grid-cols-4 gap-8">
          {/* Scientific Disclaimer */}
          <div className="md:col-span-2 space-y-3">
            <div className="flex items-center gap-2 text-slate-200 font-semibold text-sm">
              <ShieldAlert className="w-4 h-4 text-sky-400" />
              <span>Scientific Evaluation Notice</span>
            </div>
            <p className="text-slate-400 leading-relaxed">
              This platform provides a retrospective historical forecasting demonstration for the
              TC-GraphFormer research architecture. Predictions presented herein are generated from
              frozen model checkpoints evaluated against NOAA TC-PRIMED historical benchmarks and are
              <strong> not official meteorological forecasts or live storm advisories</strong>. For active cyclones,
              consult official national weather centers (NOAA NHC, JTWC, JMA).
            </p>
          </div>

          {/* Research & Provenance */}
          <div className="space-y-3">
            <h4 className="text-slate-200 font-semibold text-sm">Research Artifacts</h4>
            <ul className="space-y-2">
              <li>
                <a
                  href="/images/tc_graphformer_architecture.pdf"
                  download
                  className="flex items-center gap-1.5 hover:text-sky-300 transition-colors"
                >
                  <FileText className="w-3.5 h-3.5 text-sky-400" />
                  <span>Architecture Specification (PDF)</span>
                </a>
              </li>
              <li>
                <Link href="/research/" className="flex items-center gap-1.5 hover:text-sky-300 transition-colors">
                  <Database className="w-3.5 h-3.5 text-sky-400" />
                  <span>Benchmark Tables & Audit</span>
                </Link>
              </li>
              <li>
                <a
                  href="https://github.com/hoshikrana/TC-GraphFormer-Forecasting-prediction-Model"
                  target="_blank"
                  rel="noreferrer"
                  className="flex items-center gap-1.5 hover:text-sky-300 transition-colors"
                >
                  <GitBranch className="w-3.5 h-3.5 text-sky-400" />
                  <span>Source Code (GitHub)</span>
                  <ExternalLink className="w-3 h-3 text-slate-500" />
                </a>
              </li>
            </ul>
          </div>

          {/* Model Specification */}
          <div className="space-y-3 font-mono">
            <h4 className="text-slate-200 font-semibold text-sm font-sans">Model Details</h4>
            <p className="text-[11px] text-slate-400">
              Primary Model: S24 Seed 42 (Epoch 10)<br />
              Parameters: 2,977,797 (1.00x)<br />
              Dataset: 109 Storms (13,789 obs)<br />
              Validation Loss: 15.9896 (Global)<br />
              Held-Out Test Loss: 16.1952 (Ens)
            </p>
          </div>
        </div>

        <div className="mt-8 pt-6 border-t border-slate-900 flex flex-col sm:flex-row items-center justify-between gap-4 text-[11px] text-slate-400">
          <p>© 2026 TC-GraphFormer Research Team. Built for open academic reproducibility.</p>
          <p className="font-mono">NOAA TC-PRIMED · ECMWF ERA5 · NASA GPM / TRMM</p>
        </div>
      </div>
    </footer>
  );
}

