"use client";

import React, { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import {
  Compass,
  Radar,
  Activity,
  Layers,
  Cpu,
  BarChart3,
  Menu,
  X,
  ExternalLink,
  ShieldAlert,
} from "lucide-react";

const NAV_ITEMS = [
  { href: "/", label: "Overview", icon: Compass },
  { href: "/storms/", label: "Storm Explorer", icon: Radar },
  { href: "/forecast/", label: "Forecast Studio", icon: Activity },
  { href: "/sensors/", label: "Sensors", icon: Layers },
  { href: "/architecture/", label: "Architecture", icon: Cpu },
  { href: "/research/", label: "Research", icon: BarChart3 },
];

export default function Navbar() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="sticky top-0 z-50 w-full border-b border-slate-800/80 bg-slate-950/80 backdrop-blur-md">
      {/* Top Advisory Bar */}
      <div className="bg-sky-950/40 border-b border-sky-900/30 px-4 py-1 text-center text-xs text-sky-300 flex items-center justify-center gap-2">
        <ShieldAlert className="w-3.5 h-3.5 text-sky-400 shrink-0" />
        <span>
          <strong>Scientific Research Showcase:</strong> Retrospective historical model evaluation only. Not for active emergency guidance.
        </span>
      </div>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-16">
          {/* Logo & Model Badge */}
          <div className="flex items-center gap-3">
            <Link href="/" className="flex items-center gap-2.5 group">
              <div className="w-9 h-9 rounded-lg bg-sky-500/10 border border-sky-500/30 flex items-center justify-center text-sky-400 group-hover:border-sky-400 group-hover:bg-sky-500/20 transition-all shadow-glow">
                <Radar className="w-5 h-5 animate-spin-slow" />
              </div>
              <div className="flex flex-col">
                <span className="font-bold text-base tracking-tight text-white group-hover:text-sky-300 transition-colors">
                  TC-GraphFormer
                </span>
                <span className="text-[10px] font-mono text-slate-400 tracking-wider uppercase">
                  Multi-Modal Deep Forecasting
                </span>
              </div>
            </Link>

            <span className="hidden xl:inline-flex items-center px-2 py-0.5 rounded text-[11px] font-mono bg-slate-900 border border-slate-700/60 text-slate-300">
              S24 Frozen · 2.98M
            </span>
          </div>

          {/* Desktop Navigation */}
          <nav className="hidden md:flex items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive = pathname === item.href || (item.href !== "/" && pathname?.startsWith(item.href));
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-sm font-medium transition-all ${
                    isActive
                      ? "text-sky-300 bg-sky-950/60 border border-sky-800/60 shadow-glow"
                      : "text-slate-400 hover:text-slate-200 hover:bg-slate-900/60"
                  }`}
                >
                  <Icon className={`w-4 h-4 ${isActive ? "text-sky-400" : "text-slate-500"}`} />
                  {item.label}
                </Link>
              );
            })}
          </nav>

          {/* External Links & Mobile Menu Button */}
          <div className="flex items-center gap-2">
            <a
              href="https://github.com/hoshikrana/TC-GraphFormer-Forecasting-prediction-Model"
              target="_blank"
              rel="noreferrer"
              className="hidden sm:flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-mono font-medium text-slate-300 bg-slate-900 border border-slate-800 hover:border-slate-700 hover:text-white transition-colors"
            >
              <span>GitHub</span>
              <ExternalLink className="w-3 h-3 text-slate-400" />
            </a>

            <button
              onClick={() => setMobileOpen(!mobileOpen)}
              className="md:hidden p-2 rounded-lg text-slate-400 hover:text-white hover:bg-slate-900 focus:outline-none"
              aria-label="Toggle navigation menu"
            >
              {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>
      </div>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="md:hidden border-b border-slate-800 bg-slate-950/95 px-4 pt-2 pb-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = pathname === item.href;
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                className={`flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium ${
                  isActive
                    ? "text-sky-300 bg-sky-950/70 border border-sky-800/80"
                    : "text-slate-400 hover:text-white hover:bg-slate-900"
                }`}
              >
                <Icon className="w-4 h-4 text-sky-400" />
                {item.label}
              </Link>
            );
          })}
        </div>
      )}
    </header>
  );
}

