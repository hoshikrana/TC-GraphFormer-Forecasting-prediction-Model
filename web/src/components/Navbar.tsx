"use client";

import React, { useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Menu, X, ExternalLink } from "lucide-react";

const NAV_ITEMS = [
  { href: "/", label: "Overview" },
  { href: "/storms/", label: "Storm Explorer" },
  { href: "/forecast/", label: "Forecast Studio" },
  { href: "/sensors/", label: "Sensors" },
  { href: "/architecture/", label: "Architecture" },
  { href: "/research/", label: "Research" },
];

export default function Navbar() {
  const pathname = usePathname();
  const [mobileOpen, setMobileOpen] = useState(false);

  return (
    <header className="sticky top-0 z-50 w-full border-b border-[#263545] bg-[#0D141C]/95 backdrop-blur-sm">
      {/* Compact Non-Operational Advisory Strip */}
      <div className="bg-[#131D27] border-b border-[#263545] px-4 py-1 text-center text-[11px] text-[#B8C5D1]">
        <span className="font-semibold text-[#E7EDF3]">Scientific Research Showcase:</span>{" "}
        Retrospective historical model evaluation only. Not for active emergency guidance.
      </div>

      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="flex items-center justify-between h-14 gap-4">
          {/* Brand Wordmark */}
          <Link href="/" className="flex items-center gap-2.5 shrink-0 group">
            <span
              className="w-7 h-7 rounded-md bg-[#17212C] border border-[#2F4255] flex items-center justify-center text-[11px] font-mono font-semibold text-[#4CA6A2] group-hover:border-[#4CA6A2] transition-colors"
              aria-hidden="true"
            >
              TC
            </span>
            <div className="flex flex-col leading-tight">
              <span className="font-semibold text-sm tracking-tight text-[#E7EDF3] whitespace-nowrap">
                TC-GraphFormer
              </span>
              <span className="text-[10px] font-mono text-[#8D9BA8] tracking-wide uppercase whitespace-nowrap">
                Historical Cyclone Workbench
              </span>
            </div>
          </Link>

          {/* Desktop Navigation (lg+ prevents tablet 768px overflow) */}
          <nav aria-label="Primary navigation" className="hidden lg:flex items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const isActive =
                pathname === item.href ||
                (item.href !== "/" && pathname?.startsWith(item.href));
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  aria-current={isActive ? "page" : undefined}
                  className={`px-3 py-1.5 rounded-md text-sm font-medium whitespace-nowrap transition-colors ${
                    isActive
                      ? "text-[#E7EDF3] bg-[#17212C] border border-[#4CA6A2]/50"
                      : "text-[#8D9BA8] border border-transparent hover:text-[#E7EDF3] hover:bg-[#17212C]/60"
                  }`}
                >
                  {item.label}
                </Link>
              );
            })}
          </nav>

          {/* Repository Link & Mobile/Tablet Drawer Trigger */}
          <div className="flex items-center gap-2 shrink-0">
            <a
              href="https://github.com/hoshikrana/TC-GraphFormer-Forecasting-prediction-Model"
              target="_blank"
              rel="noreferrer"
              className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-mono font-medium text-[#B8C5D1] bg-[#17212C] border border-[#263545] hover:border-[#3D546B] hover:text-[#E7EDF3] transition-colors whitespace-nowrap"
            >
              <span>GitHub</span>
              <ExternalLink className="w-3 h-3 text-[#8D9BA8]" />
            </a>

            <button
              type="button"
              onClick={() => setMobileOpen(!mobileOpen)}
              className="lg:hidden p-2 rounded-md text-[#B8C5D1] hover:text-[#E7EDF3] hover:bg-[#17212C] border border-transparent hover:border-[#263545]"
              aria-label="Toggle navigation menu"
              aria-expanded={mobileOpen}
            >
              {mobileOpen ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
            </button>
          </div>
        </div>
      </div>

      {/* Tablet & Mobile Drawer */}
      {mobileOpen && (
        <nav
          aria-label="Mobile navigation"
          className="lg:hidden border-t border-[#263545] bg-[#0D141C] px-4 pt-2 pb-4 space-y-1"
        >
          {NAV_ITEMS.map((item) => {
            const isActive =
              pathname === item.href ||
              (item.href !== "/" && pathname?.startsWith(item.href));
            return (
              <Link
                key={item.href}
                href={item.href}
                onClick={() => setMobileOpen(false)}
                aria-current={isActive ? "page" : undefined}
                className={`block px-3 py-2.5 rounded-md text-sm font-medium ${
                  isActive
                    ? "text-[#E7EDF3] bg-[#17212C] border border-[#4CA6A2]/50"
                    : "text-[#8D9BA8] hover:text-[#E7EDF3] hover:bg-[#17212C]"
                }`}
              >
                {item.label}
              </Link>
            );
          })}
          <a
            href="https://github.com/hoshikrana/TC-GraphFormer-Forecasting-prediction-Model"
            target="_blank"
            rel="noreferrer"
            className="sm:hidden flex items-center justify-between px-3 py-2.5 rounded-md text-sm font-mono text-[#8D9BA8] hover:text-[#E7EDF3] hover:bg-[#17212C]"
          >
            <span>Source Code (GitHub)</span>
            <ExternalLink className="w-3.5 h-3.5" />
          </a>
        </nav>
      )}
    </header>
  );
}

