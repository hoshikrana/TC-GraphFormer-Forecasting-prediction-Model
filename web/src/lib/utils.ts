import { type ClassValue, clsx } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export function getSaffirSimpsonCategory(vmaxKt: number | null): {
  label: string;
  category: string;
  color: string;
  bgColor: string;
  borderColor: string;
} {
  if (vmaxKt === null || vmaxKt === undefined) {
    return {
      label: "Unknown",
      category: "N/A",
      color: "text-slate-400",
      bgColor: "bg-slate-800",
      borderColor: "border-slate-700",
    };
  }

  if (vmaxKt < 34) {
    return {
      label: "TD",
      category: "Tropical Depression",
      color: "text-slate-300",
      bgColor: "bg-slate-800",
      borderColor: "border-slate-600",
    };
  } else if (vmaxKt < 64) {
    return {
      label: "TS",
      category: "Tropical Storm",
      color: "text-sky-300",
      bgColor: "bg-sky-950/80",
      borderColor: "border-sky-700",
    };
  } else if (vmaxKt < 83) {
    return {
      label: "Cat 1",
      category: "Category 1 Hurricane",
      color: "text-amber-300",
      bgColor: "bg-amber-950/80",
      borderColor: "border-amber-700",
    };
  } else if (vmaxKt < 96) {
    return {
      label: "Cat 2",
      category: "Category 2 Hurricane",
      color: "text-orange-300",
      bgColor: "bg-orange-950/80",
      borderColor: "border-orange-700",
    };
  } else if (vmaxKt < 113) {
    return {
      label: "Cat 3",
      category: "Category 3 Major Hurricane",
      color: "text-red-300",
      bgColor: "bg-red-950/80",
      borderColor: "border-red-700",
    };
  } else if (vmaxKt < 137) {
    return {
      label: "Cat 4",
      category: "Category 4 Major Hurricane",
      color: "text-rose-300",
      bgColor: "bg-rose-950/80",
      borderColor: "border-rose-700",
    };
  } else {
    return {
      label: "Cat 5",
      category: "Category 5 Super Typhoon",
      color: "text-fuchsia-300",
      bgColor: "bg-fuchsia-950/80",
      borderColor: "border-fuchsia-700",
    };
  }
}

// Alias for backwards compatibility
export const formatVmaxCategory = getSaffirSimpsonCategory;

export function getBasinFullName(code: string): string {
  const basins: Record<string, string> = {
    AL: "North Atlantic",
    EP: "Eastern Pacific",
    CP: "Central Pacific",
    WP: "Western North Pacific",
    IO: "North Indian Ocean",
    NI: "North Indian Ocean",
    SI: "South Indian Ocean",
    SP: "South Pacific",
    SH: "Southern Hemisphere",
  };
  return basins[code] || code;
}

export const formatBasin = getBasinFullName;

export function formatUtcIso(isoStr: string | null | undefined): string {
  if (!isoStr) return "N/A";
  try {
    const d = new Date(isoStr);
    if (isNaN(d.getTime())) return isoStr;
    const yyyy = d.getUTCFullYear();
    const mm = String(d.getUTCMonth() + 1).padStart(2, "0");
    const dd = String(d.getUTCDate()).padStart(2, "0");
    const hh = String(d.getUTCHours()).padStart(2, "0");
    const min = String(d.getUTCMinutes()).padStart(2, "0");
    return `${yyyy}-${mm}-${dd} ${hh}:${min} UTC`;
  } catch {
    return isoStr;
  }
}

export const formatDate = formatUtcIso;
