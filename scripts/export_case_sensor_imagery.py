#!/usr/bin/env python3
"""
TC-GraphFormer Case-Specific Satellite & Sensor Imagery Exporter (Phase 4D — Part 5).
Exports genuine calibrated physical observations directly from local processed
TC-PRIMED NetCDF-4 containers (data/processed/tcprimed_100gb/) into compact
publication-grade PNGs and a structured JSON manifest for the Sensor Explorer.

Strict Scientific Guardrails:
- Uses ONLY verified VAL partition storms and real processed NetCDF-4 data.
- Never fabricates radar reflectivity or fills missing satellite swaths.
- Explicitly renders out-of-swath / missing-data masks with hatch shading.
- Preserves exact observation timestamps, instrument/platform, variable names,
  physical units, spatial extents, and NetCDF provenance paths.
"""

import os
import sys
import json
import math
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd
import netCDF4 as nc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize

ROOT_DIR = Path.cwd()
OUT_ROOT = ROOT_DIR / "web" / "public" / "data" / "v1" / "sensor_cases"
SAMPLE_INDEX = ROOT_DIR / "reports" / "pipeline_100gb" / "sample_index.csv"

STORM_META = {
    "AL131998": {"name": "Mitch", "basin": "AL", "season": 1998, "highlight": "Category 5 Atlantic hurricane with TRMM PR Ku-band radar overpasses"},
    "EP072014": {"name": "Genevieve", "basin": "EP", "season": 2014, "highlight": "Long-lived antimeridian-crossing Category 5 Pacific cyclone"},
    "WP102018": {"name": "Maria", "basin": "WP", "season": 2018, "highlight": "Category 5 Western Pacific super typhoon with rapid intensification"},
    "AL122008": {"name": "Laura", "basin": "AL", "season": 2008, "highlight": "North Atlantic cyclone with TRMM PR Ku-band radar and AMSR-E swaths"},
    "WP262003": {"name": "Lupit", "basin": "WP", "season": 2003, "highlight": "Category 5 Western Pacific super typhoon with TRMM PR Ku-band radar"},
}


def _to_std_lon(lon: float) -> float:
    v = ((float(lon) + 180.0) % 360.0) - 180.0
    if v == -180.0 and float(lon) > 0:
        return 180.0
    return round(v, 4)


def _latlon_to_xy_km(lat: np.ndarray, lon: np.ndarray, lat0: float, lon0: float) -> Tuple[np.ndarray, np.ndarray]:
    R = 6371.0
    dlat = lat - lat0
    dlon = ((lon - lon0 + 180.0) % 360.0) - 180.0
    y = dlat * (math.pi / 180.0) * R
    x = dlon * (math.pi / 180.0) * R * max(1e-4, math.cos(math.radians(lat0)))
    return x, y


def _rasterize_swath(
    x: np.ndarray,
    y: np.ndarray,
    val: np.ndarray,
    extent_km: float = 500.0,
    grid_n: int = 128,
) -> Tuple[np.ndarray, float]:
    """Bin scattered swath pixels onto a storm-centered regular km grid without fabricating empty cells."""
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(val)
    if not np.any(mask):
        return np.full((grid_n, grid_n), np.nan, dtype=np.float32), 0.0

    xf = x[mask]
    yf = y[mask]
    vf = val[mask]

    in_box = (np.abs(xf) <= extent_km) & (np.abs(yf) <= extent_km)
    if not np.any(in_box):
        return np.full((grid_n, grid_n), np.nan, dtype=np.float32), 0.0

    xf, yf, vf = xf[in_box], yf[in_box], vf[in_box]
    ix = np.clip(((xf + extent_km) / (2.0 * extent_km) * grid_n).astype(int), 0, grid_n - 1)
    iy = np.clip(((yf + extent_km) / (2.0 * extent_km) * grid_n).astype(int), 0, grid_n - 1)

    accum = np.zeros((grid_n, grid_n), dtype=np.float64)
    counts = np.zeros((grid_n, grid_n), dtype=np.int32)
    np.add.at(accum, (iy, ix), vf)
    np.add.at(counts, (iy, ix), 1)

    grid = np.full((grid_n, grid_n), np.nan, dtype=np.float32)
    valid = counts > 0
    grid[valid] = (accum[valid] / counts[valid]).astype(np.float32)
    coverage_pct = round(float(np.mean(valid) * 100.0), 1)
    return grid, coverage_pct


def _plot_grid_png(
    grid: np.ndarray,
    out_path: Path,
    title: str,
    cbar_label: str,
    cmap_name: str,
    extent_km: float,
    vmin: float,
    vmax: float,
    use_log: bool = False,
    subtitle: str = "",
):
    fig, ax = plt.subplots(figsize=(4.4, 4.0), dpi=130)
    fig.patch.set_facecolor("#020617")
    ax.set_facecolor("#0f172a")

    # Background hatch showing missing / out-of-swath pixels explicitly
    ax.fill_between(
        [-extent_km, extent_km],
        -extent_km,
        extent_km,
        facecolor="#0f172a",
        edgecolor="#1e293b",
        hatch="///",
        linewidth=0.0,
        zorder=0,
    )

    cmap = plt.get_cmap(cmap_name).copy()
    cmap.set_bad(alpha=0.0)

    if use_log:
        plot_arr = np.where(np.isfinite(grid) & (grid > vmin), grid, np.nan)
        norm = LogNorm(vmin=vmin, vmax=vmax)
    else:
        plot_arr = grid
        norm = Normalize(vmin=vmin, vmax=vmax)

    im = ax.imshow(
        plot_arr,
        origin="lower",
        extent=[-extent_km, extent_km, -extent_km, extent_km],
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
        zorder=2,
    )

    # Storm center crosshair + 200 km reference ring
    ax.axhline(0, color="#94a3b8", lw=0.6, ls="--", alpha=0.5, zorder=3)
    ax.axvline(0, color="#94a3b8", lw=0.6, ls="--", alpha=0.5, zorder=3)
    ring = plt.Circle((0, 0), 200, fill=False, edgecolor="#e2e8f0", lw=0.8, ls=":", alpha=0.55, zorder=3)
    ax.add_patch(ring)
    ax.plot(0, 0, marker="+", color="#ffffff", markersize=7, markeredgewidth=1.4, zorder=4)

    ax.set_xlim(-extent_km, extent_km)
    ax.set_ylim(-extent_km, extent_km)
    ax.set_xlabel("East-West Offset (km)", color="#94a3b8", fontsize=8)
    ax.set_ylabel("North-South Offset (km)", color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#94a3b8", labelsize=7.5)
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    ax.set_title(title, color="#f8fafc", fontsize=9.5, fontweight="bold", pad=12)
    if subtitle:
        ax.text(
            0.5,
            1.015,
            subtitle,
            transform=ax.transAxes,
            ha="center",
            va="bottom",
            color="#94a3b8",
            fontsize=7,
        )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, color="#cbd5e1", fontsize=8)
    cbar.ax.tick_params(colors="#94a3b8", labelsize=7.5)
    cbar.outline.set_edgecolor("#334155")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)


def _select_pmw_channel(pmw_grp) -> Optional[Tuple[str, str, np.ndarray, np.ndarray, np.ndarray]]:
    """Pick the highest-resolution convective/inner-core PMW brightness temp channel available."""
    preferred_freqs = ["89.0H", "89.0V", "85.5H", "85.5V", "91.655H", "91.655V", "37.0H", "37.0V", "36.5H", "36.5V", "19.35H", "19.35V", "18.7H", "18.7V"]
    candidates = []
    for sg_name, sg in pmw_grp.groups.items():
        if "latitude" not in sg.variables or "longitude" not in sg.variables:
            continue
        for vname in sg.variables:
            if vname.startswith("TB_"):
                candidates.append((sg_name, vname, sg))

    if not candidates:
        return None

    def rank_key(item):
        _, vname, _ = item
        freq = vname.replace("TB_", "")
        if freq in preferred_freqs:
            return preferred_freqs.index(freq)
        return 999

    candidates.sort(key=rank_key)
    for sg_name, vname, sg in candidates:
        arr = np.asarray(sg.variables[vname][:], dtype=np.float64)
        arr = np.where((arr > 50.0) & (arr < 350.0), arr, np.nan)
        if np.isfinite(arr).sum() > 20:
            lat = np.asarray(sg.variables["latitude"][:], dtype=np.float64)
            lon = np.asarray(sg.variables["longitude"][:], dtype=np.float64)
            return sg_name, vname, lat, lon, arr
    return None


def export_sample_modalities(row: pd.Series, storm_dir: Path) -> Dict[str, Any]:
    sample_id = str(row["sample_id"])
    storm_id = str(row["storm_id"])
    nc_path = ROOT_DIR / str(row["processed_container_path"])
    grp_path = str(row["container_group_path"]).lstrip("/")
    lat0 = float(row["storm_latitude"])
    lon0 = float(row["storm_longitude"])
    sample_dir = storm_dir / sample_id

    modalities_out: Dict[str, Any] = {}
    with nc.Dataset(nc_path, "r") as ds:
        grp = ds[grp_path]

        # 1. IRWIN Geostationary Infrared
        if "infrared" in grp.groups and "IRWIN" in grp.groups["infrared"].variables:
            ir_g = grp.groups["infrared"]
            ir_arr = np.asarray(ir_g.variables["IRWIN"][:], dtype=np.float64)
            ir_arr = np.where((ir_arr > 150.0) & (ir_arr < 340.0), ir_arr, np.nan)
            x = np.asarray(ir_g.variables["x"][:], dtype=np.float64)
            y = np.asarray(ir_g.variables["y"][:], dtype=np.float64)
            grid, cov = _rasterize_swath(x, y, ir_arr, extent_km=400.0, grid_n=128)
            fin = grid[np.isfinite(grid)]
            if fin.size > 20:
                png = sample_dir / "irwin.png"
                _plot_grid_png(
                    grid,
                    png,
                    title="IRWIN 10.8 µm Cloud-Top Brightness Temp",
                    cbar_label="Brightness Temperature (K)",
                    cmap_name="inferno_r",
                    extent_km=400.0,
                    vmin=190.0,
                    vmax=300.0,
                    subtitle=f"{storm_id} • {row['timestamp_utc']} • Valid {cov:.1f}%",
                )
                modalities_out["irwin"] = {
                    "available": True,
                    "image_url": f"/data/v1/sensor_cases/{storm_id}/{sample_id}/irwin.png",
                    "variable": "infrared/IRWIN",
                    "units": "K",
                    "value_min": round(float(fin.min()), 1),
                    "value_max": round(float(fin.max()), 1),
                    "valid_coverage_pct": cov,
                    "spatial_extent": "±400 km storm-centered",
                    "colormap_label": "inferno_r (190–300 K; cold convective tops bright)",
                    "provenance": f"{grp_path}/infrared/IRWIN",
                }
            else:
                modalities_out["irwin"] = {"available": False, "reason": "No valid IRWIN brightness temperature pixels within ±400 km."}
        else:
            modalities_out["irwin"] = {"available": False, "reason": "Infrared group not observed for this overpass."}

        # 2. Passive Microwave (PMW)
        if "passive_microwave" in grp.groups:
            pmw_sel = _select_pmw_channel(grp.groups["passive_microwave"])
            if pmw_sel is not None:
                sg_name, vname, plat, plon, parr = pmw_sel
                px, py = _latlon_to_xy_km(plat, plon, lat0, lon0)
                grid, cov = _rasterize_swath(px, py, parr, extent_km=500.0, grid_n=76)
                fin = grid[np.isfinite(grid)]
                if fin.size > 20:
                    png = sample_dir / "pmw.png"
                    vmin = 140.0 if ("85" in vname or "89" in vname or "91" in vname or "H" in vname) else 180.0
                    vmax = 295.0
                    _plot_grid_png(
                        grid,
                        png,
                        title=f"Passive Microwave {vname} ({row['instrument']})",
                        cbar_label="Brightness Temperature (K)",
                        cmap_name="turbo",
                        extent_km=500.0,
                        vmin=vmin,
                        vmax=vmax,
                        subtitle=f"{storm_id} • {row['platform']} • Valid swath {cov:.1f}%",
                    )
                    modalities_out["pmw"] = {
                        "available": True,
                        "image_url": f"/data/v1/sensor_cases/{storm_id}/{sample_id}/pmw.png",
                        "variable": f"passive_microwave/{sg_name}/{vname}",
                        "units": "K",
                        "value_min": round(float(fin.min()), 1),
                        "value_max": round(float(fin.max()), 1),
                        "valid_coverage_pct": cov,
                        "spatial_extent": "±500 km storm-centered (hatched = out of swath)",
                        "colormap_label": f"turbo ({int(vmin)}–{int(vmax)} K)",
                        "provenance": f"{grp_path}/passive_microwave/{sg_name}/{vname}",
                    }
                else:
                    modalities_out["pmw"] = {"available": False, "reason": "No valid PMW pixels within ±500 km."}
            else:
                modalities_out["pmw"] = {"available": False, "reason": "No calibrated PMW TB channels present."}
        else:
            modalities_out["pmw"] = {"available": False, "reason": "Passive microwave swath not observed."}

        # 3. GPROF Surface Precipitation
        if "GPROF" in grp.groups and "surfacePrecipitation" in grp.groups["GPROF"].variables:
            gp = grp.groups["GPROF"]
            rain = np.asarray(gp.variables["surfacePrecipitation"][:], dtype=np.float64)
            rain = np.where((rain >= 0.0) & (rain < 300.0), rain, np.nan)
            gx = np.asarray(gp.variables["x"][:], dtype=np.float64)
            gy = np.asarray(gp.variables["y"][:], dtype=np.float64)
            grid, cov = _rasterize_swath(gx, gy, rain, extent_km=500.0, grid_n=92)
            fin = grid[np.isfinite(grid)]
            if fin.size > 20:
                png = sample_dir / "gprof.png"
                _plot_grid_png(
                    grid,
                    png,
                    title="GPROF Surface Rain Rate",
                    cbar_label="Surface Precipitation (mm/hr)",
                    cmap_name="YlGnBu",
                    extent_km=500.0,
                    vmin=0.2,
                    vmax=35.0,
                    use_log=True,
                    subtitle=f"{storm_id} • {row['instrument']} • Swath {cov:.1f}%",
                )
                modalities_out["gprof"] = {
                    "available": True,
                    "image_url": f"/data/v1/sensor_cases/{storm_id}/{sample_id}/gprof.png",
                    "variable": "GPROF/surfacePrecipitation",
                    "units": "mm/hr",
                    "value_min": round(float(fin.min()), 2),
                    "value_max": round(float(fin.max()), 2),
                    "valid_coverage_pct": cov,
                    "spatial_extent": "±500 km storm-centered (hatched = out of swath)",
                    "colormap_label": "YlGnBu log-scale (0.2–35 mm/hr)",
                    "provenance": f"{grp_path}/GPROF/surfacePrecipitation",
                }
            else:
                modalities_out["gprof"] = {"available": False, "reason": "No valid GPROF pixels within ±500 km."}
        else:
            modalities_out["gprof"] = {"available": False, "reason": "GPROF precipitation retrieval not observed."}

        # 4. Spaceborne Precipitation Radar (Ku-Band) — STRICTLY ONLY WHEN GENUINELY OBSERVED
        if (
            bool(row.get("has_radar"))
            and "radar_radiometer" in grp.groups
            and "correctedReflectFactor_Ku" in grp.groups["radar_radiometer"].variables
        ):
            rg = grp.groups["radar_radiometer"]
            refl_3d = np.asarray(rg.variables["correctedReflectFactor_Ku"][:], dtype=np.float64)
            refl_3d = np.where((refl_3d >= 10.0) & (refl_3d <= 75.0), refl_3d, np.nan)
            # Column-maximum reflectivity (composite dBZ) across vertical bins where finite
            with np.errstate(all="ignore"):
                col_max = np.nanmax(refl_3d, axis=0)
            rx = np.asarray(rg.variables["x"][:], dtype=np.float64)
            ry = np.asarray(rg.variables["y"][:], dtype=np.float64)
            grid, cov = _rasterize_swath(rx, ry, col_max, extent_km=350.0, grid_n=112)
            fin = grid[np.isfinite(grid)]
            if fin.size > 15:
                png = sample_dir / "radar.png"
                _plot_grid_png(
                    grid,
                    png,
                    title="Ku-Band Radar Column-Max Reflectivity",
                    cbar_label="Reflectivity Factor (dBZ)",
                    cmap_name="nipy_spectral",
                    extent_km=350.0,
                    vmin=12.0,
                    vmax=55.0,
                    subtitle=f"{storm_id} • {row['platform']} PR/DPR • Narrow swath {cov:.1f}%",
                )
                modalities_out["radar"] = {
                    "available": True,
                    "image_url": f"/data/v1/sensor_cases/{storm_id}/{sample_id}/radar.png",
                    "variable": "radar_radiometer/correctedReflectFactor_Ku (col-max)",
                    "units": "dBZ",
                    "value_min": round(float(fin.min()), 1),
                    "value_max": round(float(fin.max()), 1),
                    "valid_coverage_pct": cov,
                    "spatial_extent": "±350 km storm-centered (narrow ~250 km swath; hatched = not observed)",
                    "colormap_label": "nipy_spectral (12–55 dBZ)",
                    "provenance": f"{grp_path}/radar_radiometer/correctedReflectFactor_Ku",
                }
            else:
                modalities_out["radar"] = {
                    "available": False,
                    "reason": "Radar swath did not intersect significant precipitating echoes within ±350 km of vortex center.",
                }
        else:
            modalities_out["radar"] = {
                "available": False,
                "reason": "Not observed — spaceborne Ku-band precipitation radar (TRMM PR / GPM DPR) did not cover this overpass.",
            }

        # 5. ERA5 Synoptic Environment (Total Precipitable Water + MSLP contours)
        if "environmental_synoptic" in grp.groups:
            eg = grp.groups["environmental_synoptic"]
            if "precipitable_water" in eg.variables and "latitude" in eg.variables and "longitude" in eg.variables:
                pw = np.asarray(eg.variables["precipitable_water"][:], dtype=np.float64)
                mslp = np.asarray(eg.variables["pressure_msl"][:], dtype=np.float64) if "pressure_msl" in eg.variables else None
                sst = np.asarray(eg.variables["sst"][:], dtype=np.float64) if "sst" in eg.variables else None
                elat = np.asarray(eg.variables["latitude"][:], dtype=np.float64)
                elon = np.asarray(eg.variables["longitude"][:], dtype=np.float64)

                # Ensure ascending latitude order for origin='lower'
                if elat[0] > elat[-1]:
                    elat = elat[::-1]
                    pw = pw[::-1, :]
                    if mslp is not None:
                        mslp = mslp[::-1, :]
                    if sst is not None:
                        sst = sst[::-1, :]

                fin = pw[np.isfinite(pw)]
                sst_c_mean = None
                if sst is not None:
                    fsst = sst[np.isfinite(sst)]
                    if fsst.size > 0:
                        sst_c_mean = round(float(fsst.mean() - 273.15), 1)

                png = sample_dir / "era5.png"
                fig, ax = plt.subplots(figsize=(4.4, 4.0), dpi=130)
                fig.patch.set_facecolor("#020617")
                ax.set_facecolor("#0f172a")
                ext_lon = [float(elon.min()), float(elon.max())]
                ext_lat = [float(elat.min()), float(elat.max())]
                im = ax.imshow(
                    pw,
                    origin="lower",
                    extent=[ext_lon[0], ext_lon[1], ext_lat[0], ext_lat[1]],
                    cmap="viridis",
                    vmin=15.0,
                    vmax=75.0,
                    aspect="auto",
                )
                if mslp is not None and np.isfinite(mslp).sum() > 20:
                    cs = ax.contour(
                        elon,
                        elat,
                        mslp,
                        levels=8,
                        colors="#e2e8f0",
                        linewidths=0.7,
                        alpha=0.65,
                    )
                    ax.clabel(cs, inline=True, fontsize=6.5, fmt="%.0f")

                # Plot storm center
                lon_plot = lon0 if (ext_lon[0] <= lon0 <= ext_lon[1]) else _to_std_lon(lon0)
                ax.plot(lon_plot, lat0, marker="x", color="#22d3ee", markersize=8, markeredgewidth=2)
                ax.set_xlabel("Longitude (°E)", color="#94a3b8", fontsize=8)
                ax.set_ylabel("Latitude (°N)", color="#94a3b8", fontsize=8)
                ax.tick_params(colors="#94a3b8", labelsize=7.5)
                for spine in ax.spines.values():
                    spine.set_edgecolor("#334155")
                ax.set_title("ERA5 Precipitable Water & MSLP Contours", color="#f8fafc", fontsize=9.2, fontweight="bold", pad=12)
                sub_txt = f"{storm_id} • 0.25° ERA5 • Mean SST: {sst_c_mean}°C" if sst_c_mean is not None else f"{storm_id} • 0.25° ERA5"
                ax.text(0.5, 1.015, sub_txt, transform=ax.transAxes, ha="center", va="bottom", color="#94a3b8", fontsize=7)
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar.set_label("Precipitable Water (kg/m²)", color="#cbd5e1", fontsize=8)
                cbar.ax.tick_params(colors="#94a3b8", labelsize=7.5)
                cbar.outline.set_edgecolor("#334155")
                plt.tight_layout()
                png.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(png, dpi=130, facecolor=fig.get_facecolor())
                plt.close(fig)

                modalities_out["era5"] = {
                    "available": True,
                    "image_url": f"/data/v1/sensor_cases/{storm_id}/{sample_id}/era5.png",
                    "variable": "environmental_synoptic/precipitable_water + pressure_msl",
                    "units": "kg/m² (shading), hPa (contours)",
                    "value_min": round(float(fin.min()), 1),
                    "value_max": round(float(fin.max()), 1),
                    "mean_sst_c": sst_c_mean,
                    "valid_coverage_pct": round(float(np.mean(np.isfinite(pw)) * 100.0), 1),
                    "spatial_extent": "30° × 30° synoptic box (0.25° ERA5 grid)",
                    "colormap_label": "viridis (15–75 kg/m² PW) + MSLP isobars (hPa)",
                    "provenance": f"{grp_path}/environmental_synoptic",
                }
            else:
                modalities_out["era5"] = {"available": False, "reason": "ERA5 synoptic fields not present."}
        else:
            modalities_out["era5"] = {"available": False, "reason": "ERA5 synoptic group not present."}

    return {
        "sample_id": sample_id,
        "storm_id": storm_id,
        "timestamp_utc": str(row["timestamp_utc"]),
        "instrument": str(row["instrument"]),
        "platform": str(row["platform"]),
        "lat": round(lat0, 3),
        "lon": _to_std_lon(lon0),
        "vmax_kt": None if pd.isna(row["intensity_vmax_kt"]) else round(float(row["intensity_vmax_kt"]), 1),
        "pmin_hpa": None if pd.isna(row["central_min_pressure_hpa"]) else round(float(row["central_min_pressure_hpa"]), 1),
        "stage_raw": None if pd.isna(row["development_stage_raw"]) else str(row["development_stage_raw"]),
        "modalities": modalities_out,
    }


def main():
    print("=" * 68)
    print("TC-GRAPHFORMER CASE-SPECIFIC SENSOR IMAGERY EXPORTER (PHASE 4D)")
    print("=" * 68)
    df = pd.read_csv(SAMPLE_INDEX)
    val = df[df["partition"] == "VAL"].copy()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    storms_payload = []

    for storm_id, meta in STORM_META.items():
        sub = val[val["storm_id"] == storm_id].sort_values("timestamp_epoch").reset_index(drop=True)
        n_total = len(sub)

        # Availability summary across the storm's ENTIRE verified timeline
        avail_summary = {
            "total_overpasses": int(n_total),
            "ir_count": int(sub["has_ir"].sum()),
            "pmw_count": int(sub["has_pmw"].sum()),
            "gprof_count": int(sub["has_gprof"].sum()),
            "radar_count": int(sub["has_radar"].sum()),
            "era5_count": int(sub["has_causal_env"].sum()),
        }

        # Pick 3-4 representative verified observation times:
        #   - 1 radar+IR overpass if available (genuine Ku-band radar!)
        #   - 1 peak-intensity overpass (often without radar, demonstrating honest missingness)
        #   - 1 early/developing overpass (with IR+PMW+GPROF)
        selected_indices: List[int] = []
        radar_rows = sub.index[(sub["has_radar"] == True) & (sub["has_ir"] == True)].tolist()
        if radar_rows:
            selected_indices.append(radar_rows[len(radar_rows) // 2])
        else:
            radar_any = sub.index[sub["has_radar"] == True].tolist()
            if radar_any:
                selected_indices.append(radar_any[0])

        # Peak intensity with IR
        ir_sub = sub[sub["has_ir"] == True]
        if len(ir_sub) > 0:
            peak_idx = int(ir_sub["intensity_vmax_kt"].idxmax())
            if peak_idx not in selected_indices:
                selected_indices.append(peak_idx)
            # Early & late IR overpasses
            early_idx = int(ir_sub.index[max(0, len(ir_sub) // 6)])
            if early_idx not in selected_indices:
                selected_indices.append(early_idx)
            late_idx = int(ir_sub.index[min(len(ir_sub) - 1, (5 * len(ir_sub)) // 6)])
            if late_idx not in selected_indices and len(selected_indices) < 4:
                selected_indices.append(late_idx)

        selected_indices = sorted(selected_indices)[:4]
        print(f"\n[{storm_id} — {meta['name']}] Total obs={n_total}, radar={avail_summary['radar_count']} -> exporting {len(selected_indices)} overpasses...")

        storm_dir = OUT_ROOT / storm_id
        obs_records = []
        for idx in selected_indices:
            row = sub.iloc[idx]
            rec = export_sample_modalities(row, storm_dir)
            avail_list = [k for k, v in rec["modalities"].items() if v.get("available")]
            print(f"  ✓ {rec['sample_id']} ({rec['timestamp_utc']}) -> {avail_list}")
            obs_records.append(rec)

        storms_payload.append({
            "storm_id": storm_id,
            "storm_name": meta["name"],
            "basin": meta["basin"],
            "season": meta["season"],
            "highlight": meta["highlight"],
            "availability_summary": avail_summary,
            "observations": obs_records,
        })

    # Compute total exported asset size
    total_bytes = sum(p.stat().st_size for p in OUT_ROOT.rglob("*.png"))
    index_payload = {
        "schema_version": "1.0.0",
        "source_dataset": "NOAA TC-PRIMED 100 GB Processed NetCDF-4 Containers (VAL Partition)",
        "provenance_note": (
            "All imagery is rendered directly from calibrated physical variables in local "
            "processed TC-PRIMED NetCDF-4 containers (IRWIN K, PMW K, GPROF mm/hr, Ku-band Radar dBZ, ERA5 PW/MSLP/SST). "
            "Hatched areas indicate genuinely unmeasured / out-of-swath pixels. Radar is never synthesized when absent."
        ),
        "total_png_files": sum(1 for _ in OUT_ROOT.rglob("*.png")),
        "total_size_kb": round(total_bytes / 1024.0, 1),
        "storms": storms_payload,
    }

    index_path = OUT_ROOT / "index.json"
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    print("\n" + "=" * 68)
    print(f"Exported {index_payload['total_png_files']} calibrated PNGs ({index_payload['total_size_kb']} KB)")
    print(f"Manifest written to: {index_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()
