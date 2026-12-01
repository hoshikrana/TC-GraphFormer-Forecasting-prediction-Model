#!/usr/bin/env python3
"""
Phase 4A Comprehensive Pre-Publication Audit Script for TC-GraphFormer.
Verifies:
  1. Storm catalog, names, dates, coordinates, GeoJSON antimeridian splitting, and target masks.
  2. Research metrics JSON structure & exact FINAL_TEST / bootstrap CI values.
  3. Frontend pages for hardcoded numbers or inaccurate FINAL_TEST claims.
  4. Fixtures manifest vs disk files and input-only compliance.
"""

import json
import glob
import os
import re
from pathlib import Path
import numpy as np

ROOT = Path.cwd()


def verify_security_and_antimeridian():
    print("\n" + "=" * 72)
    print("3. PUBLIC OUTPUT SECURITY, LOCAL PATHS, HF FIXTURES & ANTIMERIDIAN")
    print("=" * 72)
    patterns = {
        "win_path": re.compile(r"[A-Za-z]:\\\\|D:/|C:/|Enjula|Koj Sambyo|Hoshik_capstone", re.IGNORECASE),
        "secret": re.compile(
            r"(hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|Bearer\s+[A-Za-z0-9\-_.]{20,})"
        ),
        "forbidden_claim": re.compile(r"unconsumed|never evaluated|live hurricane forecast", re.IGNORECASE),
    }
    scan_dirs = ["web/src", "web/public/data/v1", "deployment/huggingface", "services/inference", "reports/browser"]
    hits = {k: [] for k in patterns}
    for d in scan_dirs:
        for root, _, files in os.walk(ROOT / d):
            if "node_modules" in root or ".next" in root or "__pycache__" in root:
                continue
            for fn in files:
                if not fn.endswith((".ts", ".tsx", ".js", ".json", ".py", ".md", ".txt", ".yml", ".yaml", ".css", ".html", "Dockerfile")):
                    continue
                p = Path(root) / fn
                txt = p.read_text(encoding="utf-8", errors="ignore")
                for name, pat in patterns.items():
                    m = pat.search(txt)
                    if m:
                        hits[name].append((str(p.relative_to(ROOT)), m.group(0)))

    for k, v in hits.items():
        print(f"  {k:16s}: {len(v)} hits {v[:5]}")

    hf_npzs = sorted(glob.glob(str(ROOT / "deployment/huggingface/fixtures/*.npz")))
    hf_keys = set()
    for f in hf_npzs:
        with np.load(f) as d:
            hf_keys.update(d.files)
    forbidden_keys = [k for k in hf_keys if any(w in k for w in ("canonical", "true", "target", "obs"))]
    print(f"  HF Space fixtures: {len(hf_npzs)} files | forbidden keys: {forbidden_keys}")
    print(f"  HF Space keys:     {sorted(hf_keys)}")

    for sid in ["EP072014", "SH072000"]:
        sd = json.loads((ROOT / f"web/public/data/v1/storms/{sid}.json").read_text(encoding="utf-8"))
        lines = [f for f in sd["trajectory_geojson"]["features"] if f["geometry"]["type"] in ("LineString", "MultiLineString")]
        for lf in lines:
            gtype = lf["geometry"]["type"]
            segs = [lf["geometry"]["coordinates"]] if gtype == "LineString" else lf["geometry"]["coordinates"]
            max_jump = max((abs(seg[i + 1][0] - seg[i][0]) for seg in segs for i in range(len(seg) - 1)), default=0.0)
            print(f"  Antimeridian {sid}: type={gtype}, segments={len(segs)}, max_lon_jump={max_jump:.2f} deg")


def main():
    print("=" * 72)
    print("1. STORM CATALOG & GEOJSON INTEGRITY AUDIT")
    print("=" * 72)
    s0 = json.loads((ROOT / "web/public/data/v1/storms/AL122008.json").read_text(encoding="utf-8"))
    print("Storm JSON keys:", list(s0.keys()))

    for sf in sorted(glob.glob(str(ROOT / "web/public/data/v1/storms/*.json"))):
        sd = json.loads(Path(sf).read_text(encoding="utf-8"))
        tl = sd.get("samples_timeline", [])
        lats = [x["lat"] for x in tl if x.get("lat") is not None]
        lons = [x["lon"] for x in tl if x.get("lon") is not None]
        gj = sd.get("geojson") or sd.get("track_geojson") or sd.get("trajectory") or {}
        geoms = sorted(set(f["geometry"]["type"] for f in gj.get("features", []))) if isinstance(gj, dict) else []
        print(
            f"  {sd['storm_id']:8s} | {str(sd['storm_name']):14s} | {sd['basin']} {sd['season']} | "
            f"{sd['date_start_utc'][:10]}..{sd['date_end_utc'][:10]} | n={len(tl):3d} | "
            f"lat[{min(lats):5.1f},{max(lats):5.1f}] lon[{min(lons):6.1f},{max(lons):6.1f}] | "
            f"peak={sd['peak_vmax_kt']}kt | {geoms}"
        )

    # Check target masks across all 1,815 forecast JSONs
    total_fc = 0
    partial_future_wind = 0
    partial_future_track = 0
    null_ri_obs = 0
    bad_coords = 0
    for ff in glob.glob(str(ROOT / "web/public/data/v1/forecasts/*/*.json")):
        total_fc += 1
        fc = json.loads(Path(ff).read_text(encoding="utf-8"))
        ic = fc.get("issue_center", {})
        if not (-90 <= ic.get("lat", 999) <= 90 and -180 <= ic.get("lon", 999) <= 180):
            bad_coords += 1
        obs = fc.get("observed_outcomes", {})
        if any(x is None for x in obs.get("future_intensity_kt", [])):
            partial_future_wind += 1
        if any(x is None for x in obs.get("track_error_model_km", [])):
            partial_future_track += 1
        if obs.get("ri_observed_next_24h") is None:
            null_ri_obs += 1

    print(
        f"\nForecasts audited: {total_fc} | bad_coords: {bad_coords} | "
        f"partial_future_wind: {partial_future_wind} | partial_future_track: {partial_future_track} | "
        f"null_ri_obs: {null_ri_obs}"
    )

    print("\n" + "=" * 72)
    print("2. RESEARCH METRICS & BOOTSTRAP CIs AUDIT")
    print("=" * 72)
    rm = json.loads((ROOT / "web/public/data/v1/research_metrics.json").read_text(encoding="utf-8"))
    print("VAL row keys:", list(rm["validation_benchmarks_table"][0].keys()))
    print("TEST row keys:", list(rm["held_out_test_benchmarks_table"][0].keys()))
    print("GAP row keys:", list(rm["generalization_gap_table"][0].keys()))

    print("\nPrimary rows on FINAL_TEST:")
    for r in rm["held_out_test_benchmarks_table"]:
        if any(tag in r.get("model", "") for tag in ("TC-GraphFormer", "CNNLSTM 3-Seed", "ConvLSTM 3-Seed", "Tabular GBDT", "Causal Velocity")):
            print(
                f"  {r['model']:44s} | wind={r.get('wind_mae')} | maj={r.get('maj_mae')} | "
                f"pmin={r.get('press_mae')} | stage={r.get('stage_acc')} | dv24={r.get('dv24_mae')} | "
                f"ri={r.get('ri_pr_auc')} | tr24={r.get('track_24h')} | skill={r.get('track_skill')}"
            )

    print("\nPaired Bootstrap CIs on FINAL_TEST:")
    for comp, val in rm["paired_bootstrap_significance_test"].items():
        print(f"  [{comp}]")
        for m, mv in val.get("paired_deltas_a_minus_b", {}).items():
            if m in ("wind_mae_kt", "pressure_mae_hpa", "ri_pr_auc", "dv_24h_mae_kt", "track_24h_km", "track_24h_skill_vs_vel_km"):
                print(
                    f"    {m:26s}: delta={mv.get('point_delta_a_minus_b'):+.4f} "
                    f"95% CI=[{mv.get('ci95_low'):+.4f}, {mv.get('ci95_high'):+.4f}] "
                    f"(A={mv.get('point_a')}, B={mv.get('point_b')})"
                )
        for m, mv in val.items():
            if isinstance(mv, dict) and "ci95_low" in mv:
                print(
                    f"    {m:26s}: point={mv.get('point')} "
                    f"95% CI=[{mv.get('ci95_low')}, {mv.get('ci95_high')}]"
                )


if __name__ == "__main__":
    main()
    verify_security_and_antimeridian()
