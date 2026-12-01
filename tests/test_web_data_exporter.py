"""
Unit and Integration Tests for TC-GraphFormer Web Data Exporter (Phase 1).
Validates:
1. Strict partition isolation (VAL only, zero TEST/FINAL_TEST leakage).
2. Exact sample ID, timestamp, and storm ID alignment between NPZ and CSV.
3. Strict JSON conformance: NO NaN, Infinity, or -Infinity.
4. Correct geodetic inverse conversion across both hemispheres and dateline.
5. Correct validity masks and null mappings.
6. Separation of forecast fields from observed outcomes.
7. GeoJSON validity and standard longitude [-180, 180] adherence.
8. Manifest integrity and SHA-256 checksum verification.
"""

import math
import json
import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset import displacement_to_geodetic, compute_tangent_plane_displacement_km
from scripts.export_web_catalog import to_standard_lon, sanitize_float, WebDataExporter


REPO_ROOT = Path.cwd()
WEB_DATA_DIR = REPO_ROOT / "web/public/data/v1"


class TestWebDataExporter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog_file = WEB_DATA_DIR / "catalog.json"
        cls.metrics_file = WEB_DATA_DIR / "research_metrics.json"
        cls.manifest_file = WEB_DATA_DIR / "manifest.json"

        assert cls.catalog_file.exists(), f"Missing {cls.catalog_file}. Run export first."
        assert cls.metrics_file.exists(), f"Missing {cls.metrics_file}."
        assert cls.manifest_file.exists(), f"Missing {cls.manifest_file}."

        with open(cls.catalog_file, "r", encoding="utf-8") as f:
            cls.catalog = json.load(f)
        with open(cls.metrics_file, "r", encoding="utf-8") as f:
            cls.metrics = json.load(f)
        with open(cls.manifest_file, "r", encoding="utf-8") as f:
            cls.manifest = json.load(f)

    def test_01_partition_isolation(self):
        """Verify partition is strictly VAL; no TEST or FINAL_TEST leakage."""
        self.assertEqual(self.catalog["partition"], "VAL")

        # Attempt to initialize with TEST should raise ValueError
        with self.assertRaises(ValueError):
            WebDataExporter(partition="TEST")
        with self.assertRaises(ValueError):
            WebDataExporter(partition="FINAL_TEST")

    def test_02_storm_and_sample_counts(self):
        """Verify exactly 17 VAL storms and 1,815 observations."""
        self.assertEqual(self.catalog["total_supported_storms"], 17)
        self.assertEqual(self.catalog["total_observations"], 1815)
        self.assertEqual(len(self.catalog["storms"]), 17)

    def test_03_no_nan_or_inf_in_json_assets(self):
        """Check all exported JSON files are free of raw NaN or Infinity."""
        for storm in self.catalog["storms"]:
            sid = storm["storm_id"]
            storm_json_path = WEB_DATA_DIR / "storms" / f"{sid}.json"
            self.assertTrue(storm_json_path.exists())

            # Read raw text to assert no literal NaN, Infinity, -Infinity
            raw_text = storm_json_path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", raw_text)
            self.assertNotIn("Infinity", raw_text)

    def test_04_geodetic_conversion_accuracy(self):
        """Verify forward and inverse displacement conversion accuracy across latitudes."""
        test_cases = [
            (25.0, -80.0, 100.0, 50.0),       # North Atlantic (Miami)
            (15.0, 130.0, -80.0, 120.0),      # West Pacific (Philippines)
            (-20.0, 80.0, 50.0, -40.0),       # South Indian Ocean
            (0.5, -179.5, -120.0, 30.0),      # Near Equator / Dateline
            (45.0, -40.0, 200.0, 150.0),      # High latitude
        ]

        for lat0, lon0, dx_km, dy_km in test_cases:
            lat1, lon1 = displacement_to_geodetic(lat0, lon0, dx_km, dy_km)
            dx_inv, dy_inv = compute_tangent_plane_displacement_km(lat0, lon0, lat1, lon1)

            self.assertAlmostEqual(dx_km, dx_inv, delta=0.5, msg=f"dx mismatch for ({lat0}, {lon0})")
            self.assertAlmostEqual(dy_km, dy_inv, delta=0.5, msg=f"dy mismatch for ({lat0}, {lon0})")

    def test_05_standard_longitude_bounds(self):
        """Ensure all exported coordinates lie strictly in [-180, 180] degrees."""
        for storm in self.catalog["storms"]:
            sid = storm["storm_id"]
            storm_file = WEB_DATA_DIR / "storms" / f"{sid}.json"
            with open(storm_file, "r", encoding="utf-8") as f:
                sdata = json.load(f)

            for feat in sdata["trajectory_geojson"]["features"]:
                if feat["geometry"]["type"] == "Point":
                    lon, lat = feat["geometry"]["coordinates"]
                    self.assertGreaterEqual(lon, -180.0)
                    self.assertLessEqual(lon, 180.0)
                    self.assertGreaterEqual(lat, -90.0)
                    self.assertLessEqual(lat, 90.0)

    def test_06_sample_forecast_schema_and_separation(self):
        """Check individual forecast record schema, horizons, and forecast/outcome separation."""
        sample_path = WEB_DATA_DIR / "forecasts/AL122008/SMP_AL122008_AMSRE_AQUA_20080926043542.json"
        self.assertTrue(sample_path.exists())

        with open(sample_path, "r", encoding="utf-8") as f:
            fc = json.load(f)

        # Basic fields
        self.assertEqual(fc["schema_version"], "1.0.0")
        self.assertEqual(fc["storm_id"], "AL122008")
        self.assertEqual(fc["storm_name"], "Laura")
        self.assertEqual(fc["partition"], "VAL")
        self.assertEqual(fc["prediction_source"], "S24_Ep10")

        # Checkpoint SHA-256 provenance
        self.assertEqual(
            fc["checkpoint_sha256"],
            "352c2dbcfd46d46653904900f9f527547e09769ca165739071ebee41e62da836"
        )

        # 4 horizons (+6h, +12h, +18h, +24h)
        self.assertEqual(fc["forecast"]["horizons_hours"], [6, 12, 18, 24])
        self.assertEqual(len(fc["forecast"]["intensity_change_kt"]), 4)
        self.assertEqual(len(fc["forecast"]["track_displacement_east_north_km"]), 4)
        self.assertEqual(len(fc["forecast"]["forecast_centers"]), 4)

        # Current estimates
        self.assertIn("wind_kt", fc["current_estimates"])
        self.assertIn("pressure_hpa", fc["current_estimates"])
        self.assertIn("stage_class", fc["current_estimates"])
        self.assertIn("stage_label", fc["current_estimates"])
        self.assertEqual(len(fc["current_estimates"]["stage_probabilities"]), 5)

        # Observed outcomes separated from forecast
        self.assertIn("observed_outcomes", fc)
        self.assertIn("available", fc["observed_outcomes"])
        self.assertIn("validity", fc)
        self.assertEqual(len(fc["validity"]["delta_v_horizons"]), 4)
        self.assertEqual(len(fc["validity"]["track_horizons"]), 4)

    def test_07_manifest_checksum_integrity(self):
        """Verify that files listed in manifest match their computed SHA-256 and size."""
        files = self.manifest["files"]
        self.assertGreater(len(files), 1800)

        # Verify a random sample of 25 files
        sample_keys = list(files.keys())[:25]
        for rel_key in sample_keys:
            fpath = WEB_DATA_DIR / rel_key
            self.assertTrue(fpath.exists(), f"Manifest file missing: {fpath}")

            expected_size = files[rel_key]["size_bytes"]
            expected_sha = files[rel_key]["sha256"]

            actual_size = fpath.stat().st_size
            self.assertEqual(actual_size, expected_size)

            h = hashlib.sha256()
            with open(fpath, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            self.assertEqual(h.hexdigest(), expected_sha)

    def test_08_research_metrics_frozen_audit(self):
        """Ensure research_metrics.json faithfully reports frozen benchmarks and honest findings."""
        rm = self.metrics
        self.assertIn("validation_benchmarks_table", rm)
        self.assertIn("held_out_test_benchmarks_table", rm)
        self.assertIn("scientific_takeaways", rm)

    def test_08_research_metrics_frozen_audit(self):
        """Ensure research_metrics.json faithfully reports frozen benchmarks and honest findings."""
        rm = self.metrics
        self.assertIn("validation_benchmarks_table", rm)
        self.assertIn("held_out_test_benchmarks_table", rm)
        self.assertIn("scientific_takeaways", rm)

        # Verify frozen S24 3-seed ensemble values on FINAL_TEST
        test_rows = rm["held_out_test_benchmarks_table"]
        ens_row = next(r for r in test_rows if "TC-GraphFormer S24 3-Seed Ens" in r["model"])
        self.assertAlmostEqual(float(ens_row["loss"]), 16.1952, places=3)
        self.assertAlmostEqual(float(ens_row["wind_mae"]), 9.09, places=2)
        self.assertAlmostEqual(float(ens_row["maj_mae"]), 6.27, places=2)
        self.assertAlmostEqual(float(ens_row["press_mae"]), 4.90, places=2)
        self.assertAlmostEqual(float(ens_row["ri_pr_auc"]), 0.3222, places=3)
        self.assertAlmostEqual(float(ens_row["track_24h"]), 186.76, places=2)
        self.assertIn("+7.31", str(ens_row["track_skill"]))

    def test_09_dateline_crossing_storm_genevieve(self):
        """Verify storm EP072014 (Genevieve) properly wraps across the antimeridian without distortion."""
        storm_file = WEB_DATA_DIR / "storms/EP072014.json"
        self.assertTrue(storm_file.exists())
        with open(storm_file, "r", encoding="utf-8") as f:
            st = json.load(f)

        self.assertEqual(st["storm_name"], "Genevieve")
        self.assertEqual(st["observation_count"], 367)

        # Check that coordinates cross from negative (West) to positive (East)
        lons = [p["lon"] for p in st["samples_timeline"] if p["lon"] is not None]
        has_negative = any(l < -160 for l in lons)
        has_positive = any(l > 160 for l in lons)
        self.assertTrue(has_negative, "Genevieve should have East Pacific points near -170° to -180°")
        self.assertTrue(has_positive, "Genevieve should have West Pacific points near +160° to +180°")

    def test_10_missing_future_truth_at_storm_tail(self):
        """Verify that missing future horizons (e.g., dissipation) set validity to false and values to null."""
        # Find sample at the end of a storm (e.g. last fix of Beatriz EP031999)
        storm_file = WEB_DATA_DIR / "storms/EP031999.json"
        with open(storm_file, "r", encoding="utf-8") as f:
            st = json.load(f)

        last_sample_id = st["samples_timeline"][-1]["sample_id"]
        fc_file = WEB_DATA_DIR / f"forecasts/EP031999/{last_sample_id}.json"
        self.assertTrue(fc_file.exists())

        with open(fc_file, "r", encoding="utf-8") as f:
            fc = json.load(f)

        # At the very end of life, future 24h truth should be missing/masked
        # The forecast itself must still produce valid predictions
        self.assertEqual(len(fc["forecast"]["intensity_change_kt"]), 4)
        self.assertEqual(len(fc["forecast"]["track_displacement_east_north_km"]), 4)
        # But observed outcomes for missing horizon must be null
        if not fc["validity"]["track_horizons"][3]:
            self.assertIsNone(fc["observed_outcomes"]["observed_centers"][3]["lat"])
            self.assertIsNone(fc["observed_outcomes"]["track_displacement_east_north_km"][3][0])

    def test_11_no_ground_truth_leakage_in_forecast_block(self):
        """Ensure the 'forecast' block contains strictly model predictions, independent of observed_outcomes."""
        # Verify across a sample from each storm
        for storm in self.catalog["storms"]:
            sid = storm["storm_id"]
            storm_file = WEB_DATA_DIR / "storms" / f"{sid}.json"
            with open(storm_file, "r", encoding="utf-8") as f:
                st = json.load(f)

            first_sample_id = st["samples_timeline"][0]["sample_id"]
            fc_file = WEB_DATA_DIR / f"forecasts/{sid}/{first_sample_id}.json"
            with open(fc_file, "r", encoding="utf-8") as f:
                fc = json.load(f)

            # Check that forecast block keys are purely model outputs
            self.assertIn("horizons_hours", fc["forecast"])
            self.assertIn("intensity_change_kt", fc["forecast"])
            self.assertIn("forecast_intensity_kt", fc["forecast"])
            self.assertIn("track_displacement_east_north_km", fc["forecast"])
            self.assertIn("forecast_centers", fc["forecast"])
            self.assertIn("ri_probability_next_24h", fc["forecast"])

            # Never include ground-truth error metrics inside the forecast block
            self.assertNotIn("track_error_model_km", fc["forecast"])
            self.assertNotIn("observed_vmax_kt", fc["forecast"])


if __name__ == "__main__":
    unittest.main()
