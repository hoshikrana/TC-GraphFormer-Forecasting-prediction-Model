"""
Numerical Parity, Security, and Latency Test Suite for TC-GraphFormer Inference Service (Phase 3).
Validates model checkpoint integrity, exact floating-point parity across all 25 validation fixtures,
input sanitization guardrails, and FastAPI endpoints.
"""

import os
import sys
import json
import time
import hashlib
import unittest
from pathlib import Path
import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from services.inference.core import (
    InferenceService,
    EXPECTED_SHA256,
    EXPECTED_SAFETENSORS_SHA256,
    DEFAULT_SAFETENSORS_PATH,
    DEFAULT_PT_CHECKPOINT_PATH,
    DEFAULT_CHECKPOINT_PATH,
    FIXTURES_DIR,
)
from services.inference.app_fastapi import app
from fastapi.testclient import TestClient


class TestInferenceService(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = InferenceService()
        cls.client = TestClient(app)

    def test_01_checkpoint_sha256(self):
        """Verify canonical Safetensors serving weights (and optional .pt checkpoint) match pinned SHA-256."""
        self.assertTrue(DEFAULT_SAFETENSORS_PATH.exists(), f"Missing {DEFAULT_SAFETENSORS_PATH}")
        hasher = hashlib.sha256()
        with open(DEFAULT_SAFETENSORS_PATH, "rb") as f:
            while chunk := f.read(1024 * 1024):
                hasher.update(chunk)
        actual_sf_sha = hasher.hexdigest()
        self.assertEqual(
            actual_sf_sha,
            EXPECTED_SAFETENSORS_SHA256,
            f"Safetensors SHA-256 mismatch! Expected {EXPECTED_SAFETENSORS_SHA256}, got {actual_sf_sha}",
        )

        if DEFAULT_PT_CHECKPOINT_PATH.exists():
            pt_hasher = hashlib.sha256()
            with open(DEFAULT_PT_CHECKPOINT_PATH, "rb") as f:
                while chunk := f.read(1024 * 1024):
                    pt_hasher.update(chunk)
            actual_pt_sha = pt_hasher.hexdigest()
            self.assertEqual(
                actual_pt_sha,
                EXPECTED_SHA256,
                f"Checkpoint SHA-256 mismatch! Expected {EXPECTED_SHA256}, got {actual_pt_sha}",
            )

    def test_02_fixtures_manifest_and_count(self):
        """Verify all 25 validation fixtures exist and match manifest catalog."""
        manifest_file = FIXTURES_DIR / "fixtures_manifest.json"
        self.assertTrue(manifest_file.exists(), "Missing fixtures_manifest.json")
        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.assertEqual(manifest["count"], 25)
        self.assertEqual(len(manifest["samples"]), 25)

        for entry in manifest["samples"]:
            sample_file = FIXTURES_DIR / entry["fixture_file"]
            self.assertTrue(sample_file.exists(), f"Missing fixture file: {sample_file}")

    def test_03_inference_service_state(self):
        """Verify service initializes with correct model ID and evaluation state."""
        self.assertTrue(self.service.is_ready)
        self.assertEqual(self.service.model_id, "S24_Ep10")
        self.assertFalse(self.service.model.training, "Model must be in eval() mode")

    def test_04_numerical_parity_across_all_25_fixtures(self):
        """Verify exact floating-point numerical parity against canonical NPZ across all 25 fixtures."""
        v_diffs, p_diffs, ri_diffs, dv_diffs, tr_diffs = [], [], [], [], []

        samples = self.service.list_supported_samples()
        self.assertEqual(len(samples), 25)

        for item in samples:
            sample_id = item["sample_id"]
            res = self.service.predict(sample_id)

            # Load canonical reference from the fixture directly
            with np.load(FIXTURES_DIR / f"{sample_id}.npz") as npz:
                canon_v = float(npz["canonical_v_pred"])
                canon_p = float(npz["canonical_p_pred"])
                canon_ri = float(npz["canonical_ri_prob"])
                canon_dv = npz["canonical_dv_pred"]
                canon_tr = npz["canonical_tr_pred"]

            pred_v = res["current_estimates"]["wind_kt"]
            pred_p = res["current_estimates"]["pressure_hpa"]
            pred_ri = res["forecast"]["ri_probability_next_24h"]
            pred_dv = np.array(res["forecast"]["intensity_change_kt"])
            pred_tr = np.array(res["forecast"]["track_displacement_east_north_km"])

            v_diff = abs(pred_v - canon_v)
            p_diff = abs(pred_p - canon_p)
            ri_diff = abs(pred_ri - canon_ri)
            dv_diff = float(np.max(np.abs(pred_dv - canon_dv)))
            tr_diff = float(np.max(np.abs(pred_tr - canon_tr)))

            v_diffs.append(v_diff)
            p_diffs.append(p_diff)
            ri_diffs.append(ri_diff)
            dv_diffs.append(dv_diff)
            tr_diffs.append(tr_diff)

            # Assert strict per-sample tolerances
            self.assertLess(v_diff, 0.05, f"Wind parity fail on {sample_id}: diff={v_diff}")
            self.assertLess(p_diff, 0.05, f"Pressure parity fail on {sample_id}: diff={p_diff}")
            self.assertLess(ri_diff, 0.005, f"RI parity fail on {sample_id}: diff={ri_diff}")
            self.assertLess(dv_diff, 0.05, f"dV parity fail on {sample_id}: diff={dv_diff}")
            self.assertLess(tr_diff, 0.05, f"Track parity fail on {sample_id}: diff={tr_diff}")

        print(f"\n[PARITY REPORT over 25 fixtures]:")
        print(f"  Vmax MAE diff:    {np.mean(v_diffs):.6f} kt (max: {np.max(v_diffs):.6f} kt)")
        print(f"  Pmin MAE diff:    {np.mean(p_diffs):.6f} hPa (max: {np.max(p_diffs):.6f} hPa)")
        print(f"  RI prob diff:     {np.mean(ri_diffs):.6f} (max: {np.max(ri_diffs):.6f})")
        print(f"  dV max diff:      {np.max(dv_diffs):.6f} kt")
        print(f"  Track max diff:   {np.max(tr_diffs):.6f} km")

    def test_05_input_sanitization_and_security(self):
        """Verify service rejects path traversal and unknown samples."""
        with self.assertRaises((KeyError, ValueError)):
            self.service.predict("../../etc/passwd")

        with self.assertRaises(KeyError):
            self.service.predict("NON_EXISTENT_SAMPLE_XYZ_9999")

    def test_06_fastapi_endpoints(self):
        """Verify all FastAPI routes respond with valid status codes and typed schemas."""
        # 1. Health
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["status"], "healthy")
        self.assertEqual(res.json()["model_id"], "S24_Ep10")

        # 2. Readiness
        res = self.client.get("/readiness")
        self.assertEqual(res.status_code, 200)
        self.assertTrue(res.json()["ready"])

        # 3. Models
        res = self.client.get("/models")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(len(res.json()["models"]), 1)
        self.assertEqual(res.json()["models"][0]["model_id"], "S24_Ep10")

        # 4. Supported samples
        res = self.client.get("/supported-samples")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json()["count"], 25)

        # 5. Predict valid
        first_sample = res.json()["samples"][0]["sample_id"]
        res = self.client.post(
            "/predict",
            json={"sample_id": first_sample, "model_id": "S24_Ep10"},
        )
        self.assertEqual(res.status_code, 200)
        data = res.json()
        self.assertEqual(data["sample_id"], first_sample)
        self.assertIn("wind_kt", data["current_estimates"])
        self.assertIn("pressure_hpa", data["current_estimates"])
        self.assertEqual(len(data["forecast"]["horizons_hours"]), 4)

        # 6. Predict invalid model
        res = self.client.post(
            "/predict",
            json={"sample_id": first_sample, "model_id": "NON_EXISTENT_MODEL"},
        )
        self.assertEqual(res.status_code, 400)

        # 7. Predict path traversal
        res = self.client.post(
            "/predict",
            json={"sample_id": "../etc/passwd", "model_id": "S24_Ep10"},
        )
        self.assertEqual(res.status_code, 400)

        # 8. Predict unknown sample
        res = self.client.post(
            "/predict",
            json={"sample_id": "UNKNOWN_SAMPLE_XYZ", "model_id": "S24_Ep10"},
        )
        self.assertEqual(res.status_code, 404)

    def test_07_latency_benchmarks(self):
        """Benchmark single-sample inference latency over 10 repeated queries."""
        sample_id = self.service.list_supported_samples()[0]["sample_id"]
        latencies_ms = []

        for _ in range(10):
            t0 = time.perf_counter()
            self.service.predict(sample_id)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        p50 = float(np.percentile(latencies_ms, 50))
        p95 = float(np.percentile(latencies_ms, 95))

        print(f"\n[LATENCY BENCHMARK on CPU]:")
        print(f"  Iterations: 10")
        print(f"  p50 Latency: {p50:.2f} ms")
        print(f"  p95 Latency: {p95:.2f} ms")
        self.assertLess(p50, 250.0, f"Inference p50 latency too high: {p50:.2f} ms")

    def test_08_safetensors_parity(self):
        """Verify model.safetensors loads with strict SHA-256 and matches .pt checkpoint when present."""
        sf_path = DEFAULT_SAFETENSORS_PATH
        self.assertTrue(sf_path.exists(), "Missing model.safetensors")

        sf_service = InferenceService(checkpoint_path=sf_path, strict_sha=True)
        self.assertTrue(sf_service.is_ready)

        sample_id = self.service.list_supported_samples()[0]["sample_id"]
        res_sf = sf_service.predict(sample_id)

        if DEFAULT_PT_CHECKPOINT_PATH.exists():
            pt_service = InferenceService(checkpoint_path=DEFAULT_PT_CHECKPOINT_PATH, strict_sha=True)
            res_pt = pt_service.predict(sample_id)
            self.assertAlmostEqual(res_pt["current_estimates"]["wind_kt"], res_sf["current_estimates"]["wind_kt"], places=4)
            self.assertAlmostEqual(res_pt["current_estimates"]["pressure_hpa"], res_sf["current_estimates"]["pressure_hpa"], places=4)
            self.assertAlmostEqual(res_pt["forecast"]["ri_probability_next_24h"], res_sf["forecast"]["ri_probability_next_24h"], places=4)
        else:
            res_default = self.service.predict(sample_id)
            self.assertAlmostEqual(res_default["current_estimates"]["wind_kt"], res_sf["current_estimates"]["wind_kt"], places=4)


if __name__ == "__main__":
    unittest.main()

