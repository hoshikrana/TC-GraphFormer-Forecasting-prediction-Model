"""
Core PyTorch Inference Service for TC-GraphFormer (Phase 3).
Loads verified model checkpoints with cryptographic SHA-256 integrity checks,
consumes allowlisted input-only fixtures, and produces typed forecast responses
matching the production contract.
"""

import os
import sys
import time
import json
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import numpy as np
import torch

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.tc_graphformer import TCGraphFormer
from src.data.dataset import displacement_to_geodetic

CANONICAL_STAGE_LABELS = ["TD", "TS", "Cat 1-2", "Cat 3-4", "Cat 5"]
CANONICAL_STAGE_NAMES = [
    "Tropical Depression",
    "Tropical Storm",
    "Category 1-2 Hurricane",
    "Category 3-4 Major Hurricane",
    "Category 5 Super Typhoon",
]

EXPECTED_SHA256 = "352c2dbcfd46d46653904900f9f527547e09769ca165739071ebee41e62da836"
EXPECTED_SAFETENSORS_SHA256 = "c80323a760d521a85d325d37d487e86ac3308556f7128982601aaf52b5eadde7"
DEFAULT_SAFETENSORS_PATH = REPO_ROOT / "services" / "inference" / "model.safetensors"
DEFAULT_PT_CHECKPOINT_PATH = REPO_ROOT / "checkpoints" / "tcprimed_100gb_exp_s24" / "best_checkpoint.pt"
DEFAULT_CHECKPOINT_PATH = (
    DEFAULT_SAFETENSORS_PATH if DEFAULT_SAFETENSORS_PATH.exists() else DEFAULT_PT_CHECKPOINT_PATH
)
FIXTURES_DIR = REPO_ROOT / "services" / "inference" / "fixtures"


class InferenceService:
    def __init__(
        self,
        checkpoint_path: Optional[Path] = None,
        fixtures_dir: Optional[Path] = None,
        device: str = "cpu",
        strict_sha: bool = True,
    ):
        self.device = torch.device(device)
        self.checkpoint_path = Path(checkpoint_path or DEFAULT_CHECKPOINT_PATH)
        self.fixtures_dir = Path(fixtures_dir or FIXTURES_DIR)
        self.strict_sha = strict_sha

        self.model: Optional[TCGraphFormer] = None
        self.model_id = "S24_Ep10"
        self.model_version = "1.0.0"
        self.checkpoint_sha256: Optional[str] = None
        self.is_ready = False
        self.allowlisted_samples: Dict[str, Dict[str, Any]] = {}

        self._load_fixtures_manifest()
        self._load_model()

    def _load_fixtures_manifest(self):
        manifest_path = self.fixtures_dir / "fixtures_manifest.json"
        if manifest_path.exists():
            with open(manifest_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                for item in data.get("samples", []):
                    self.allowlisted_samples[item["sample_id"]] = item

    def _compute_sha256(self, path: Path) -> str:
        hasher = hashlib.sha256()
        with open(path, "rb") as f:
            while chunk := f.read(1024 * 1024):
                hasher.update(chunk)
        return hasher.hexdigest()

    def _load_model(self):
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found at: {self.checkpoint_path}")

        print(f"[INFERENCE] Verifying checkpoint checksum: {self.checkpoint_path.name}")
        self.checkpoint_sha256 = self._compute_sha256(self.checkpoint_path)
        expected_hash = (
            EXPECTED_SAFETENSORS_SHA256
            if str(self.checkpoint_path).endswith(".safetensors")
            else EXPECTED_SHA256
        )
        if self.strict_sha and self.checkpoint_sha256 != expected_hash:
            raise ValueError(
                f"Checkpoint SHA-256 mismatch! Expected {expected_hash}, got {self.checkpoint_sha256}"
            )

        print(f"[INFERENCE] Instantiating TCGraphFormer (d_model=128, num_stages=5)...")
        self.model = TCGraphFormer(d_model=128, num_stages=5).to(self.device)

        if str(self.checkpoint_path).endswith(".safetensors"):
            from safetensors.torch import load_file
            state_dict = load_file(str(self.checkpoint_path))
        else:
            ckpt = torch.load(self.checkpoint_path, map_location=self.device)
            state_dict = ckpt.get("model_state_dict", ckpt)

        # Strip module. prefix if present
        clean_dict = {
            (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
        }
        self.model.load_state_dict(clean_dict, strict=True)
        self.model.eval()

        self.is_ready = True

        # Warmup run on first allowlisted sample if available
        if self.allowlisted_samples:
            first_id = next(iter(self.allowlisted_samples.keys()))
            self._warmup(first_id)

        print(f"[INFERENCE] Service successfully initialized on {self.device}.")

    def _warmup(self, sample_id: str):
        try:
            self.predict(sample_id)
            print(f"[INFERENCE] Warmup inference passed for sample {sample_id}")
        except Exception as e:
            print(f"[INFERENCE WARNING] Warmup failed: {e}")

    def list_supported_samples(self) -> List[Dict[str, Any]]:
        return list(self.allowlisted_samples.values())

    def predict(self, sample_id: str) -> Dict[str, Any]:
        if not self.is_ready or self.model is None:
            raise RuntimeError("InferenceService is not initialized or model is missing.")

        if sample_id not in self.allowlisted_samples:
            # Check if file exists directly in fixtures
            fixture_file = self.fixtures_dir / f"{sample_id}.npz"
            if not fixture_file.exists():
                raise KeyError(
                    f"Sample ID '{sample_id}' is not in the allowlisted validation fixtures."
                )
        else:
            fixture_file = self.fixtures_dir / f"{sample_id}.npz"

        # Load input tensors from fixture
        t_start = time.perf_counter()
        with np.load(fixture_file) as npz:
            ir = torch.from_numpy(npz["ir"]).to(self.device)
            pmw = torch.from_numpy(npz["pmw"]).to(self.device)
            gprof = torch.from_numpy(npz["gprof"]).to(self.device)
            radar = torch.from_numpy(npz["radar"]).to(self.device)
            env = torch.from_numpy(npz["env"]).to(self.device)
            masks = torch.from_numpy(npz["modality_masks"]).to(self.device)
            dt = (
                torch.from_numpy(npz["delta_times_hours"]).to(self.device)
                if "delta_times_hours" in npz and npz["delta_times_hours"].ndim > 0
                else None
            )
            pad_m = (
                torch.from_numpy(npz["seq_pad_mask"]).to(self.device)
                if "seq_pad_mask" in npz and npz["seq_pad_mask"].ndim > 0
                else None
            )
            kin_s = (
                torch.from_numpy(npz["kinematic_state"]).to(self.device)
                if "kinematic_state" in npz and npz["kinematic_state"].ndim > 0
                else None
            )

            # Unpack channel and pixel masks if present in fixture
            channel_masks = {}
            if "ch_pmw" in npz and npz["ch_pmw"].ndim > 0:
                channel_masks["pmw"] = torch.from_numpy(npz["ch_pmw"]).to(self.device)
            if "ch_gprof" in npz and npz["ch_gprof"].ndim > 0:
                channel_masks["gprof"] = torch.from_numpy(npz["ch_gprof"]).to(self.device)
            if "ch_env" in npz and npz["ch_env"].ndim > 0:
                channel_masks["env"] = torch.from_numpy(npz["ch_env"]).to(self.device)

            pixel_masks = {}
            if "pix_ir" in npz and npz["pix_ir"].ndim > 0:
                pixel_masks["ir"] = torch.from_numpy(npz["pix_ir"]).to(self.device)
            if "pix_pmw" in npz and npz["pix_pmw"].ndim > 0:
                pixel_masks["pmw"] = torch.from_numpy(npz["pix_pmw"]).to(self.device)
            if "pix_gprof" in npz and npz["pix_gprof"].ndim > 0:
                pixel_masks["gprof"] = torch.from_numpy(npz["pix_gprof"]).to(self.device)
            if "pix_radar" in npz and npz["pix_radar"].ndim > 0:
                pixel_masks["radar"] = torch.from_numpy(npz["pix_radar"]).to(self.device)
            if "pix_env" in npz and npz["pix_env"].ndim > 0:
                pixel_masks["env"] = torch.from_numpy(npz["pix_env"]).to(self.device)

            storm_id = str(npz["storm_id"]) if "storm_id" in npz else "UNKNOWN"
            timestamp_epoch = int(npz["timestamp_epoch"]) if "timestamp_epoch" in npz else 0
            history_length = int(npz["history_length"]) if "history_length" in npz else ir.size(1)

        # Run model inference
        with torch.inference_mode():
            preds = self.model(
                ir=ir,
                pmw=pmw,
                gprof=gprof,
                radar=radar,
                env=env,
                modality_masks=masks,
                delta_times_hours=dt,
                seq_pad_mask=pad_m,
                channel_masks=channel_masks if channel_masks else None,
                pixel_masks=pixel_masks if pixel_masks else None,
                kinematic_state=kin_s,
            )

        t_elapsed_ms = (time.perf_counter() - t_start) * 1000.0

        # Extract predictions
        vmax_pred = float(preds["intensity"].item())
        pmin_pred = float(preds["pressure"].item())

        stage_logits = preds["stage_logits"]
        stage_probs = torch.softmax(stage_logits, dim=-1)[0].cpu().numpy().tolist()
        stage_cls = int(stage_logits.argmax(dim=-1).item())
        stage_label = CANONICAL_STAGE_LABELS[stage_cls]
        stage_name = CANONICAL_STAGE_NAMES[stage_cls]

        dv_pred = preds["intensity_change"][0].cpu().numpy().tolist()
        ri_score = float(torch.sigmoid(preds["ri_logits"]).item())

        tr_disp = preds["track_delta"][0].reshape(4, 2).cpu().numpy().tolist()

        # Build response
        horizons = [6, 12, 18, 24]
        forecast_intensity = [round(vmax_pred + dv, 2) for dv in dv_pred]

        return {
            "schema_version": "1.0.0",
            "sample_id": sample_id,
            "storm_id": storm_id,
            "timestamp_epoch": timestamp_epoch,
            "model_metadata": {
                "model_id": self.model_id,
                "model_type": "TC-GraphFormer (Single Model, Primary Val Checkpoint)",
                "checkpoint_sha256": self.checkpoint_sha256,
                "device": str(self.device),
                "execution_time_ms": round(t_elapsed_ms, 2),
                "provenance": "Executed via live PyTorch model.eval() inference",
            },
            "sensor_availability": {
                "history_length": history_length,
                "has_ir": bool(masks[0, -1, 0] > 0.5),
                "has_pmw": bool(masks[0, -1, 1] > 0.5),
                "has_gprof": bool(masks[0, -1, 2] > 0.5),
                "has_radar": bool(masks[0, -1, 3] > 0.5),
                "has_env": bool(masks[0, -1, 4] > 0.5),
            },
            "current_estimates": {
                "wind_kt": round(vmax_pred, 2),
                "pressure_hpa": round(pmin_pred, 2),
                "stage_class": stage_cls,
                "stage_label": stage_label,
                "stage_name": stage_name,
                "stage_probabilities": [round(p, 4) for p in stage_probs],
            },
            "forecast": {
                "horizons_hours": horizons,
                "intensity_change_kt": [round(x, 2) for x in dv_pred],
                "forecast_intensity_kt": forecast_intensity,
                "ri_probability_next_24h": round(ri_score, 4),
                "track_displacement_east_north_km": [
                    [round(coord[0], 2), round(coord[1], 2)] for coord in tr_disp
                ],
            },
            "disclaimer": "Retrospective research evaluation. Not an operational forecast.",
        }
