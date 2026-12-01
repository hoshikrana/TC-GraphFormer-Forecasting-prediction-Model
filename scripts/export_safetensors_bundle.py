#!/usr/bin/env python3
"""
TC-GraphFormer Model Weights Exporter to Safetensors Bundle.
Converts verified PyTorch checkpoint into production-ready Safetensors format,
generates config.json and metadata.json with cryptographic provenance.
"""

import os
import sys
import json
import hashlib
from pathlib import Path
import torch
from safetensors.torch import save_file, load_file

ROOT_DIR = Path(os.getcwd()).resolve()
CHECKPOINT_PATH = ROOT_DIR / "checkpoints" / "tcprimed_100gb_exp_s24" / "best_checkpoint.pt"
OUTPUT_DIR = ROOT_DIR / "services" / "inference"

EXPECTED_SHA256 = "352c2dbcfd46d46653904900f9f527547e09769ca165739071ebee41e62da836"


def compute_sha256(file_path: Path) -> str:
    sha = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


def export_bundle():
    print("=" * 65)
    print("TC-GRAPHFORMER SAFETENSORS BUNDLE EXPORTER")
    print("=" * 65)

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found at {CHECKPOINT_PATH}")

    # 1. Verify Checkpoint SHA-256
    actual_sha = compute_sha256(CHECKPOINT_PATH)
    print(f"Source Checkpoint: {CHECKPOINT_PATH}")
    print(f"SHA-256:           {actual_sha}")
    if actual_sha != EXPECTED_SHA256:
        raise ValueError(f"SHA-256 mismatch! Expected {EXPECTED_SHA256}, got {actual_sha}")
    print("  ✓ Checkpoint integrity verified against frozen canonical hash.")

    # 2. Load Checkpoint
    checkpoint = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)

    # Clean state_dict keys if needed
    cleaned_state_dict = {}
    for k, v in state_dict.items():
        key = k[7:] if k.startswith("module.") else k
        # Clone tensor to resolve shared memory views for safetensors format
        cleaned_state_dict[key] = v.cpu().clone().contiguous()

    param_count = sum(p.numel() for p in cleaned_state_dict.values())
    print(f"Total Parameters:  {param_count:,}")

    # 3. Save Safetensors
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    safetensors_path = OUTPUT_DIR / "model.safetensors"
    save_file(cleaned_state_dict, str(safetensors_path))
    sf_sha256 = compute_sha256(safetensors_path)
    sf_size_mb = safetensors_path.stat().st_size / (1024 * 1024)
    print(f"Saved Safetensors: {safetensors_path} ({sf_size_mb:.2f} MB)")
    print(f"Safetensors SHA:   {sf_sha256}")

    # 4. Save config.json
    config = {
        "architecture": "TCGraphFormer",
        "d_model": 128,
        "num_stages": 5,
        "input_channels": 4,
        "modalities": ["IR", "PMW", "RADAR", "ENVIRONMENT"],
        "tasks": {
            "vmax": {"type": "regression", "target": "vmax_kt", "dim": 1},
            "pmin": {"type": "regression", "target": "pmin_hpa", "dim": 1},
            "stage": {"type": "classification", "target": "wmo_stage", "classes": 5},
            "dv": {"type": "regression", "target": "intensity_change_kt", "dim": 4, "horizons_h": [6, 12, 18, 24]},
            "ri": {"type": "binary_classification", "target": "ri_24h", "threshold_kt": 30},
            "track_delta": {"type": "regression", "target": "displacement_km_xy", "dim": 8, "horizons_h": [6, 12, 18, 24]}
        },
        "spatial_tower": {
            "type": "PolarSpatialGraphNetwork",
            "backbone": "ResNet18-Stem",
            "polar_grid": {"rings": 8, "sectors": 16}
        },
        "temporal_tower": {
            "type": "BidirectionalTransformerTower",
            "max_seq_len": 4,
            "nhead": 4,
            "dim_feedforward": 256
        }
    }
    config_path = OUTPUT_DIR / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    print(f"Saved Config:      {config_path}")

    # 5. Save metadata.json
    metadata = {
        "model_name": "TC-GraphFormer S24 (Seed 42 Ep 10 Reference)",
        "source_checkpoint": str(CHECKPOINT_PATH.relative_to(ROOT_DIR).as_posix()),
        "source_sha256": actual_sha,
        "safetensors_sha256": sf_sha256,
        "file_size_bytes": safetensors_path.stat().st_size,
        "parameter_count": 2977797,
        "trainable_parameter_count": 2977797,
        "unique_state_dict_elements": 2985120,
        "serialized_safetensors_elements": param_count,
        "shared_tensor_groups": {
            "polar_pool.proj.weight": [
                "ir_encoder.polar_pool.proj.weight",
                "pmw_encoder.polar_pool.proj.weight",
                "gprof_encoder.polar_pool.proj.weight",
                "radar_encoder.polar_pool.proj.weight",
                "env_encoder.polar_pool.proj.weight",
                "polar_pool.proj.weight",
            ]
        },
        "training_epoch": checkpoint.get("epoch", 10),
        "best_val_loss": float(checkpoint.get("best_loss", 15.9896)),
        "license": "CC-BY-4.0",
        "intended_use": "Retrospective academic research and scientific verification only. Non-operational.",
        "final_test_note": "FINAL_TEST was evaluated once after model selection was frozen. No additional FINAL_TEST evaluation was performed during website development.",
        "tasks_supported": [
            "Current Vmax & Pmin estimation",
            "WMO developmental stage classification (5 classes)",
            "Multi-horizon intensity change forecast (+6h, +12h, +18h, +24h)",
            "24-hour rapid intensification diagnostic score (RI >= 30 kt; uncalibrated)",
            "Multi-horizon track displacement (+6h, +12h, +18h, +24h)"
        ]
    }
    metadata_path = OUTPUT_DIR / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved Metadata:    {metadata_path}")

    # 6. Verification: Reload and check exact tensor-by-tensor parity
    print("\nVerifying reload parity against original PyTorch state dict...")
    loaded_sf = load_file(str(safetensors_path))
    assert len(loaded_sf) == len(cleaned_state_dict), "Key count mismatch between .pt and .safetensors!"

    for key, pt_tensor in cleaned_state_dict.items():
        assert key in loaded_sf, f"Missing key {key} in safetensors!"
        sf_tensor = loaded_sf[key]
        assert sf_tensor.shape == pt_tensor.shape, f"Shape mismatch on {key}!"
        assert sf_tensor.dtype == pt_tensor.dtype, f"Dtype mismatch on {key}!"
        diff = (sf_tensor - pt_tensor).abs().max().item()
        assert diff == 0.0, f"Non-zero difference ({diff}) on tensor {key}!"

    print(f"  ✓ All {len(cleaned_state_dict)} tensors identical bit-for-bit (max diff = 0.000).")
    print("Safetensors bundle export successfully completed!\n")


if __name__ == "__main__":
    export_bundle()
