"""
Export 25 diverse, representative inference input fixtures from the VAL partition.
Selects targeted sequence indices directly from metadata and collates only the
selected items, ensuring rapid, isolated, and self-contained inference test fixtures.
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, ".")
from src.evaluation.canonical_eval import _get_cached_dataloader, DEFAULT_SAMPLE_INDEX_100GB
from src.data.collate import collate_sequence_batch

def main():
    repo_root = Path.cwd()
    fixtures_dir = repo_root / "services" / "inference" / "fixtures"
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    print("[FIXTURES] Loading validation dataset and canonical predictions...")
    canonical_npz = np.load(repo_root / "reports" / "canonical" / "s24_ep10_val_predictions.npz")
    canon_sample_ids = list(canonical_npz["sample_ids"])

    ds, _ = _get_cached_dataloader(DEFAULT_SAMPLE_INDEX_100GB, "VAL", batch_size=1)
    df = ds.base_dataset.df

    # Pick 1 sample per storm across all 17 storms (middle of storm life)
    chosen_indices = []
    seen_storms = set()

    # Group sequence indices by storm
    storm_to_seqs = {}
    for seq_idx, base_indices in enumerate(ds.sequence_index):
        target_base_idx = base_indices[-1]
        storm_id = df.iloc[target_base_idx]["storm_id"]
        if storm_id not in storm_to_seqs:
            storm_to_seqs[storm_id] = []
        storm_to_seqs[storm_id].append(seq_idx)

    # 1. Take one from each storm (middle index)
    for storm_id, seq_indices in storm_to_seqs.items():
        mid_idx = seq_indices[len(seq_indices) // 2]
        chosen_indices.append(mid_idx)

    # 2. Add extra diverse cases (e.g. first overpasses T=1 and full T=4)
    for storm_id, seq_indices in storm_to_seqs.items():
        if len(chosen_indices) >= 25:
            break
        # First overpass in storm (usually T=1)
        if seq_indices[0] not in chosen_indices:
            chosen_indices.append(seq_indices[0])
        # Near end overpass (usually full T=4)
        if len(chosen_indices) < 25 and len(seq_indices) > 3 and seq_indices[-2] not in chosen_indices:
            chosen_indices.append(seq_indices[-2])

    chosen_indices = chosen_indices[:25]
    print(f"[FIXTURES] Selected {len(chosen_indices)} targeted sequence indices across {len(storm_to_seqs)} storms.")

    manifest_entries = []

    for i, seq_idx in enumerate(chosen_indices):
        item = ds[seq_idx]
        batch = collate_sequence_batch([item])

        sample_id = batch["sample_ids"][0]
        storm_id = batch["storm_ids"][0]
        t_len = batch["seq_lengths"][0].item() if "seq_lengths" in batch else batch["ir"].size(1)
        has_radar = bool(batch["modality_masks"][0, -1, 3] > 0.5)

        canon_idx = canon_sample_ids.index(sample_id)

        fixture_dict = {
            "sample_id": sample_id,
            "storm_id": storm_id,
            "timestamp_epoch": int(batch["timestamps"][0].item()),
            "history_length": int(t_len),
            "has_radar": bool(has_radar),
            "ir": batch["ir"].cpu().numpy(),
            "pmw": batch["pmw"].cpu().numpy(),
            "gprof": batch["gprof"].cpu().numpy(),
            "radar": batch["radar"].cpu().numpy(),
            "env": batch["env"].cpu().numpy(),
            "modality_masks": batch["modality_masks"].cpu().numpy(),
            "delta_times_hours": batch["delta_times_hours"].cpu().numpy() if batch.get("delta_times_hours") is not None else None,
            "seq_pad_mask": batch["seq_pad_mask"].cpu().numpy() if batch.get("seq_pad_mask") is not None else None,
            "kinematic_state": batch["kinematic_state"].cpu().numpy() if batch.get("kinematic_state") is not None else None,
            "ch_pmw": batch["channel_masks"]["pmw"].cpu().numpy() if "channel_masks" in batch and "pmw" in batch["channel_masks"] else None,
            "ch_gprof": batch["channel_masks"]["gprof"].cpu().numpy() if "channel_masks" in batch and "gprof" in batch["channel_masks"] else None,
            "ch_env": batch["channel_masks"]["env"].cpu().numpy() if "channel_masks" in batch and "env" in batch["channel_masks"] else None,
            "pix_ir": batch["pixel_masks"]["ir"].cpu().numpy() if "pixel_masks" in batch and "ir" in batch["pixel_masks"] else None,
            "pix_pmw": batch["pixel_masks"]["pmw"].cpu().numpy() if "pixel_masks" in batch and "pmw" in batch["pixel_masks"] else None,
            "pix_gprof": batch["pixel_masks"]["gprof"].cpu().numpy() if "pixel_masks" in batch and "gprof" in batch["pixel_masks"] else None,
            "pix_radar": batch["pixel_masks"]["radar"].cpu().numpy() if "pixel_masks" in batch and "radar" in batch["pixel_masks"] else None,
            "pix_env": batch["pixel_masks"]["env"].cpu().numpy() if "pixel_masks" in batch and "env" in batch["pixel_masks"] else None,
            "canonical_v_pred": float(canonical_npz["v_pred"][canon_idx]),
            "canonical_p_pred": float(canonical_npz["p_pred"][canon_idx]),
            "canonical_ri_prob": float(canonical_npz["ri_prob"][canon_idx]),
            "canonical_dv_pred": canonical_npz["dv_pred"][canon_idx],
            "canonical_tr_pred": canonical_npz["tr_pred"][canon_idx],
        }

        out_file = fixtures_dir / f"{sample_id}.npz"
        np.savez_compressed(out_file, **fixture_dict)

        manifest_entries.append({
            "sample_id": sample_id,
            "storm_id": storm_id,
            "history_length": int(t_len),
            "has_radar": bool(has_radar),
            "fixture_file": f"{sample_id}.npz",
            "canonical_v_pred": float(canonical_npz["v_pred"][canon_idx]),
            "canonical_p_pred": float(canonical_npz["p_pred"][canon_idx]),
            "canonical_ri_prob": float(canonical_npz["ri_prob"][canon_idx]),
        })

        print(f"[{i+1}/{len(chosen_indices)}] Saved: {sample_id} ({storm_id}, T={t_len}, Radar={has_radar})")

    # Write fixtures manifest
    manifest_path = fixtures_dir / "fixtures_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "schema_version": "1.0.0",
                "count": len(manifest_entries),
                "model_candidate": "S24_Ep10",
                "checkpoint_sha256": "352c2dbcfd46d46653904900f9f527547e09769ca165739071ebee41e62da836",
                "description": "25 diverse input-only tensor fixtures from VAL with canonical parity reference.",
                "samples": manifest_entries,
            },
            f,
            indent=2,
        )

    print(f"\n[OK] Successfully saved {len(manifest_entries)} fixtures to {fixtures_dir}")
    print(f"[OK] Manifest saved to {manifest_path}")

if __name__ == "__main__":
    main()
