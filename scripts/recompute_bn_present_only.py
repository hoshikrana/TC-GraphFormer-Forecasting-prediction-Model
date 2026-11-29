"""
Step 1: Recompute BatchNorm running statistics on TRAIN using ONLY present-modality frames.
Evaluates S24 Ep10 and S24 Ep7 on VAL before and after recomputation, reporting:
- Global V1 reference loss
- Wind MAE and bias (kt)
- Major-hurricane MAE and bias (kt)
"""

import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.tc_graphformer import TCGraphFormer
from src.data.dataset import TCPRIMEDSequenceDataset
from src.training.train_multitask import collate_sequence_batch
from src.evaluation.canonical_eval import evaluate, save_canonical_predictions_npz

S24_DIR = REPO_ROOT / "checkpoints/tcprimed_100gb_exp_s24"
EP10_PATH = S24_DIR / "best_checkpoint.pt"
EP7_PATH = S24_DIR / "best_mt_rel_err_checkpoint.pt"
RECOMP_DIR = S24_DIR / "bn_present_only"
RECOMP_DIR.mkdir(parents=True, exist_ok=True)


def recompute_encoder_bn_present_only(
    model: TCGraphFormer,
    train_loader: DataLoader,
    device: torch.device,
    target_chunk_size: int = 32,
) -> None:
    """
    Recompute running_mean and running_var for all 35 BatchNorm layers across the 5 encoders
    using ONLY frames where the respective modality is present (modality_mask == 1 and seq_pad_mask == 0).
    """
    # 1. Gather all BN modules across the 5 encoders
    bn_modules: List[nn.Module] = []
    saved_momenta: Dict[nn.Module, Any] = {}
    
    encoder_map = {
        "ir": model.ir_encoder,
        "pmw": model.pmw_encoder,
        "gprof": model.gprof_encoder,
        "radar": model.radar_encoder,
        "env": model.env_encoder,
    }
    
    for name, enc in encoder_map.items():
        bns = [m for m in enc.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
        bn_modules.extend(bns)
        for b in bns:
            b.reset_running_stats()
            saved_momenta[b] = b.momentum
            b.momentum = None  # cumulative moving average
        enc.train()
        
    print(f"[BN Recompute] Found {len(bn_modules)} BatchNorm modules to update across 5 encoders.")
    
    # Modality index mapping
    mod_indices = {"ir": 0, "pmw": 1, "gprof": 2, "radar": 3, "env": 4}
    
    # Buffers to accumulate present frames
    buffers: Dict[str, Dict[str, List[torch.Tensor]]] = {
        m: {"x": [], "pix": [], "ch": []} for m in encoder_map
    }
    
    def flush_buffer(mod_name: str, force: bool = False):
        buf = buffers[mod_name]
        enc = encoder_map[mod_name]
        
        while len(buf["x"]) >= target_chunk_size or (force and len(buf["x"]) >= 2):
            count = target_chunk_size if len(buf["x"]) >= target_chunk_size else len(buf["x"])
            
            x_batch = torch.stack(buf["x"][:count], dim=0).to(device)
            buf["x"] = buf["x"][count:]
            
            pix_batch = None
            if buf["pix"] and buf["pix"][0] is not None:
                pix_batch = torch.stack(buf["pix"][:count], dim=0).to(device)
                buf["pix"] = buf["pix"][count:]
            elif buf["pix"]:
                buf["pix"] = buf["pix"][count:]
                
            ch_batch = None
            if buf["ch"] and buf["ch"][0] is not None:
                ch_batch = torch.stack(buf["ch"][:count], dim=0).to(device)
                buf["ch"] = buf["ch"][count:]
            elif buf["ch"]:
                buf["ch"] = buf["ch"][count:]
                
            with torch.no_grad():
                if mod_name == "ir":
                    enc.extract_features(x_batch, pixel_mask=pix_batch)
                elif mod_name in ("pmw", "gprof", "env"):
                    enc.extract_features(x_batch, channel_mask=ch_batch, pixel_mask=pix_batch)
                elif mod_name == "radar":
                    enc.extract_features(x_batch, voxel_mask=pix_batch)
                    
        if force:
            buf["x"].clear()
            buf["pix"].clear()
            buf["ch"].clear()

    t0 = time.time()
    total_present_counts = {m: 0 for m in encoder_map}
    
    for batch_idx, batch in enumerate(train_loader):
        B, T = batch["ir"].shape[:2]
        pad_mask = batch["seq_pad_mask"].bool()  # (B, T)
        mod_masks = batch["modality_masks"]      # (B, T, 5)
        
        for mod_name, mod_idx in mod_indices.items():
            pres = (mod_masks[:, :, mod_idx] > 0.5) & (~pad_mask)
            pres_indices = torch.nonzero(pres, as_tuple=False)  # (N, 2): [b, t]
            
            if len(pres_indices) == 0:
                continue
                
            total_present_counts[mod_name] += len(pres_indices)
            
            x_tensor = batch[mod_name]
            pix_dict = batch.get("pixel_masks") or {}
            ch_dict = batch.get("channel_masks") or {}
            
            pix_tensor = pix_dict.get(mod_name)
            ch_tensor = ch_dict.get(mod_name)
            
            for b_i, t_i in pres_indices:
                buffers[mod_name]["x"].append(x_tensor[b_i, t_i].cpu())
                buffers[mod_name]["pix"].append(pix_tensor[b_i, t_i].cpu() if pix_tensor is not None else None)
                buffers[mod_name]["ch"].append(ch_tensor[b_i, t_i].cpu() if ch_tensor is not None else None)
                
            flush_buffer(mod_name, force=False)
            
        if (batch_idx + 1) % 20 == 0 or (batch_idx + 1) == len(train_loader):
            print(f"  [TRAIN Stream] Batch {batch_idx + 1}/{len(train_loader)} ({time.time() - t0:.1f}s)", flush=True)

    # Final flush of all remaining buffered frames
    for mod_name in encoder_map:
        flush_buffer(mod_name, force=True)
        
    # Restore original momenta and set eval
    for b in bn_modules:
        b.momentum = saved_momenta[b]
    model.eval()
    
    print(f"[BN Recompute] Completed in {time.time() - t0:.1f}s.")
    for mod_name, cnt in total_present_counts.items():
        bns = [m for m in encoder_map[mod_name].modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))]
        batches = bns[0].num_batches_tracked.item() if bns and hasattr(bns[0], "num_batches_tracked") else 0
        print(f"  - {mod_name.upper():5s}: {cnt:5d} present frames processed across {batches} BN batches.")


def run_experiment():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # 1. Dataset & DataLoader for TRAIN
    train_dataset = TCPRIMEDSequenceDataset(partition="TRAIN")
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_sequence_batch,
        pin_memory=torch.cuda.is_available(),
    )
    
    checkpoints = [
        ("S24_Ep10", EP10_PATH, RECOMP_DIR / "s24_ep10_bn_present_recomputed.pt"),
        ("S24_Ep7", EP7_PATH, RECOMP_DIR / "s24_ep7_bn_present_recomputed.pt"),
    ]
    
    results = []
    
    for label, orig_path, new_path in checkpoints:
        print(f"\n=======================================================")
        print(f"Processing {label}: {orig_path.name}")
        print(f"=======================================================")
        
        # Eval baseline saved stats
        print(f"\n[1/3] Evaluating {label} with ORIGINAL saved BN stats on VAL...")
        orig_res = evaluate(orig_path, split="val")
        print(f"  Original Loss: {orig_res['global_v1_reference_loss']:.4f} | Wind MAE: {orig_res['wind_mae_kt']:.2f} kt | Major MAE: {orig_res['major_hurricane_mae_kt']:.2f} kt")
        
        # Load model for BN recomputation
        ckpt = torch.load(orig_path, map_location=device, weights_only=False)
        d_model = int(ckpt.get("d_model", 128))
        model = TCGraphFormer(d_model=d_model, num_stages=5, head_dropout=0.0).to(device)
        state_dict = ckpt.get("model_state_dict", ckpt)
        model.load_state_dict(state_dict, strict=True)
        
        # Recompute BN stats
        print(f"\n[2/3] Recomputing BN running stats on TRAIN using ONLY present frames...")
        recompute_encoder_bn_present_only(model, train_loader, device)
        
        # Save new checkpoint
        ckpt["model_state_dict"] = model.state_dict()
        ckpt["bn_recomputed_present_only"] = True
        torch.save(ckpt, new_path)
        print(f"  Saved recalibrated checkpoint to: {new_path}")
        
        # Eval with recomputed stats
        print(f"\n[3/3] Evaluating {label} with RECOMPUTED present-only BN stats on VAL...")
        new_res = evaluate(new_path, split="val")
        print(f"  Recomputed Loss: {new_res['global_v1_reference_loss']:.4f} | Wind MAE: {new_res['wind_mae_kt']:.2f} kt | Major MAE: {new_res['major_hurricane_mae_kt']:.2f} kt")
        
        results.append({
            "model": label,
            "orig_loss": orig_res['global_v1_reference_loss'],
            "new_loss": new_res['global_v1_reference_loss'],
            "loss_delta": new_res['global_v1_reference_loss'] - orig_res['global_v1_reference_loss'],
            "orig_wind_mae": orig_res['wind_mae_kt'],
            "new_wind_mae": new_res['wind_mae_kt'],
            "wind_delta": new_res['wind_mae_kt'] - orig_res['wind_mae_kt'],
            "orig_major_mae": orig_res['major_hurricane_mae_kt'],
            "new_major_mae": new_res['major_hurricane_mae_kt'],
            "major_delta": new_res['major_hurricane_mae_kt'] - orig_res['major_hurricane_mae_kt'],
        })

    print(f"\n=======================================================")
    print(f"SUMMARY: Saved BN Stats vs Present-Only Recomputed BN Stats")
    print(f"=======================================================")
    print(f"{'Model':<10} | {'VAL Loss (Orig -> New)':<24} | {'Wind MAE (Orig -> New)':<24} | {'Major MAE (Orig -> New)':<24}")
    print("-" * 90)
    for r in results:
        loss_str = f"{r['orig_loss']:.4f} -> {r['new_loss']:.4f} ({r['loss_delta']:+.4f})"
        wind_str = f"{r['orig_wind_mae']:.2f} -> {r['new_wind_mae']:.2f} ({r['wind_delta']:+.2f})"
        major_str = f"{r['orig_major_mae']:.2f} -> {r['new_major_mae']:.2f} ({r['major_delta']:+.2f})"
        print(f"{r['model']:<10} | {loss_str:<24} | {wind_str:<24} | {major_str:<24}")


if __name__ == "__main__":
    run_experiment()

