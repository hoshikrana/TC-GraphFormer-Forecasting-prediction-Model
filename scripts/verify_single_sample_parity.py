import sys
sys.path.insert(0, ".")
import numpy as np
import torch
from src.evaluation.canonical_eval import _get_cached_dataloader, DEFAULT_SAMPLE_INDEX_100GB
from src.models.tc_graphformer import TCGraphFormer

ds, loader = _get_cached_dataloader(DEFAULT_SAMPLE_INDEX_100GB, "VAL", batch_size=1)
batch = next(iter(loader))

ckpt = torch.load("checkpoints/tcprimed_100gb_exp_s24/best_checkpoint.pt", map_location="cpu")
model = TCGraphFormer(d_model=128, num_stages=5)
model.load_state_dict(ckpt["model_state_dict"], strict=True)
model.eval()

with torch.inference_mode():
    preds = model(
        ir=batch["ir"],
        pmw=batch["pmw"],
        gprof=batch["gprof"],
        radar=batch["radar"],
        env=batch["env"],
        modality_masks=batch["modality_masks"],
        delta_times_hours=batch.get("delta_times_hours"),
        seq_pad_mask=batch.get("seq_pad_mask"),
        channel_masks=batch.get("channel_masks"),
        pixel_masks=batch.get("pixel_masks"),
        kinematic_state=batch.get("kinematic_state"),
    )

sample_id = batch["sample_ids"][0]
canonical = np.load("reports/canonical/s24_ep10_val_predictions.npz")
idx = list(canonical["sample_ids"]).index(sample_id)

v_diff = abs(preds["intensity"].item() - float(canonical["v_pred"][idx]))
p_diff = abs(preds["pressure"].item() - float(canonical["p_pred"][idx]))
ri_diff = abs(torch.sigmoid(preds["ri_logits"]).item() - float(canonical["ri_prob"][idx]))
dv_diff = np.max(np.abs(preds["intensity_change"][0].numpy() - canonical["dv_pred"][idx]))
print("Preds keys:", list(preds.keys()))
tr_key = "track_delta"
tr_diff = np.max(np.abs(preds[tr_key][0].reshape(4, 2).numpy() - canonical["tr_pred"][idx]))

print(f"Sample ID: {sample_id}")
print(f"Vmax: pred={preds['intensity'].item():.4f}, canon={canonical['v_pred'][idx]:.4f}, diff={v_diff:.6e}")
print(f"Pmin: pred={preds['pressure'].item():.4f}, canon={canonical['p_pred'][idx]:.4f}, diff={p_diff:.6e}")
print(f"RI prob: pred={torch.sigmoid(preds['ri_logits']).item():.4f}, canon={canonical['ri_prob'][idx]:.4f}, diff={ri_diff:.6e}")
print(f"Max dV diff: {dv_diff:.6e}")
print(f"Max Track diff: {tr_diff:.6e}")
