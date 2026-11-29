"""
Unit tests for standard deep learning baselines: CNNLSTM and ConvLSTM.
Validates:
1. Parameter counts within 0.5x - 1.5x of TC-GraphFormer (2.98M).
2. Weight loading compatibility from pretrained_backbone.pt.
3. Forward pass (single-frame and sequence mode with padding mask).
4. Loss computation and backward gradient flow under MultiTaskLoss.
5. AMP FP16 numerical stability.
"""

import os
import torch
import torch.nn as nn
from src.models.tc_graphformer import TCGraphFormer
from src.models.baselines import CNNLSTM, ConvLSTM, ConvLSTMCell
from src.training.losses import MultiTaskLoss
from src.training.train_multitask import load_pretrained_backbone


def test_parameter_counts():
    tc_model = TCGraphFormer(d_model=128)
    tc_params = sum(p.numel() for p in tc_model.parameters())

    cnn_lstm = CNNLSTM(d_model=128)
    cnn_params = sum(p.numel() for p in cnn_lstm.parameters())
    cnn_ratio = cnn_params / tc_params

    conv_lstm = ConvLSTM(d_model=128, hidden_channels=64)
    conv_params = sum(p.numel() for p in conv_lstm.parameters())
    conv_ratio = conv_params / tc_params

    print(f"TC-GraphFormer params: {tc_params:,}")
    print(f"CNNLSTM params:        {cnn_params:,} ({cnn_ratio:.2f}x)")
    print(f"ConvLSTM params:       {conv_params:,} ({conv_ratio:.2f}x)")

    assert 0.5 <= cnn_ratio <= 1.5, f"CNNLSTM ratio {cnn_ratio:.2f} outside [0.5, 1.5]"
    assert 0.5 <= conv_ratio <= 1.5, f"ConvLSTM ratio {conv_ratio:.2f} outside [0.5, 1.5]"
    print("[PASS] Parameter counts within strict [0.5x, 1.5x] bounds.")


def test_backbone_transfer():
    ckpt_path = "checkpoints/tcprimed_100gb/pretrained_backbone.pt"
    if not os.path.exists(ckpt_path):
        print("[SKIP] Pretrained backbone checkpoint not found at path.")
        return

    cnn_lstm = CNNLSTM(d_model=128)
    res_cnn = load_pretrained_backbone(cnn_lstm, ckpt_path)
    assert res_cnn["loaded_keys_count"] > 0, "No weights loaded for CNNLSTM"

    conv_lstm = ConvLSTM(d_model=128, hidden_channels=64)
    res_conv = load_pretrained_backbone(conv_lstm, ckpt_path)
    assert res_conv["loaded_keys_count"] > 0, "No weights loaded for ConvLSTM"
    print(f"[PASS] Successfully loaded {res_cnn['loaded_keys_count']} encoder tensors from backbone checkpoint.")


def test_forward_and_backward():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    loss_fn = MultiTaskLoss(ri_pos_weight=18.1).to(device)

    for name, model in [("CNNLSTM", CNNLSTM(128)), ("ConvLSTM", ConvLSTM(128, 64))]:
        model = model.to(device)
        model.train()

        B, T = 2, 3
        ir = torch.randn(B, T, 1, 128, 128, device=device)
        pmw = torch.randn(B, T, 4, 64, 64, device=device)
        gprof = torch.randn(B, T, 4, 64, 64, device=device)
        radar = torch.randn(B, T, 1, 8, 64, 64, device=device)
        env = torch.randn(B, T, 6, 32, 32, device=device)
        masks = torch.ones(B, T, 5, device=device)
        pad_mask = torch.tensor([[False, False, True], [False, False, False]], device=device)
        kin = torch.randn(B, T, 10, device=device)

        targets = {
            "intensity": torch.tensor([45.0, 80.0], device=device),
            "pressure": torch.tensor([990.0, 960.0], device=device),
            "stage": torch.tensor([1, 2], device=device),
            "intensity_change": torch.randn(B, 4, device=device),
            "rapid_intensification": torch.tensor([0.0, 1.0], device=device),
            "track": torch.randn(B, 8, device=device),
            "intensity_mask": torch.tensor([1.0, 1.0], device=device),
            "pressure_mask": torch.tensor([1.0, 1.0], device=device),
            "stage_mask": torch.tensor([1.0, 1.0], device=device),
            "intensity_change_mask": torch.ones(B, 4, device=device),
            "ri_mask": torch.tensor([1.0, 1.0], device=device),
            "track_mask": torch.ones(B, 8, device=device),
        }

        # FP16 Autocast forward & backward
        with torch.amp.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", dtype=torch.float16):
            preds = model(
                ir=ir, pmw=pmw, gprof=gprof, radar=radar, env=env,
                modality_masks=masks, seq_pad_mask=pad_mask, kinematic_state=kin
            )
            loss, loss_dict = loss_fn(preds, targets)

        assert not torch.isnan(loss), f"{name} loss is NaN"
        loss.backward()

        # Check gradients exist
        has_grads = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        assert has_grads, f"{name} has no gradients after backward"
        print(f"[PASS] {name} forward, AMP autocast, loss={loss.item():.4f}, backward OK.")


if __name__ == "__main__":
    test_parameter_counts()
    test_backbone_transfer()
    test_forward_and_backward()
    print("ALL BASELINE UNIT TESTS PASSED!")
