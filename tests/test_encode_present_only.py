"""
Unit tests for the `encode_present_only` feature in TC-GraphFormer.

Verifies the 5 formal requirements:
1. flag OFF is bit-identical to legacy behavior;
2. flag ON gives identical outputs for present frames in eval mode when BN stats are fixed;
3. pad frames never enter BN (BN only sees present, non-padded frames);
4. all-absent batch works cleanly without crash or NaN;
5. AMP forward/backward OK with valid gradients.
"""

import unittest
import torch
import torch.nn as nn

from src.models.tc_graphformer import TCGraphFormer


def _create_synthetic_batch(B=4, T=4, device="cpu", seed=42):
    torch.manual_seed(seed)
    ir = torch.randn(B, T, 1, 128, 128, device=device)
    pmw = torch.randn(B, T, 4, 64, 64, device=device)
    gprof = torch.randn(B, T, 1, 64, 64, device=device)
    radar = torch.randn(B, T, 1, 16, 64, 64, device=device)
    env = torch.randn(B, T, 6, 32, 32, device=device)

    # Modality masks: (B, T, 5) [ir, pmw, gprof, radar, env]
    masks = torch.ones(B, T, 5, device=device)
    # Vary presence: radar present in only 2 frames, pmw absent in some
    masks[:, :, 3] = 0.0
    if T >= 1:
        masks[0, min(3, T - 1), 3] = 1.0
    if T >= 2:
        masks[1, min(2, T - 1), 3] = 1.0
    if B >= 3:
        masks[2, :, 1] = 0.0  # pmw absent for batch 2
    if B >= 4 and T >= 2:
        masks[3, 0:2, 2] = 0.0 # gprof absent for batch 3 first two steps

    dt = torch.tensor([[float(t * 6.0) for t in range(T)]] * B, device=device)
    pad = torch.zeros(B, T, dtype=torch.bool, device=device)
    if B >= 1 and T >= 1:
        pad[0, 0] = True
    if B >= 2 and T >= 2:
        pad[1, 0:2] = True

    # In standard collation, padded frames have modality_masks = 0
    masks[pad] = 0.0

    kin = torch.randn(B, T, 10, device=device)

    return {
        "ir": ir,
        "pmw": pmw,
        "gprof": gprof,
        "radar": radar,
        "env": env,
        "modality_masks": masks,
        "delta_times_hours": dt,
        "seq_pad_mask": pad,
        "kinematic_state": kin,
    }


class TestEncodePresentOnly(unittest.TestCase):

    def test_1_flag_off_bit_identical(self):
        """Verify that encode_present_only=False is bit-identical to default model initialization."""
        torch.manual_seed(100)
        model_default = TCGraphFormer(d_model=64)
        model_off = TCGraphFormer(d_model=64, encode_present_only=False)
        model_off.load_state_dict(model_default.state_dict())

        model_default.eval()
        model_off.eval()

        batch = _create_synthetic_batch(B=2, T=3, seed=101)
        with torch.no_grad():
            out1 = model_default(**batch)
            out2 = model_off(**batch)

        for k in ["intensity", "pressure", "stage_logits", "intensity_change", "ri_logits", "track_delta", "latent"]:
            diff = torch.max(torch.abs(out1[k] - out2[k])).item()
            self.assertEqual(diff, 0.0, f"Mismatch on {k} between default and encode_present_only=False: max diff={diff}")

    def test_2_flag_on_identical_outputs_eval_mode(self):
        """Verify that flag ON gives identical outputs for present frames in eval mode when BN stats are fixed."""
        torch.manual_seed(200)
        model_off = TCGraphFormer(d_model=64, encode_present_only=False).eval()
        model_on = TCGraphFormer(d_model=64, encode_present_only=True).eval()
        model_on.load_state_dict(model_off.state_dict())

        batch = _create_synthetic_batch(B=4, T=4, seed=201)

        with torch.no_grad():
            out_off = model_off(**batch)
            out_on = model_on(**batch)

        for k in ["intensity", "pressure", "stage_logits", "intensity_change", "ri_logits", "track_delta", "latent"]:
            diff = torch.max(torch.abs(out_off[k] - out_on[k])).item()
            self.assertLess(diff, 1e-5, f"Eval mode outputs mismatch on {k}: max diff = {diff}")

    def test_3_pad_frames_never_enter_bn(self):
        """Verify that padded frames and absent frames never enter any BatchNorm layer when flag is ON."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_on = TCGraphFormer(d_model=64, encode_present_only=True).to(device)
        model_on.train()

        batch = _create_synthetic_batch(B=4, T=4, device=device, seed=301)
        B, T = batch["ir"].shape[:2]

        pad = batch["seq_pad_mask"].bool()
        mod_masks = batch["modality_masks"]
        expected_present = {}
        for idx, name in enumerate(["ir", "pmw", "gprof", "radar", "env"]):
            pres = (mod_masks[:, :, idx] > 0.5) & (~pad)
            expected_present[name] = pres.sum().item()

        bn_batch_sizes = {name: [] for name in ["ir", "pmw", "gprof", "radar", "env"]}
        hooks = []

        encoder_map = {
            "ir": model_on.ir_encoder,
            "pmw": model_on.pmw_encoder,
            "gprof": model_on.gprof_encoder,
            "radar": model_on.radar_encoder,
            "env": model_on.env_encoder,
        }

        for name, enc in encoder_map.items():
            for mod in enc.modules():
                if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                    def make_hook(n):
                        def hook_fn(m, inp, outp):
                            bn_batch_sizes[n].append(inp[0].shape[0])
                        return hook_fn
                    hooks.append(mod.register_forward_hook(make_hook(name)))

        _ = model_on(**batch)

        for h in hooks:
            h.remove()

        for name in ["ir", "pmw", "gprof", "radar", "env"]:
            sizes = bn_batch_sizes[name]
            exp = expected_present[name]
            if exp == 0:
                self.assertEqual(len(sizes), 0, f"Encoder {name} has 0 present frames, but BN was called {len(sizes)} times!")
            else:
                self.assertGreater(len(sizes), 0, f"Encoder {name} has {exp} present frames, but BN was never called!")
                for s in sizes:
                    self.assertEqual(s, exp, f"Encoder {name} BN saw {s} frames, expected exactly {exp} present non-padded frames!")
                    self.assertLess(s, B * T, f"Encoder {name} BN saw all B*T={B*T} frames, meaning pad/absent frames entered BN!")

    def test_4_all_absent_batch_works(self):
        """Verify that an all-absent batch (e.g. radar missing for all batch samples) executes cleanly without crash or NaN."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model_on = TCGraphFormer(d_model=64, encode_present_only=True).to(device)

        for mode_train in [False, True]:
            if mode_train:
                model_on.train()
            else:
                model_on.eval()

            batch = _create_synthetic_batch(B=3, T=2, device=device, seed=401)
            # Completely zero out radar and pmw
            batch["modality_masks"][:, :, 1] = 0.0  # pmw
            batch["modality_masks"][:, :, 3] = 0.0  # radar

            out = model_on(**batch)
            self.assertIsNotNone(out)
            for k in ["intensity", "pressure", "stage_logits", "intensity_change", "ri_logits", "track_delta"]:
                self.assertFalse(torch.isnan(out[k]).any().item(), f"NaN detected in {k} for all-absent batch (train={mode_train})")

    def test_5_amp_forward_backward(self):
        """Verify that AMP forward and backward work cleanly with encode_present_only=True."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        device_type = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if torch.cuda.is_available() else torch.bfloat16

        model_on = TCGraphFormer(d_model=64, encode_present_only=True).to(device)
        model_on.train()
        optimizer = torch.optim.AdamW(model_on.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler(device=device_type, enabled=(device_type == "cuda"), init_scale=1024.0)

        batch = _create_synthetic_batch(B=3, T=3, device=device, seed=501)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device_type, dtype=dtype):
            out = model_on(**batch)
            loss = (
                out["intensity"].mean()
                + out["pressure"].mean()
                + out["stage_logits"].mean()
                + out["intensity_change"].mean()
                + out["ri_logits"].mean()
                + out["track_delta"].mean()
            )

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model_on.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        has_grad_count = 0
        for name, param in model_on.named_parameters():
            if param.requires_grad and param.grad is not None:
                self.assertFalse(torch.isnan(param.grad).any().item(), f"NaN gradient in parameter: {name}")
                has_grad_count += 1

        self.assertGreater(has_grad_count, 0, "No gradients were computed!")


if __name__ == "__main__":
    unittest.main()
