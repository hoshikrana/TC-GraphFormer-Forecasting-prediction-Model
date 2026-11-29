import unittest
import torch
from src.models.tc_graphformer import TCGraphFormer
from src.training.losses import MultiTaskLoss


class TestTCGraphFormerAblations(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.B, self.T = 2, 4
        self.d_model = 64
        self.ir = torch.randn(self.B, self.T, 1, 64, 64)
        self.pmw = torch.randn(self.B, self.T, 4, 32, 32)
        self.gprof = torch.randn(self.B, self.T, 4, 32, 32)
        self.radar = torch.randn(self.B, self.T, 1, 16, 64, 64)
        self.env = torch.randn(self.B, self.T, 6, 16, 16)
        self.modality_masks = torch.ones(self.B, self.T, 5)
        # Randomly mask some modalities
        self.modality_masks[0, 1, 3] = 0.0  # radar absent
        self.modality_masks[1, 2, 1] = 0.0  # pmw absent
        self.delta_times = torch.tensor([[0.0, 3.0, 6.0, 9.0], [0.0, 3.1, 6.2, 9.1]])
        self.seq_pad_mask = torch.zeros(self.B, self.T, dtype=torch.bool)
        self.seq_pad_mask[1, 3] = True  # pad last observation for sample 1
        self.kinematic_state = torch.randn(self.B, self.T, 10)

    def test_flag_defaults(self):
        model = TCGraphFormer(d_model=self.d_model)
        self.assertFalse(model.no_graph)
        self.assertFalse(model.no_fusion)
        self.assertFalse(model.no_temporal)

    def test_state_dict_keys_identical(self):
        base = TCGraphFormer(d_model=self.d_model)
        m_ng = TCGraphFormer(d_model=self.d_model, no_graph=True)
        m_nf = TCGraphFormer(d_model=self.d_model, no_fusion=True)
        m_nt = TCGraphFormer(d_model=self.d_model, no_temporal=True)

        self.assertEqual(set(base.state_dict().keys()), set(m_ng.state_dict().keys()))
        self.assertEqual(set(base.state_dict().keys()), set(m_nf.state_dict().keys()))
        self.assertEqual(set(base.state_dict().keys()), set(m_nt.state_dict().keys()))

    def test_bit_identical_default_vs_explicit_false(self):
        m1 = TCGraphFormer(d_model=self.d_model)
        m2 = TCGraphFormer(d_model=self.d_model, no_graph=False, no_fusion=False, no_temporal=False)
        m2.load_state_dict(m1.state_dict())

        m1.eval()
        m2.eval()
        with torch.no_grad():
            out1 = m1(
                self.ir, self.pmw, self.gprof, self.radar, self.env,
                self.modality_masks, delta_times_hours=self.delta_times,
                seq_pad_mask=self.seq_pad_mask, kinematic_state=self.kinematic_state
            )
            out2 = m2(
                self.ir, self.pmw, self.gprof, self.radar, self.env,
                self.modality_masks, delta_times_hours=self.delta_times,
                seq_pad_mask=self.seq_pad_mask, kinematic_state=self.kinematic_state
            )

        for k in ["intensity", "pressure", "stage_logits", "intensity_change", "ri_logits", "track_delta"]:
            self.assertTrue(torch.equal(out1[k], out2[k]), f"Mismatch in head {k}")

    def test_no_graph_forward_and_shapes(self):
        model = TCGraphFormer(d_model=self.d_model, no_graph=True)
        model.eval()
        with torch.no_grad():
            out = model(
                self.ir, self.pmw, self.gprof, self.radar, self.env,
                self.modality_masks, delta_times_hours=self.delta_times,
                seq_pad_mask=self.seq_pad_mask, kinematic_state=self.kinematic_state
            )
        self.assertEqual(out["intensity"].shape, (self.B,))
        self.assertEqual(out["pressure"].shape, (self.B,))
        self.assertEqual(out["stage_logits"].shape, (self.B, 5))
        self.assertEqual(out["intensity_change"].shape, (self.B, 4))
        self.assertEqual(out["ri_logits"].shape, (self.B,))
        self.assertEqual(out["track_delta"].shape, (self.B, 8))
        self.assertEqual(out["latent"].shape, (self.B, self.d_model))

    def test_no_fusion_forward_and_shapes(self):
        model = TCGraphFormer(d_model=self.d_model, no_fusion=True)
        model.eval()
        with torch.no_grad():
            out = model(
                self.ir, self.pmw, self.gprof, self.radar, self.env,
                self.modality_masks, delta_times_hours=self.delta_times,
                seq_pad_mask=self.seq_pad_mask, kinematic_state=self.kinematic_state
            )
        self.assertEqual(out["intensity"].shape, (self.B,))
        self.assertEqual(out["pressure"].shape, (self.B,))
        self.assertEqual(out["stage_logits"].shape, (self.B, 5))
        self.assertEqual(out["intensity_change"].shape, (self.B, 4))
        self.assertEqual(out["ri_logits"].shape, (self.B,))
        self.assertEqual(out["track_delta"].shape, (self.B, 8))
        self.assertEqual(out["latent"].shape, (self.B, self.d_model))

    def test_no_temporal_forward_and_shapes(self):
        model = TCGraphFormer(d_model=self.d_model, no_temporal=True)
        model.eval()
        with torch.no_grad():
            out = model(
                self.ir, self.pmw, self.gprof, self.radar, self.env,
                self.modality_masks, delta_times_hours=self.delta_times,
                seq_pad_mask=self.seq_pad_mask, kinematic_state=self.kinematic_state
            )
        self.assertEqual(out["intensity"].shape, (self.B,))
        self.assertEqual(out["pressure"].shape, (self.B,))
        self.assertEqual(out["stage_logits"].shape, (self.B, 5))
        self.assertEqual(out["intensity_change"].shape, (self.B, 4))
        self.assertEqual(out["ri_logits"].shape, (self.B,))
        self.assertEqual(out["track_delta"].shape, (self.B, 8))
        self.assertEqual(out["latent"].shape, (self.B, self.d_model))

    def test_backward_pass_amp(self):
        loss_fn = MultiTaskLoss(ri_pos_weight=18.10)
        targets = {
            "intensity": torch.tensor([55.0, 80.0]),
            "intensity_mask": torch.ones(self.B),
            "pressure": torch.tensor([990.0, 960.0]),
            "pressure_mask": torch.ones(self.B),
            "stage": torch.tensor([2, 3]),
            "stage_mask": torch.ones(self.B, dtype=torch.bool),
            "intensity_change": torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]]),
            "intensity_change_mask": torch.ones(self.B, 4),
            "rapid_intensification": torch.tensor([0.0, 1.0]),
            "ri_mask": torch.ones(self.B),
            "track": torch.zeros(self.B, 8),
            "track_mask": torch.ones(self.B, 8),
        }

        for flag_name, kwargs in [
            ("no_graph", {"no_graph": True}),
            ("no_fusion", {"no_fusion": True}),
            ("no_temporal", {"no_temporal": True}),
        ]:
            model = TCGraphFormer(d_model=self.d_model, **kwargs)
            model.train()
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda" if torch.cuda.is_available() else "cpu"):
                preds = model(
                    self.ir, self.pmw, self.gprof, self.radar, self.env,
                    self.modality_masks, delta_times_hours=self.delta_times,
                    seq_pad_mask=self.seq_pad_mask, kinematic_state=self.kinematic_state
                )
                total_loss, loss_dict = loss_fn(preds, targets)
            total_loss.backward()
            optimizer.step()
            self.assertTrue(torch.isfinite(total_loss), f"Loss was not finite for {flag_name}")


if __name__ == "__main__":
    unittest.main()
