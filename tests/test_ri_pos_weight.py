"""
Unit test for ri_pos_weight defaults and validation:
- Validates that MultiTaskLoss defaults to 18.10 (strictly derived from 100GB TRAIN: 9016 neg / 498 pos)
- Rejects non-positive or invalid weights with ValueError
"""

import unittest
import torch
from src.training.losses import MultiTaskLoss


class TestRiPosWeight(unittest.TestCase):
    def test_default_value(self):
        loss_fn = MultiTaskLoss()
        self.assertAlmostEqual(loss_fn.ri_weight.item(), 18.10, places=2)

    def test_explicit_value(self):
        loss_fn = MultiTaskLoss(ri_pos_weight=18.10)
        self.assertAlmostEqual(loss_fn.ri_weight.item(), 18.10, places=2)

    def test_invalid_values(self):
        with self.assertRaises(ValueError):
            MultiTaskLoss(ri_pos_weight=0.0)
        with self.assertRaises(ValueError):
            MultiTaskLoss(ri_pos_weight=-5.0)
        with self.assertRaises(ValueError):
            MultiTaskLoss(ri_pos_weight=None)


if __name__ == "__main__":
    unittest.main()
