import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from neural18 import objective


class LossTest(unittest.TestCase):
    def test_prefers_contact_and_ignores_padding(self):
        for kind in ("approx", "lambda", "list"):
            y = torch.tensor([[3.0, 1.0, 0.0, 3.0]])
            valid = torch.tensor([[True, True, True, False]])
            s = torch.tensor([[1.0, 0.0, -1.0, 999.0]], requires_grad=True)
            a = objective(s, y, valid, kind)
            self.assertLess(a, objective(s[:, [1, 0, 2, 3]], y, valid, kind))
            torch.testing.assert_close(
                a, objective(s[:, :3], y[:, :3], valid[:, :3], kind)
            )
            a.backward()
            self.assertTrue(torch.isfinite(s.grad).all())
            self.assertEqual(s.grad[0, 3], 0)

    def test_top10_and_symmetry(self):
        y = torch.zeros((1, 12))
        y[0, 10] = 1
        mask = torch.ones_like(y, dtype=torch.bool)
        s = torch.arange(12, 0, -1, dtype=torch.float).unsqueeze(0).requires_grad_()
        objective(s, y, mask, "lambda").backward()
        self.assertEqual(s.grad[0, 11], 0)
        self.assertLess(s.grad[0, 10], 0)
        for k in ("approx", "lambda"):
            torch.testing.assert_close(
                objective(s, y, mask, k), objective(s.flip(1) + 2, y.flip(1), mask, k)
            )
