import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tune7 import objective


class TuneTest(unittest.TestCase):
    def test_padding_is_ignored(self):
        x = torch.tensor([[0.7, 0.8, 0.99]], requires_grad=True)
        y = torch.tensor([[0.0, 1.0, 3.0]])
        m = torch.tensor([[True, True, False]])
        value = objective(x, y, m)
        torch.testing.assert_close(value, objective(x[:, :2], y[:, :2], m[:, :2]))
        value.backward()
        self.assertEqual(x.grad[0, 2].item(), 0)
        self.assertLess(x.grad[0, 1].item(), 0)

    def test_contact_has_more_weight(self):
        x = torch.tensor([[0.78, 0.76]])
        m = torch.ones_like(x, dtype=torch.bool)
        y = torch.tensor([[3.0, 1.0]])
        self.assertLess(objective(x, y, m), objective(x.flip(1), y, m))
