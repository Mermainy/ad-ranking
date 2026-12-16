import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare4 import Metric, members
from round4 import TRIALS, Context


class ContextTest(unittest.TestCase):
    def test_padding_and_permutation(self):
        net = Context(5, "attn", 0).eval()
        x = torch.randn(1, 3, 5)
        valid = torch.tensor([[True, True, False]])
        with torch.no_grad():
            a = net(x, valid)
            x[:, 2] = 123
            b = net(x[:, [1, 0, 2]], valid)
        torch.testing.assert_close(a, b[:, [1, 0, 2]], atol=1e-5, rtol=1e-5)

    def test_stable_tie_and_cutoff(self):
        frame = pd.DataFrame(
            {"search_id": [1] * 11 + [2, 2] + [3], "target": [0] * 10 + [3, 0, 1, 1]}
        )
        np.testing.assert_allclose(Metric(frame)(np.zeros(14)), [0, 1 / np.log2(3), 1])

    def test_members(self):
        for name in ("union", "attention_e5_product", "multi", "full"):
            tags = members(name)
            self.assertEqual(len(tags), len(set(tags)))
            self.assertTrue(set(tags) <= TRIALS.keys())
