import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from competition13 import competition
from rank13 import pick


class RankingTest(unittest.TestCase):
    def test_promote_one(self):
        b = np.array([9.0, 8, 7, 6, 5, 4, 0, 1])
        g = np.array([0] * 6 + [1, 1])
        rank = np.array([1, 2, 3, 4, 5, 6, 2, 1])
        p = pick(b, rank, np.array([1, 2, 3, 4, 5, -np.inf, 1, 1]), g)
        self.assertEqual(np.argsort(-p[:6]).tolist(), [4, 0, 1, 2, 3, 5])
        self.assertGreater(p[7], p[6])

    def test_competitors(self):
        v = torch.tensor([[[1.0, 0], [1.0, 0], [0.0, 1], [1.0, 0]]])
        p = torch.tensor([[3.0, 2, 1, 0]])
        y = competition(v, p, -p, torch.tensor([[True, True, True, False]]))
        self.assertEqual(y[0, :, 7].tolist()[:3], [1, 0, 0])
        self.assertEqual(y[0, 0, 1], 1)
        single = competition(v[:, :1], p[:, :1], -p[:, :1], torch.tensor([[True]]))
        self.assertTrue((single == 0).all())
