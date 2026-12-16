import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mining6 import MODES, weights


class MiningTest(unittest.TestCase):
    def test_per_query_weight_conservation(self):
        x = pd.DataFrame(
            {
                "pos_r4": [1, 12, 2, 1, 1, 4, 3],
                "pos_cat": [1, 12, 2, 1, 1, 4, 3],
                "pos_attention": [2, 1, 3, 1, 1, 4, 3],
                "pos_e5_product": [1, 11, 2, 1, 1, 4, 3],
            }
        )
        g = np.array([0, 0, 0, 1, 2, 2, 2])
        y = np.array([0, 0, 3, 1, 0, 0, 1])
        w = np.array([0.3, 0.3, 0.9, 1.0, 1.0, 1.0, 1.0])
        for mode in MODES:
            out = weights(x, y, g, w, mode)
            np.testing.assert_array_equal(out[y > 0], w[y > 0])
            np.testing.assert_allclose(
                np.bincount(g, weights=out), np.bincount(g, weights=w)
            )
            self.assertTrue((out > 0).all())
        self.assertGreater(weights(x, y, g, w, "top3")[0], w[0])
        self.assertGreater(weights(x, y, g, w, "disputed")[1], w[1])
        np.testing.assert_array_equal(weights(x, y, g, w, "uniform"), w)
