import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from train19 import samples


class SampleTest(unittest.TestCase):
    def test_matched_sampling(self):
        df = pd.DataFrame(
            {
                "search_id": [1] * 7 + [2] * 3,
                "key": [1, 2, 1, 3, 4, 5, 4, 1, 2, 3],
                "target": [1, 3, 0, 0, 0, 0, 0, 3, 0, 0],
                "pctr": [0, 0, 1, 0.1, 0.2, 0.4, 0.7, 0, 0.1, 0.2],
            }
        )
        batch = samples(df)
        np.testing.assert_array_equal(batch, samples(df))
        self.assertEqual(len(batch), 2)
        for p, a, b, h in batch:
            self.assertEqual(df.search_id.iloc[[p, a, b, h]].nunique(), 1)
            self.assertGreater(df.target[p], 0)
            self.assertEqual(df.target.iloc[[a, b, h]].sum(), 0)
            self.assertNotEqual(df.key[a], df.key[h])
            self.assertNotEqual(df.key[a], df.key[b])
            if p < 7:
                self.assertTrue({a, b, h} <= {3, 5, 6})
                self.assertEqual(h, 6 if a != 6 else 5)

    def test_too_few_negatives(self):
        df = pd.DataFrame(
            {
                "search_id": [1] * 3,
                "key": [1, 1, 2],
                "target": [1, 0, 0],
                "pctr": [0, 1, 0.5],
            }
        )
        self.assertEqual(samples(df).shape, (0, 4))
