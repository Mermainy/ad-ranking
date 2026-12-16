import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experts12 import segments
from gate12 import weights


class ExpertTest(unittest.TestCase):
    def test_group_priority(self):
        df = pd.DataFrame(
            {
                "user_history_present": [0, 1, 1, 1, 1, 1],
                "user_item_views_7d": [0, 0, 0, 0, 0, 1],
                "user_logcat_median_view_price_7d": [None, None, None, 12, None, 10],
            }
        )
        g = np.array([0, 1, 2, 2, 3, 3])
        np.testing.assert_array_equal(segments(df, g), [0, 1, 2, 2, 3, 3])
        df["target"] = 3
        np.testing.assert_array_equal(segments(df, g), [0, 1, 2, 2, 3, 3])

    def test_gate(self):
        a = weights(np.eye(3), np.arange(18).reshape(3, 6))
        np.testing.assert_allclose(a.sum(1), 1)
        self.assertTrue((a >= 0).all())
