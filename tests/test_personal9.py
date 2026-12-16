import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from personal9 import signals


class PersonalTest(unittest.TestCase):
    def test_features_do_not_cross_search_boundaries(self):
        x = pd.DataFrame(
            1.0,
            index=range(4),
            columns=[
                "log_price",
                "price_delta",
                "price_pct",
                "item_age_days",
                "e5",
                "center_r4",
                "pos_r4",
                "pctr",
                "category",
                "user_logcat_view_share_7d",
                "user_item_views_7d",
                "user_item_hours_since_view",
                "user_logcat_views_7d",
                "user_logcat_hours_since_view",
                "user_views_7d",
            ],
        )
        x["price_vs_user_logcat_median_7d"] = [-0.4, 0.1, 0.7, 0.9]
        x["user_item_views_7d"] = [1, 0, 0, 0]
        x["target"] = [0, 3, 1, 0]
        features = signals(x, np.array([0, 0, 1, 1]))
        for frame in features.values():
            self.assertNotIn("target", frame)
        p = features["personal"]
        np.testing.assert_allclose(p.dist_gap, [0.3, 0, 0, 0.2])
        np.testing.assert_array_equal(p.seen_count, [1, 1, 0, 0])
        self.assertNotIn("dist_gap", features["raw"])
        self.assertNotIn("user_views_7d", features["control"])
