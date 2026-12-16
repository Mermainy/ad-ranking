import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from graph20 import graph


class GraphTest(unittest.TestCase):
    def test_self_paths_duplicates_and_history(self):
        old = pd.DataFrame(
            {
                "search_id": [1, 1, 1, 2],
                "t": ["a", "a", "b", "b"],
                "target": [0, 1, 3, 1],
            }
        )
        now = pd.DataFrame(
            {
                "search_id": [3, 3, 3, 4],
                "t": ["a", "a", "b", "b"],
                "user_item_views_7d": [1, 0, 0, 1],
            }
        )
        x = graph(old, now, "t")
        np.testing.assert_allclose(x.seen_actions, [0, 0, 3 / np.sqrt(2), 0], rtol=1e-6)
        np.testing.assert_allclose(
            x.all_actions,
            [1 / np.sqrt(3), 1 / np.sqrt(3), 3 / np.sqrt(2), 0],
            rtol=1e-6,
        )
        self.assertEqual(graph(old, now, "t", limit=1).all_actions[0], 0)

    def test_unknown_node(self):
        old = pd.DataFrame({"search_id": [1], "t": ["x"], "target": [3]})
        now = pd.DataFrame({"search_id": [2], "t": ["y"], "user_item_views_7d": [0]})
        self.assertEqual(graph(old, now, "t").to_numpy().sum(), 0)
