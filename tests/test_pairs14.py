import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from final14 import transfer
from trials14 import attributes, reorder


class PairTest(unittest.TestCase):
    def test_isolated_slots(self):
        groups = np.array([0, 1, 0, 2, 1])
        base = np.array([1.0, 2.0, 3.0, 5.0, 4.0])
        pred = np.array([5.0, 1.0, 0.0, 6.0, 3.0])
        other = np.array([3.0, 7.0, 6.0, 8.0, 9.0])
        np.testing.assert_array_equal(reorder(base, groups, pred), [3, 2, 1, 5, 4])
        np.testing.assert_array_equal(
            transfer(base, other, pred, groups), [6, 7, 3, 8, 9]
        )
        np.testing.assert_array_equal(transfer(base, other, base, groups), other)

    def test_size(self):
        self.assertEqual(attributes("куртка 48", "куртка l")[5], 0)
        self.assertEqual(attributes("сапоги 38", "сапоги s")[5], -1)
