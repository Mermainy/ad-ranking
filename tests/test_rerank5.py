import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rerank5 import rerank


class RerankTest(unittest.TestCase):
    def test_tail_and_ties(self):
        rank = np.random.default_rng(42).permutation(np.arange(1, 36)).astype(float)
        mask = rank <= 20
        out = rerank(-rank, mask, np.full(20, -1000.0))
        np.testing.assert_array_equal(np.argsort(-out), np.argsort(rank))
        np.testing.assert_array_equal(out[~mask], -rank[~mask])

    def test_move_twentieth_to_first(self):
        rank = np.arange(1, 23, dtype=float)
        out = rerank(-rank, rank <= 20, rank[:20])
        np.testing.assert_array_equal(
            rank[np.argsort(-out)], [*range(20, 0, -1), 21, 22]
        )
