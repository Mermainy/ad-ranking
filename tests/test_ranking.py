import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from compare import paired
from extra import norm
from features import FOLDS
from improve import action_weights
from lexical import grams, lexical
from rank import evaluate


class RankingTest(unittest.TestCase):
    def test_action_weights(self):
        y = np.array([0, 1, 0, 1, 3])
        weights = action_weights(y, np.array([0, 0, 1, 1, 1]))
        np.testing.assert_allclose(weights[:2], 1)
        np.testing.assert_allclose(
            weights[2:], np.array([1, 1, 3]) / (3 + 1 / np.log2(3))
        )
        with self.assertRaises(ValueError):
            action_weights(np.zeros(2), np.zeros(2, dtype=int))

    def test_transliteration(self):
        import duckdb

        with duckdb.connect() as db:
            row = db.execute(
                f"select {norm('q')} from (select 'зара c.p. 46' as q)"
            ).fetchone()
        self.assertEqual(row[0], "zara cp 46")

    def test_linear_gain_and_tie(self):
        # Lexical order of IDs is 10, 2.
        data = pd.DataFrame(
            {
                "search_id": ["x", "x", "y"],
                "day": [3] * 3,
                "item_id": ["10", "2", "3"],
                "target": [1, 3, 0],
                "score": [0.2, 0.2, 1],
            }
        )
        out = evaluate(data)
        self.assertEqual(list(out.search_id), ["x"])
        self.assertAlmostEqual(
            out.ndcg_at_10.iloc[0], (1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3))
        )

    def test_cutoff(self):
        df = pd.DataFrame(
            {
                "search_id": ["x"] * 11,
                "day": [4] * 11,
                "target": [0] * 10 + [3],
                "score": np.arange(11, 0, -1),
            }
        )
        self.assertEqual(evaluate(df).ndcg_at_10.iloc[0], 0)

    def test_lexical(self):
        self.assertEqual(lexical("чай чай кофе", "чай")[0], 0.5)
        for i, pair in enumerate(
            [("a", ""), ("1", "a"), ("1", "2"), ("1 2", "1"), ("1,5", "1.5 кг")]
        ):
            self.assertEqual(lexical(*pair)[1], i)
        self.assertEqual(lexical("", ""), (0, 0, True, True))
        self.assertEqual(list(grams("abcd")), ["abc", "bcd", "abcd"])

    def test_folds(self):
        for train, valid in FOLDS.values():
            self.assertLess(max(train), min(valid))
        self.assertFalse(set(FOLDS["main"][1]) & set(FOLDS["repeat"][1]))

    def test_bootstrap(self):
        np.testing.assert_allclose(paired(np.ones(7)), [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
