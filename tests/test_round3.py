import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import duckdb
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import history3
from text3 import lexical


class ThirdRoundTests(unittest.TestCase):
    def test_strict_history(self):
        with tempfile.TemporaryDirectory() as tmp, duckdb.connect() as db:
            path = Path(tmp)
            db.execute(f"""copy (select s search_id, 'a' item_id,1 as day,age item_age_days,
                .25 pctr, 5 log_price, 0 target,1 pctr_rank,'term' q, 5 user_views_7d
                from (values ('a',2),('b',2),('c',1),('d',3)) z(s,age))
                to '{path.as_posix()}/day1.parquet' (format parquet)""")
            with patch.object(history3, "ROOT", path):
                history3.history(db, 1)
            rows = db.execute(f"""select prior_query, elapsed_query
                from '{path.as_posix()}/r3_past_1.parquet' order by search_id""").fetchall()
            self.assertEqual(rows, [(1, 1), (1, 1), (0, None), (3, 1)])

    def test_lexical(self):
        a, b, c = list(lexical("найк 42", ["nike 42", "nike 43", ""]))
        self.assertGreater(a[0], b[0])
        self.assertEqual(a[-2:], [3, 3])
        self.assertEqual(b[-1], 2)
        self.assertEqual(c[0], 0)
        self.assertTrue(np.isfinite([a, b, c]).all())

    def test_set_order(self):
        import torch

        from set_rank import SetRank

        net = SetRank(5).eval()
        x = torch.randn(1, 4, 5)
        mask = torch.tensor([[True, True, True, False]])
        order = [2, 0, 1, 3]
        with torch.no_grad():
            y = net(x, mask)
            x[:, 3, :] = 1000
            torch.testing.assert_close(y[:, order], net(x[:, order], mask))
