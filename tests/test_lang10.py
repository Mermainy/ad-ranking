import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lang10 import COLS, pair, word
from target10 import adjust


class LanguageTest(unittest.TestCase):
    def test_dictionary(self):
        for a, b in [
            ("yfqr", "nike"),
            ("айфон", "iphone"),
            ("lenovoo", "lenovo"),
            ("кожаные", "leather"),
        ]:
            self.assertEqual(word(a), b)

    def test_cross(self):
        a = dict(
            zip(
                COLS,
                pair(
                    "нев балланс кроссовки коричневые женские",
                    "new balance women brown sneakers",
                    {},
                ),
            )
        )
        for key in ["brand", "product", "color", "attributes", "canonical"]:
            self.assertEqual(a[key], 1)

    def test_numbers(self):
        self.assertEqual(pair("ртх 3060", "rtx3060", {})[9], 1)
        self.assertEqual(pair("ртх 3060", "rtx4060", {})[9], 0)

    def test_gate(self):
        np.testing.assert_allclose(
            adjust(
                np.array([1.0, 2.0, 9.0]),
                np.array([0, 0, 1]),
                np.array([True, False, True]),
            ),
            [-0.5, 0, 0],
        )
