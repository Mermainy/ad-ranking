import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from intent11 import COLS, pair


def flags(q, t):
    return dict(zip(COLS, pair(q, t)))


class IntentTest(unittest.TestCase):
    def test_role(self):
        self.assertTrue(flags("iphone 15", "чехол для iphone 15")["wrong_role"])
        self.assertFalse(flags("iphone 15", "iphone 15 с чехлом")["wrong_role"])
        self.assertTrue(flags("чехол iphone 15", "чехол для iphone 15")["same_role"])

    def test_model(self):
        self.assertEqual(flags("айфон 15", "iphone 14")["model"], 2)
        self.assertTrue(flags("айфон 15", "iphone 15 pro")["extra_variant"])
        self.assertTrue(flags("iphone 15 128gb", "iphone 15 256гб")["conflict"])

    def test_condition(self):
        self.assertTrue(flags("iphone 15", "iphone 15 на запчасти")["broken"])
        self.assertFalse(
            flags("iphone 15 на запчасти", "iphone 15 на запчасти")["broken"]
        )
        self.assertTrue(flags("iphone 15", "копия iphone 15")["replica"])
        self.assertFalse(flags("копия iphone 15", "копия iphone 15")["replica"])
