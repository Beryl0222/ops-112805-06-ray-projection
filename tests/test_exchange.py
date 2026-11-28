"""保存在交换资料中的输入关系。"""

import json
from pathlib import Path
import unittest

import numpy as np


SAMPLE = Path(__file__).resolve().parents[1] / "examples" / "cases.json"


class ExchangeTest(unittest.TestCase):
    def test_sample_contract(self):
        d = json.loads(SAMPLE.read_text(encoding="utf-8"))
        self.assertEqual([len(axis)-1 for axis in d["axes"]], d["volume"]["shape"])
        self.assertEqual(np.prod(d["volume"]["shape"]), len(d["volume"]["values"]))
        self.assertIn(d["rays"][0]["origin"][1], d["axes"][1])
        self.assertEqual(d["rays"][0]["raw_direction"][1], 0)
        self.assertNotEqual(d["requests"][0]["masked"], d["requests"][1]["masked"])
