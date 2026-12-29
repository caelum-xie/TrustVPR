import csv
import unittest

from trustvpr.v03 import ROOT, decisions, evaluate, load


class FrozenReplay(unittest.TestCase):
    def test_archive(self):
        cfg, scenes = load()
        self.assertEqual(sum(map(len, scenes.values())), 2556)
        self.assertEqual(len(scenes), 10)
        self.assertEqual(cfg["primary_budget"], 60)
        self.assertAlmostEqual(evaluate(cfg, scenes, 0)[0], 89.38370398855)
        expected = {}
        with (ROOT / "results/exp42/main.csv").open() as stream:
            for row in csv.DictReader(stream):
                if row["method"] == "fixed8":
                    expected[row["scope"], int(row["budget"])] = row
        for b in range(10, 101, 10):
            stats = evaluate(cfg, scenes, b)
            for key, value in zip(["r1", "risk", "call_pct", "pairs", "corrected", "harmed"], stats):
                self.assertAlmostEqual(value, float(expected["macro10", b][key]))
            for s, rows in scenes.items():
                cuts = cfg["cuts"][cfg["family"][s]]
                out = list(decisions(rows, cuts, b, cfg["policy"]))
                self.assertEqual(sum(k > 0 for k, *_ in out), len(rows)*b//100)
                self.assertTrue(all(1 <= j <= max(1, k) for k, j, *_ in out))
                self.assertAlmostEqual(sum(r == 0 for *_, r in out)*100/len(rows),
                                       float(expected[s, b]["r1"]))
