import json
import unittest

import numpy as np

from trustvpr.risk import loss, OUT, predict, allocate, B
from trustvpr.risk_report import audit


class RiskTests(unittest.TestCase):
    def test_loss_edges_and_direction(self):
        errors = np.array([0, 2, 3, 5, 6, 20, 21, 200])
        for d in (errors, -errors):
            np.testing.assert_array_equal(loss(d), [0, 0, 1, 1, 3, 3, 10, 10])
        self.assertEqual(loss(146)-loss(4), 9)
        self.assertEqual(loss(1)-loss(5), -1)

    def test_expected_loss_reduction(self):
        m = dict(center=[0], scale=[1], policy="risk", coef=[[0],[0],[0]],
                 classes=[-10,0,10], intercept=np.log([.1,.2,.7]))
        self.assertAlmostEqual(predict(m,[0]), 6.)

    @unittest.skipUnless((OUT / "models.json").is_file(), "Requires local risk/models.json")
    def test_saved_models(self):
        for m in json.loads((OUT/"models.json").read_bytes()).values():
            score = predict(m, np.array([m["center"]]*200))
            self.assertTrue(np.all(np.abs(score) <= 10))
            for b in B:
                self.assertEqual(allocate(score,b,m["prior"]).sum(),2*b)

    @unittest.skipUnless((OUT / "per_query.csv").is_file(), "Requires local risk/per_query.csv")
    def test_decisions_and_tables(self):
        self.assertEqual(len(audit(write=False)),378)
