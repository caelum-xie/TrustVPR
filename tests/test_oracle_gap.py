import unittest
from itertools import combinations

import numpy as np

from trustvpr.oracle_gap import BUDGETS, MarginBudget, online, ranked


class OracleTests(unittest.TestCase):
    def test_quota_and_controller(self):
        scores = np.random.default_rng(42).integers(0, 8, (4, 83)).astype(float)
        scores[0] = 1
        prior = {b: b / 10 for b in BUDGETS}
        actual = online(scores, prior)
        for row, calls in zip(scores, actual):
            for b, mask in zip(BUDGETS, calls):
                ctl = MarginBudget(len(row), b, prior)
                self.assertEqual(mask.tolist(), [ctl.step(x) for x in row])
                self.assertEqual(mask.sum(), b * len(row) // 100)

    def test_exact_oracle_including_forced_harm(self):
        delta = np.array([[1, -1, 0, 0, -1, 1, -1, 1, -1, 0]])
        best = ranked(delta, delta)[0]
        for k, value in enumerate(best, 1):
            self.assertEqual(value, max(map(sum, combinations(delta[0], k))))

    def test_stable_ties(self):
        delta = np.array([[-1, 1] * 5])
        np.testing.assert_array_equal(ranked(delta, np.zeros_like(delta))[0],
                                      delta[0].cumsum()[:-1])
