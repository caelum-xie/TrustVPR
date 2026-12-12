import unittest
from random import Random

from trustvpr.online_budget import BUDGETS, MarginBudget


class BudgetTests(unittest.TestCase):
    prior = {b: b/100 for b in BUDGETS}

    def test_sequence_quota(self):
        rng = Random(20)
        for n in (1, 11, 200, 340):
            for b in BUDGETS:
                for stream in ([0.]*n, [1.]*n, [rng.random() for _ in range(n)]):
                    c = MarginBudget(n, b, self.prior)
                    used = 0
                    for score in stream:
                        used += c.step(score)
                        self.assertLessEqual(c.quota, c.left)
                        self.assertGreaterEqual(c.quota, 0)
                    self.assertEqual(used, n*b//100)
                    with self.assertRaises(ValueError):
                        c.step(0.)

    def test_cut_is_causal_and_tie_is_not_fallback(self):
        a, b = (MarginBudget(200, 50, self.prior) for _ in range(2))
        self.assertFalse(a.step(.5))
        self.assertTrue(b.step(.01))
        self.assertEqual(a.cut, b.cut)
        self.assertEqual(a.cut, .5)

    def test_window(self):
        controller = MarginBudget(340, 50, self.prior)
        for i in range(80):
            controller.step(i/100)
        self.assertEqual(list(controller.history), [i/100 for i in range(16, 80)])


if __name__ == "__main__":
    unittest.main()
