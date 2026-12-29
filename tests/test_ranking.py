import unittest

import numpy as np
from scipy.stats import spearmanr

from trustvpr.ranking import correlation, measure, pool, interval


class RankingTests(unittest.TestCase):
    def test_tied_spearman(self):
        x = np.array([[1, 2, 2, 4]])
        y = np.array([[1, 0, -1, 0]])
        self.assertAlmostEqual(correlation(x, y)[0], spearmanr(x[0], y[0]).statistic)

    def test_perfect(self):
        y = np.array([[-1, 0, 1, 0, 1, 0, 0, 0, 0, 0]])
        values, counts = pool([measure(y, y, (y < 0).astype(int))])
        np.testing.assert_allclose(values["ndcg"], 1)
        self.assertEqual(values["precision"][0, 4], .4)
        self.assertEqual(values["capture"][0, 4], 1)
        self.assertEqual(counts["hits"][4], 3)
        self.assertEqual(values["harm_selection"][0, 4], 0)

    def test_ties_and_conditional_rates(self):
        y = np.array([[-1, 1, 0, 0, 0, 0, 0, 0, 0, 0]])
        values, _ = pool([measure(y*0, y, (y < 0).astype(int))])
        self.assertEqual(values["ndcg"][0, 0], 0)
        self.assertEqual(values["harm_selection"][0, 0], 1)
        self.assertEqual(values["harm_share"][0, 4], .2)

    def test_undefined_rate(self):
        y = np.array([[1, 0]*5])
        values, _ = pool([measure(y, y, y*0)])
        self.assertTrue(np.isnan(values["harm_selection"]).all())
        row = {}
        interval(row, "v", np.array([np.nan, np.nan]))
        self.assertEqual((row["v"], row["v_valid"]), ("", 0))
