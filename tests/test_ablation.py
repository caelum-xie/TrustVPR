import unittest
import numpy as np
from trustvpr.ablation import CONFIGS, Fixed, control
from trustvpr.ablation_report import adjusted
from trustvpr.online_budget import BUDGETS


class AblationTests(unittest.TestCase):
    def test_balanced_design(self):
        self.assertEqual(len(set(CONFIGS)),28)
        for b in (20,50,80):
            self.assertEqual(sum(c[-1]==b and c[0]!="recompute" for c in CONFIGS),8)

    def test_fixed_direction_and_ties(self):
        self.assertTrue(Fixed(.2,None).step(.1))
        self.assertFalse(Fixed(.2,None).step(.2))
        self.assertTrue(Fixed(-.2,{}).step(.3))
        self.assertFalse(Fixed(-.2,{}).step(.2))

    def test_neutral_quota_adjustment(self):
        first = np.zeros(10,dtype=int)
        full = np.ones(10,dtype=int)
        for count in (0,2,5,8,10):
            call = np.arange(10)<count
            self.assertAlmostEqual(adjusted(first,full,call,50).sum(),5)
            self.assertAlmostEqual(adjusted(full,first,call,50).sum(),5)

    def test_margin_quota(self):
        cal = {"shared":{str(b):b/100 for b in BUDGETS}}
        for b in BUDGETS:
            c = control(("shared","margin","online",b),200,{},cal)
            self.assertEqual(sum(c.step(.5) for _ in range(200)),2*b)
