import unittest
import numpy as np
from trustvpr.exp41 import classify,pick
from trustvpr.exp37_report import select


class FailureTests(unittest.TestCase):
    def test_barriers(self):
        def label(n,m,f,score,other=12):
            return classify(np.array([False,True,False]),np.array([512,n,512]),
                np.array([50,m,90]),np.array([10,f,other]),np.array([2.,score,3.]))
        self.assertEqual(label(5,4,0,1),"few_points")
        self.assertEqual(label(512,6,0,1),"few_matches")
        self.assertEqual(label(512,12,7,1),"few_inliers")
        self.assertEqual(label(512,14,11,4),"veto_only")
        self.assertEqual(label(512,14,11,2),"score_and_margin")
        self.assertEqual(label(512,20,15,2),"global_reversal")
        self.assertEqual(label(512,20,15,2,30),"competition")

    def test_exp37_parity(self):
        rng=np.random.default_rng(41)
        for _ in range(200):
            c=np.sort(rng.random(10))[::-1]
            f=rng.integers(0,512,10)
            self.assertEqual(pick(np.log1p(f.astype(float))+10*c,f),select(f,c,True))

    def test_replacement(self):
        self.assertEqual(pick(np.array([5.,6.]),np.array([9,11])),0)
        self.assertEqual(pick(np.array([5.,6.]),np.array([9,12])),1)
        self.assertEqual(pick(np.array([5.,6.]),np.array([9,11]),False),1)
