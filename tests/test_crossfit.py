import unittest
import numpy as np
from trustvpr.crossfit import split
from trustvpr.crossfit_gates import pair_examples,hard_weights
from trustvpr.crossfit_replay import paired_masks,calc,B,METRICS
from trustvpr.spatial_gain_report import decisions,measures


class CrossFitTests(unittest.TestCase):
    def test_disjoint(self):
        held = []
        for i in range(3):
            train,test = split(i)
            self.assertGreater(np.min(abs(train[:,None]-test)),25)
            held.extend(test)
        np.testing.assert_array_equal(held,np.arange(1020))
        np.testing.assert_array_equal(split(2)[0],np.arange(655))

    def test_quotas_and_metrics(self):
        rng = np.random.default_rng(123)
        ranks = np.vstack([rng.random((6,200)),np.ones(200),np.zeros(200)])
        first,full = rng.integers(0,30,(2,*ranks.shape))
        for b in B:
            for h,m in enumerate(paired_masks(ranks,b)):
                np.testing.assert_array_equal(m,decisions(ranks,b,bool(h)))
                ref = measures(first,full,m,b)
                np.testing.assert_allclose(calc(first,full,m,b),np.stack([ref[k] for k in METRICS]))

    def test_pair_direction_and_weights(self):
        y = np.arange(680)%3-1
        x = np.column_stack([y,np.arange(680)//340])
        a,t = pair_examples(x,y)
        self.assertTrue((a[:,1]==0).all())
        self.assertTrue((a[t==1,0]>0).all())
        self.assertTrue((a[t==0,0]<0).all())
        w = hard_weights(x,y)
        self.assertAlmostEqual(w.mean(),1)
        self.assertEqual((w>1).sum(),170)
