import unittest
import numpy as np
from trustvpr.estimators import pairs, label, OUT, r
from trustvpr.oracle_gap import read


class EstimatorTests(unittest.TestCase):
    def test_mirrored_pairs(self):
        x = np.array([[0.], [1.], [3.]])
        u,y,w = pairs([(x,np.array([0,0,1])), (x+100,np.array([0,1,2]))])
        self.assertEqual(len(y),10)
        np.testing.assert_array_equal(u[:5],-u[5:])
        self.assertTrue((u[y==1]>0).all())
        self.assertTrue((np.abs(u)<=3).all())
        self.assertAlmostEqual(w.mean(),1)

    def test_distinct_utility(self):
        route = r.Route(np.array([0,0]),None,np.array([146,1]),np.array([4,150]))
        np.testing.assert_array_equal(label(route,"gain"),[0,-1])
        np.testing.assert_array_equal(label(route,"risk"),[9,-10])

    @unittest.skipUnless((OUT / "summary.csv").is_file(), "Requires local estimators/summary.csv")
    def test_replay(self):
        rows = read(OUT/"summary.csv")
        self.assertEqual(len(rows),1512)
        old = {(v["experiment"],v["architecture"],v["gate"],v["budget_pct"]):v
               for v in read(r.OUT/"summary.csv")}
        for v in rows:
            if v["model"]=="logistic":
                ref = old[v["experiment"],v["architecture"],v["target"],v["budget_pct"]]
                for m in r.METRICS:
                    for suffix in ("","_lo95","_hi95"):
                        self.assertAlmostEqual(float(v[m+suffix]),float(ref[m+suffix]))
            for k in ("ndcg","risk_ndcg","precision","capture","harm_selection"):
                if v[k]:
                    self.assertTrue(0<=float(v[k])<=1.0000001)
