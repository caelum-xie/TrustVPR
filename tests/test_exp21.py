import unittest
import numpy as np
from sklearn.metrics import ndcg_score
from trustvpr.exp21_eval import site_weights,ndcg
from trustvpr.exp21_model import CAL,calibrate,probabilities,edges,priority


class TestBudgetRank(unittest.TestCase):
    def test_marginal_order(self):
        z=np.linspace(-5,5,40)
        y=(z<0).astype(int)
        for name in CAL:
            fit=calibrate(z,y,np.ones(len(y)),name)
            p=probabilities(np.stack([z,z],1),[fit,fit],name)
            self.assertTrue(np.all(np.diff(p,axis=0)>=0))
            if name!="isotonic":
                self.assertGreater(fit[0],0)

    def test_ties(self):
        s=np.array([0.,1.,.5,.5])
        np.testing.assert_allclose(priority(s,np.ones(100)*.5),[0,1,.5,.5])

    def test_clustered_tie_ndcg(self):
        rng=np.random.default_rng(2101)
        group=np.repeat(np.arange(12),[2,3,4]*4)
        y=rng.integers(-1,2,len(group))
        score=rng.integers(0,5,len(group))
        w=site_weights(group)[:12]
        vals=ndcg(w,y,score,[10,50,90])
        for col,row in enumerate(w):
            ix=np.repeat(np.arange(len(group)),np.rint(row*len(group)).astype(int))
            for j,b in enumerate((10,50,90)):
                expected=ndcg_score((y[ix]+1)[None,:],score[ix][None,:],k=len(ix)*b//100)
                self.assertAlmostEqual(vals[j,col],expected)

    def test_no_cross_group_pairs(self):
        rng=np.random.default_rng(21)
        group=np.repeat(np.arange(10),20)
        y=rng.integers(-1,2,200)
        i,j,q,h=edges(rng.normal(size=(200,7)),y,rng.random(200),group,group//2)
        self.assertTrue(np.all(y[i]>y[j]))
        np.testing.assert_array_equal(group[i],group[j])
        self.assertTrue(h.any() and not h.all())
