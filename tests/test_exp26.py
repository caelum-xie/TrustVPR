import unittest
import numpy as np
from trustvpr.exp26 import route, model, q, METHODS, WINDOWS


class TestExchangeClassifier(unittest.TestCase):
    def test_consensus_and_risk(self):
        def constant(s):
            return [[-s,0],[0,0],[s,0]]
        fit = dict(direct=constant(2),hard=constant(1),cost=constant(.8),risk=[0,1])
        t = np.array([[1.],[-1.]])
        vals = model.scores(t,fit)
        for key in METHODS:
            self.assertGreater(vals[key][0],0)
            self.assertTrue(np.isneginf(vals[key][1]))
            np.testing.assert_allclose(vals[key],model.scores(t,fit,key)[key])
        fit["cost"] = constant(-1)
        self.assertTrue(np.isneginf(model.scores(t,fit)["reject"]).all())

    def test_exchange_limits_and_prefix(self):
        rng = np.random.default_rng(26)
        for n in (111,200,397):
            ids = rng.integers(n,size=(7,n))
            base = rng.random(ids.shape)<.5
            u,d = rng.random((2,n,2))
            t = rng.normal(size=(n,n,2))
            table = np.where((t[...,0]>0)&(t[...,1]>=0),t[...,0],-np.inf)
            for w in WINDOWS:
                expected = q.policies(ids,base,(u,d,None,t,np.zeros(n)),w)[0]
                tables = dict(joint=table,refuse=np.full_like(table,-np.inf))
                res = route(ids,base,u,d,tables,w)
                np.testing.assert_array_equal(res["joint"],expected)
                np.testing.assert_array_equal(res["refuse"],base)
                alt = ids.copy()
                alt[:,32:] = 0
                np.testing.assert_array_equal(route(alt,base,u,d,tables,w)["joint"][:,:32],expected[:,:32])
                gain = base.astype(int)-expected
                q.stats(expected,base,gain,gain,np.ones_like(gain),w)
                self.assertTrue(np.all(100*(gain**2).mean(1)<=2))

    def test_pair_features(self):
        a = np.array([[1.,2.],[3.,9.]])
        d = np.array([[0.,2.],[5.,1.]])
        z = model.features(a,d,[10,30])
        np.testing.assert_allclose(z[1],model.features(a[1:],d[1:],30)[0])
        np.testing.assert_allclose(z[1],[3,4,4,1,1,3,12,4,-.2])
