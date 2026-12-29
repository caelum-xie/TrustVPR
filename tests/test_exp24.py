import unittest
import numpy as np
from trustvpr.exp24 import route, measure, oracle_mask, old, rates


class TestBidirectional(unittest.TestCase):
    def test_bound_and_prefix(self):
        rng = np.random.default_rng(2402)
        for n in (111,200,397):
            ix = rng.integers(n,size=(4,n))
            base = rng.random((4,n)) < .6
            val = [rng.normal(size=(n,2)) for _ in range(2)]+[
                rng.normal(size=(n,n,2)) for _ in range(2)]
            streams = route(ix,base,val)
            changed = ix.copy()
            changed[:,64:] = 0
            later = route(changed,base,val)
            for name,mask in streams.items():
                np.testing.assert_array_equal(mask[:,:64],later[name][:,:64])
                np.testing.assert_array_equal(mask.sum(1),base.sum(1))
                self.assertTrue(np.all((mask!=base).sum(1)<=2*(n//100)))
                for i in range(0,n,32):
                    np.testing.assert_array_equal(mask[:,i:i+32].sum(1),base[:,i:i+32].sum(1))
                worst = -(mask.astype(int)-base)
                self.assertTrue(np.all(((mask.astype(int)-base)*worst).mean(1)>=-.02))

    def test_risk_veto(self):
        n = 200
        ix = np.arange(n)[None,:]
        base = ix%2==0
        joint = np.zeros((n,n,2))
        joint[1,0] = [1,-.1]
        val = [np.zeros((n,2))]*2+[joint,joint]
        masks = route(ix,base,val)
        np.testing.assert_array_equal(masks["joint"],base)
        self.assertTrue(masks["joint_unfiltered"][0,1])
        joint[1,0,1] = .1
        self.assertTrue(route(ix,base,val)["joint"][0,1])

    def test_denominator_and_direction(self):
        base = np.arange(200)[None,:]%2==0
        mask = base.copy()
        mask[0,:4] ^= True
        g = np.zeros_like(base,int)
        g[0,:3] = 1
        z = measure(mask,base,g,g,np.ones_like(g),2)
        np.testing.assert_array_equal(rates(z)[:,0],[50,100])
        self.assertTrue(np.isnan(rates(measure(base,base,g,g,g,2))).all())

    def test_risk_oracle(self):
        g = np.zeros((1,200),int)
        r = g.copy()
        base = g.astype(bool)
        base[0,:20] = True
        r[0,:20] = 9
        g[0,20] = r[0,20] = 1
        safe = old.ceilings(g,r,base,2)[2][-1]
        np.testing.assert_array_equal(oracle_mask(g,r,base,safe),base)
