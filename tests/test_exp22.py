import unittest
import numpy as np
from trustvpr.exp22_model import replay,METHODS,e
from trustvpr.exp22_replay import dynamic
from trustvpr.exp22_strict import guard


class TestSafety(unittest.TestCase):
    def test_equal_quota_and_batch(self):
        rng=np.random.default_rng(22)
        for n in (19,111,140,200,397):
            c,r,lo=rng.random((3,n))
            lo-=.4
            for b in (10,50,90):
                base=e.decisions(c[None],b,True)
                for method in METHODS:
                    calls,rank,price,_=replay(c,r,lo,b,method)
                    np.testing.assert_array_equal(calls,dynamic(c[None],r[None],lo[None],b,method,base)[0])
                    self.assertEqual(calls.sum(),n*b//100)
                    if method in ("local","joint","guard"):
                        self.assertTrue(np.all((rank==c)|(abs(c-price)<=.10)))
                    if method in ("joint","lcb"):
                        self.assertTrue(np.all((rank==c)|(lo>0)))

    def test_swap_bound(self):
        rng=np.random.default_rng(223)
        for n in (99,199,200,201,300,400,650):
            c=rng.uniform(.25,.75,n)
            for budget in e.B:
                take,_,swaps=guard(c,1-c,budget,n//200)
                base=e.decisions(c[None],budget,True)[0]
                self.assertEqual(np.count_nonzero(take!=base),2*swaps)
                # Adversarial outcomes: new calls harm, removed calls would have helped.
                worst=-np.sign(take.astype(int)-base)
                self.assertGreaterEqual(100*np.mean((take.astype(int)-base)*worst),-1)

    def test_no_evidence(self):
        c=np.linspace(.1,.9,200)
        for method in ("joint","lcb"):
            calls,r,_,_=replay(c,1-c,np.zeros_like(c),50,method)
            np.testing.assert_array_equal(calls,e.decisions(c[None],50,True)[0])
            np.testing.assert_array_equal(r,c)
