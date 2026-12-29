import unittest
from itertools import combinations
import numpy as np
from trustvpr.exp23 import ceilings, guarded, e
from trustvpr.exp22_strict import guard


class TestExchange(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(230)
        for n, q in [(7,3),(8,4),(9,6)]:
            a, b = rng.choice([0,1,3,10], (2,100,n))
            g, r = (b==0).astype(int)-(a==0), a-b
            base = rng.random((100,n)).argsort(1)<q
            free, raw, safe, edits, _ = ceilings(g,r,base,3)
            calls = np.zeros((len(list(combinations(range(n),q))),n), int)
            for row, idx in zip(calls,combinations(range(n),q)):
                row[list(idx)] = 1
            for i, ref in enumerate(base):
                delta = calls-ref
                vals = np.stack([delta@g[i], delta@r[i], -(delta>0).sum(1)], 1)
                def optimum(v):
                    h, s, neg = max(map(tuple, v))
                    return (h,s,-neg)
                self.assertEqual(tuple(free[i]),optimum(vals))
                for k in range(4):
                    v = vals[vals[:,2]>=-k]
                    self.assertEqual(tuple(raw[k,i]),optimum(v))
                    self.assertEqual(tuple(safe[k,i]),optimum(v[v[:,1]>=0]))
                    if i==0:
                        self.assertEqual(len(edits[k]),2*safe[k,i,2])

    def test_conflict(self):
        # Removing a call saving nine risk units to gain one hit costs eight.
        g, r = np.array([[0,1,0]]), np.array([[9,1,0]])
        _, raw, safe, _, _ = ceilings(g,r,np.array([[True,False,False]]),1)
        self.assertEqual(tuple(raw[1,0]),(1,-8,1))
        self.assertEqual(tuple(safe[1,0]),(0,0,0))

    def test_replay(self):
        rng = np.random.default_rng(239)
        c, p = rng.random((2,5,397))
        for b in (10,50,90):
            base = e.decisions(c,b,True)
            for k in (0,1,3):
                masks = guarded(c,p,0*c,base,b,k,False)
                for i,row in enumerate(masks):
                    np.testing.assert_array_equal(row,guard(c[i],p[i],b,k)[0])
                np.testing.assert_array_equal(guarded(c,p,0*c,base,b,k,True),base)
