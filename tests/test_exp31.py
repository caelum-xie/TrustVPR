import unittest
import numpy as np
from trustvpr.exp31_report import choose,calibrate,reliability
from trustvpr.exp31 import proposals


class TestBoundary(unittest.TestCase):
    def test_calibrate(self):
        raw=np.array([[.2,.3,.5],[.1,.8,.1]])
        np.testing.assert_allclose(calibrate(raw,[[1,0]]*3),raw)
        cal=calibrate(raw,[[1,-1],[.5,0],[2,1]])
        np.testing.assert_allclose(cal.sum(1),1)
        self.assertTrue((cal>0).all())

    def test_empirical_ece(self):
        p=np.tile([.25,.5,.25],(4,1))
        a=reliability(np.zeros(4,int),p,np.array([-1,0,0,1]))
        np.testing.assert_allclose(a[:30,0],0)
        self.assertAlmostEqual(a[30,0]/4,.625)

    def test_quota(self):
        rng=np.random.default_rng(31)
        rr=np.repeat(np.arange(1001),12)
        lim=np.tile(np.repeat([1,2,3],4),1001)
        s=rng.choice([-1,0,1],size=len(rr))
        spent=np.zeros(1001)
        expected=[]
        for i,x,q in zip(rr,s,lim):
            t=x>0 and spent[i]<q
            expected.append(t)
            spent[i]+=t
        np.testing.assert_array_equal(choose(s,rr,lim,3),expected)

    def test_proposals(self):
        ix=np.arange(6)[None,:]
        base=ix%2==0
        table=np.zeros((6,6,4))
        table[3,0,0]=1
        table[1,2,1]=1
        table[5,4,2]=-1
        for z,expected in zip(proposals(ix,base,np.ones(6),np.ones(6),table,4),[(3,0),(1,2)]):
            self.assertEqual(tuple(t.item() for t in z),(0,0,*expected))
