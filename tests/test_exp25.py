import unittest
from itertools import product
import numpy as np
from trustvpr.exp25 import local, latency, policies, p


class TestLocalExchange(unittest.TestCase):
    def test_oracle_exhaustive(self):
        rng = np.random.default_rng(25)
        n = 9
        all_calls = np.array(list(product([False,True],repeat=n)))
        for w in (2,3,4,7,9):
            for cap in (1,2,3):
                a,b = rng.choice([0,1,3,10],size=(2,50,n))
                g,r = (b==0).astype(int)-(a==0),a-b
                base = rng.random((50,n))<.5
                out = local(g,r,base,w,cap)
                for i,ref in enumerate(base):
                    diff = all_calls.astype(int)-ref
                    count = (diff>0).sum(1)
                    valid = (count<=cap)&(diff@r[i]>=0)
                    for lo in range(0,n,w):
                        hi = min(lo+w,n)
                        valid &= diff[:,lo:hi].sum(1)==0
                        valid &= (diff[:,:hi]>0).sum(1)<=(cap*hi+n-1)//n
                    best = max(zip(diff[valid]@g[i],diff[valid]@r[i],-count[valid]))
                    d = out[i].astype(int)-ref
                    self.assertEqual((d@g[i],d@r[i],-(d>0).sum()),best)
                    self.assertTrue((all_calls[valid]==out[i]).all(1).any())

    def test_clock(self):
        rng = np.random.default_rng(2525)
        for w in (1,4,8,32):
            for period in (10,20,40):
                front,tail = rng.uniform(3,25,(2,8,25))
                mask = rng.random(front.shape)<.6
                times = latency(front,tail,mask,w,period,.23)
                for j in range(8):
                    clock = 0
                    response,queue,wait = [],[],[]
                    for lo in range(0,25,w):
                        idx = range(lo,min(25,lo+w))
                        ready = []
                        for i in idx:
                            clock = max(clock,i*period)
                            queue.append(clock-i*period)
                            clock += front[j,i]
                            ready.append(clock)
                        clock += .23
                        barrier = clock
                        wait.extend(barrier-np.array(ready))
                        for i in idx:
                            clock += mask[j,i]*tail[j,i]
                            response.append((clock if mask[j,i] else barrier)-i*period)
                    np.testing.assert_allclose(times[:,j],[np.mean(response),*np.percentile(response,[50,95]),
                                             np.mean(queue),np.mean(wait)],atol=1e-10)

    def test_protection(self):
        rng = np.random.default_rng(2501)
        n = 340
        base = rng.random((8,n))<.5
        ix = rng.integers(n,size=base.shape)
        a,d = rng.random((2,n,2))
        raw,joint = rng.random((2,n,n,2))
        for w in (4,16,32,96):
            val = (a,d,raw,joint)
            orig,prot = policies(ix,base,(*val,np.ones(n)),w)
            np.testing.assert_array_equal(prot,base)
            np.testing.assert_array_equal(orig,p.route(ix,base,val,w)["joint"])
            np.testing.assert_array_equal(orig,policies(ix,base,(*val,np.zeros(n)),w)[1])
