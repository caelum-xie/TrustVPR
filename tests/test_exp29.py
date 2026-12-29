import itertools
import unittest
import numpy as np
from trustvpr.exp29 import DLL, solve
from trustvpr.exp29_model import platt
from trustvpr.exp29_report import metrics


class TestExecutable(unittest.TestCase):
    def test_platt(self):
        x=np.array([-1.,-.5,0,.3,.6,.8])
        y=np.array([0,0,1,0,1,1])
        self.assertGreater(platt(x,y,np.ones(6))[0],0)
        self.assertGreater(platt(x,1-y,np.ones(6))[0],0)

    def test_precision(self):
        data=np.zeros((1,21,2))
        data[0,:18,0]=[20,6,4,5,7,3,1,2,4,2,1,1,0,1,2,2,1,1]
        stats=metrics(data,1)
        np.testing.assert_allclose(stats[0,3:6,0],[50,50,25])
        self.assertTrue(np.isnan(stats[0,3:6,1]).all())

    @unittest.skipUnless(DLL.exists(),"Build the EXP-29 .NET solver before integration tests")
    def test_nested_oracle_by_enumeration(self):
        rng=np.random.default_rng(29)
        n=300
        a,f=rng.choice([0,1,3,10],size=(2,n))
        ix=rng.integers(n,size=(80,n))
        calls=np.zeros_like(ix,bool)
        starts=(0,104,296)
        for s in starts:
            calls[:,s+2:s+4]=True
        table=rng.normal(size=(n,n,4))
        table[:,:,3]=rng.random((n,n))
        z=solve(a,f,np.zeros(n),np.zeros(n),table,ix,calls,50,4)
        for t,ids in enumerate(ix):
            g=(f[ids]==0).astype(int)-(a[ids]==0)
            r=a[ids]-f[ids]
            edges=[(s+i,s+j) for s in starts for i in (0,1) for j in (2,3)]
            def optimal(pool):
                top=0
                for size in range(1,4):
                    for sel in itertools.combinations(pool,size):
                        if len({v for edge in sel for v in edge})!=size*2:
                            continue
                        if any(sum(i<=s+3 for i,j in sel)>k+1 for k,s in enumerate(starts)):
                            continue
                        if sum(r[i]-r[j] for i,j in sel)>=0:
                            top=max(top,sum(g[i]-g[j] for i,j in sel))
                return top
            cg=optimal(edges)
            for k in (0,1,2,3,4,9):
                passed=[]
                proposals=[]
                actual=[]
                for lim,s in enumerate(starts,1):
                    valid=[]
                    for i,j in edges:
                        if i//4!=s//4:
                            continue
                        margin,rank,risk,prob=table[ids[i],ids[j]]
                        u=rank if k>=5 else margin
                        if not (True,risk>=0,prob<=.2,True,prob<=.125+.2*np.clip(u,0,1))[k%5]:
                            continue
                        passed.append((i,j))
                        score=u-.5*prob if k==3 else u
                        if score>0:
                            valid.append((score,i,j))
                    queue=[]
                    for score,i,j in sorted(valid,reverse=True):
                        if len(queue)<lim and not any(l==i or h==j for l,h in queue):
                            queue.append((i,j))
                    proposals.extend(queue)
                    actual.extend(queue[:lim-len(actual)])
                out=z[t,k]
                self.assertEqual(tuple(out[15:18]),(cg,optimal(passed),optimal(proposals)))
                self.assertEqual(out[9],len(actual))
                self.assertEqual(out[13],sum(g[i]-g[j] for i,j in actual))
                self.assertEqual(out[10],sum(g[i]>g[j] for i,j in actual))
