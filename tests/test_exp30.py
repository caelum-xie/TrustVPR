import unittest
from itertools import combinations
from functools import lru_cache
import numpy as np
from scipy.stats import binom
from trustvpr.exp30 import solve,DLL


@unittest.skipUnless(DLL.exists(),"Build EXP-30 Stop.csproj before integration tests")
class TestStopping(unittest.TestCase):
    def setUp(self):
        n=300
        self.n=n
        rng=np.random.default_rng(30)
        self.a,self.f=rng.choice([0,1,3,10],(2,n))
        self.table=rng.normal(0,.1,(n,n,4))
        self.table[:,:,2]=1
        self.ix=np.arange(n)[None,:]
        self.calls=self.ix%2==0

    def replay(self):
        return solve(self.a,self.f,np.zeros(self.n),np.zeros(self.n),self.table,
                     self.ix,self.calls,50,16)

    def test_oracle(self):
        z,df=self.replay()
        for k,g in df.groupby("k"):
            edges=list(g.itertuples())
            for col,positive in [(9,False),(10,True)]:
                best=0
                for length in range(1,4):
                    for plan in combinations(edges,length):
                        if any(i>=e.limit or (positive and e.score<=0) for i,e in enumerate(plan)):
                            continue
                        if sum(e.saved for e in plan)>=0:
                            best=max(best,sum(e.gain for e in plan))
                self.assertEqual(best,z[0,k,col])

    def test_no_lookahead(self):
        _,a=self.replay()
        self.a[:]=0
        self.f[:]=10
        self.table[160:]*=-1
        _,b=self.replay()
        cols=["k","lo","used","add","drop","score","cutoff","take"]
        self.assertTrue(a.loc[a.lo<160,cols].equals(b.loc[b.lo<160,cols]))

    def test_cost_and_bellman(self):
        _,df=self.replay()
        for k in [2,3,6,7]:
            prior=[0.]*10+[.05,.15]
            for row in df[df.k==k].itertuples():
                if row.used<row.limit:
                    @lru_cache(None)
                    def value(t,used):
                        if t>=self.n:return 0.
                        wait=value(t+16,used)
                        if used>=int(np.ceil(3*min(t+16,self.n)/self.n)):return wait
                        return np.maximum(wait,np.array(prior)+value(t+16,used+1)).mean()
                    if k%4==3:
                        ref=value(row.hi,row.used)-value(row.hi,row.used+1)
                    else:
                        x=np.unique(prior)
                        ref=sum((b-a)*binom.sf(2-row.used,(self.n-row.hi+15)//16,
                                np.mean(np.array(prior)>=b)) for a,b in zip(x,x[1:]))
                    self.assertAlmostEqual(row.cutoff,ref,places=10,msg=str((k,row,prior)))
                prior.append(max(row.score,0))
