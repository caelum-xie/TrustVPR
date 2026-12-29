import unittest
from trustvpr.exp33_drift import rolling,reference,mix,np


class TestDrift(unittest.TestCase):
    def test_history_only(self):
        rng=np.random.default_rng(33)
        x=rng.normal(size=(80,7))
        r=reference([x[:30],x[30:]],16)
        ids=np.repeat([0,1],40)
        v=rolling(x,ids,r)
        y=x.copy()
        y[30:40]*=50
        z=rolling(y,ids,r)
        np.testing.assert_allclose(v[:30],z[:30])
        np.testing.assert_allclose(v[40:],z[40:])
        np.testing.assert_allclose(v[40:],rolling(x[40:],ids[40:],r))

    def test_cutoff_and_mixing(self):
        raw=np.tile([.2,.6,.2],(5,1))
        s=np.array([-.2]*4+[.1])
        cfg=dict(gain=[-1,0,1],pipeline=[[1,0],[1,0],[1,1]],
                 reliability=[dict(trust=i==0) for i in range(4)])
        dx=np.array([.1,1,1.2,.3,.1])
        dp=np.array([.1,.2,.1,2,.1])
        vals=list(mix(raw,s,cfg,dx,dp))
        np.testing.assert_array_equal(vals[2][2],[1,1,0,0,0])
        np.testing.assert_allclose(vals[3][2],[1,.5,.3,0,0])
        for p,u,alpha in vals:
            np.testing.assert_allclose(p.sum(1),1)
            np.testing.assert_array_equal(u[alpha==0],s[alpha==0])

    def test_rolling_reference(self):
        x=np.arange(42).reshape(14,3)
        cfg=reference([x],8)
        out=rolling(x,np.zeros(14),cfg)
        for i in range(14):
            block=x[max(0,i-7):i+1]
            z=np.clip((block-cfg["center"])/cfg["scale"],-4,4)
            mean=np.r_[z.mean(0),(z**2).mean(0)]
            self.assertAlmostEqual(out[i],np.sqrt(((mean-cfg["base"])**2).mean())/cfg["cuts"][len(z)-1])
