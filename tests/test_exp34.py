import unittest
from trustvpr.exp34_model import np,advantage,policies,predict


class TestReliability(unittest.TestCase):
    def test_single_step_against_full_rollouts(self):
        rng=np.random.default_rng(340)
        for _ in range(100):
            raw,cal=rng.normal(size=(2,35))
            hits=rng.integers(-2,3,35)
            limit=np.sort(rng.integers(1,4,35))
            pred,valid=advantage(raw,cal,hits,limit)
            def simulate(action):
                used=value=0
                for j in range(35):
                    if action[j]>0 and used<limit[j]:
                        value+=hits[j]
                        used+=1
                return value
            base=simulate(raw)
            for k in range(35):
                alt=raw.copy()
                alt[k]=cal[k]
                self.assertEqual(pred[k],simulate(alt)-base)
                if valid[k]:self.assertNotEqual(raw[k]>0,cal[k]>0)

    def test_opportunity_cost(self):
        u,v=advantage(np.array([-1,1]),np.array([1,1]),np.array([1,2]),np.ones(2,int))
        self.assertEqual(u[0],-1)
        self.assertTrue(v[0])

    def test_lower_bound(self):
        cfg=dict(pipeline=[[1,0]]*3,gain=[-1,0,1],reliability=[dict(trust=True)]*4)
        raw=np.array([[.1,.2,.7],[.1,.2,.7]])
        z=np.zeros(2)
        model=dict(center=[0]*25,scale=[1]*25,loss=[-1]+[0]*25,gain=[1]+[0]*25,
                   boot=[[-.1]+[0]*25]*10)
        def run():
            return list(policies(raw,np.array([-.1,.1]),cfg,z,z,model,np.array([8,16]),200,50,8))
        a=run()
        np.testing.assert_array_equal(a[2][2],[0,0])
        np.testing.assert_array_equal(a[3][2],[1,0])
        np.testing.assert_array_equal(a[4][2],[0,0])
        model["boot"]=[[.5]+[0]*25]*10
        np.testing.assert_allclose(run()[4][2],[.5,0])
