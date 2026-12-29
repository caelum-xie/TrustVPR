import unittest
from trustvpr.exp32_model import np,pd,outputs,logits,softmax,population,pools


class TestConditional(unittest.TestCase):
    def test_split(self):
        for d in ("Corridor","GP","Oxford"):
            self.assertNotIn(d,pools(d))
        self.assertNotIn("Tokyo",pools("NL"))
        self.assertNotIn("KITTI",pools("NL"))

    def test_selection(self):
        df=pd.DataFrame(dict(start=[0,0,0,4],domain="A",window=4,budget=50,
            tree=[.9,.5,.3,.1],short=[False,True,True,True],safe=[True,False,True,False]))
        v=population(df,"tree")
        self.assertEqual(list(v["top1"].index),[1,3])
        self.assertEqual(list(v["pipeline"].index),[2])

    def test_order(self):
        s=np.linspace(-1,1,501)
        g=np.array([-1.2,0,1.01])
        val=softmax(logits(s,[2,.02,2],g),axis=1)@g
        self.assertTrue((np.diff(val)>0).all())
        self.assertAlmostEqual(val[255],0)

    def test_fallback(self):
        raw=np.array([[.1,.8,.1],[.1,.7,.2]])
        score=np.array([-.2,.3])
        cfg={x:[[1,0],[1,0],[1,1]] for x in ["all","top1","screened","pipeline"]}
        cfg.update(restricted=[1,0,1],gain=[-1,0,1],reliability=[dict(trust=b) for b in [False,True,True,True]])
        out=list(outputs(raw,score,cfg))
        np.testing.assert_allclose(out[-1][0][0],raw[0])
        self.assertEqual(out[-1][1][0],score[0])
        self.assertEqual(out[-1][1][1],out[4][1][1])
