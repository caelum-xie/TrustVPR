import unittest
import numpy as np

from trustvpr.fusion import reliability, recent_votes, fuse, OUT, POLICIES, B, og


class FusionTests(unittest.TestCase):
    def test_prefix_only(self):
        v = np.random.default_rng(123).normal(size=(35,20))
        v /= np.linalg.norm(v,axis=1,keepdims=True)
        cal = dict(slope=4,bias=-1)
        rho = reliability(v,cal)
        self.assertEqual(rho[0],0)
        for j in (1,2,6,10,21):
            np.testing.assert_array_equal(rho[:j],reliability(v[:j],cal))
            np.testing.assert_array_equal(recent_votes(rho,.3)[:j],recent_votes(rho[:j],.3))

    def test_mixing(self):
        rho = np.array([0.,.25,.75,1.])
        out = fuse(np.ones(4),np.zeros(4),rho,.5,dict(slope=2,bias=1))
        np.testing.assert_allclose(out["hard"],[3,3,0,0])
        np.testing.assert_allclose(out["soft"],[3,2.25,.75,0])

    def test_history_reset(self):
        score = np.array([0,.1,.1,.9,0,.9,.1])
        np.testing.assert_allclose(recent_votes(score,.5),[1,1,0,0,1,1,1])

    @unittest.skipUnless((OUT / "NL1_separate.npz").is_file(), "Requires local fusion/NL1_separate.npz")
    def test_replay_quotas(self):
        for a in og.ARCH:
            for e in og.SIZES:
                with np.load(OUT/(e+"_"+a+".npz")) as pack:
                    for k in pack.files:
                        if k.startswith(("gain_","risk_")):
                            cond = k.split("_",2)[2]
                            policy = next(p for p in POLICIES if cond.startswith(p+"_"))
                            n = pack[cond[len(policy)+1:]].shape[1]
                            totals = np.unpackbits(pack[k],axis=2,count=n).sum(2)
                            self.assertTrue((totals==np.array(B)*n//100).all())
