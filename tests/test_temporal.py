import unittest
import numpy as np
from trustvpr.temporal import schedules, histories, reset_calls, OUT, og, B
from trustvpr.temporal_report import cluster, aggregate, weights


class TemporalTests(unittest.TestCase):
    def test_schedules(self):
        for n in (340,200):
            paths = schedules(n)
            for name,idx in paths.items():
                self.assertTrue(((idx>=0)&(idx<n)).all())
                self.assertEqual(idx.shape[1]%10,0)
                if name in ("jumps","reverse","shuffle"):
                    for p in idx:
                        np.testing.assert_array_equal(np.sort(p),np.arange(n))
                if name in ("variable","drop","stride"):
                    self.assertTrue((np.diff(idx,axis=1)>0).all())
            self.assertTrue((np.diff(paths["jumps"].reshape(-1,20),axis=1)==1).all())

    def test_reset(self):
        x = np.arange(70*7).reshape(70,7)
        ids = np.arange(700).reshape(70,10)
        result = histories(x,ids,True)
        self.assertTrue((result["C"][::20]==0).all())
        self.assertTrue((result["A"][::20]==.5).all())
        for b in B:
            self.assertEqual(sum(reset_calls(x[:,0],{k:k*.01 for k in B},b)),70*b//100)

    @unittest.skipUnless((OUT / "NL1_shared.npz").is_file(), "Requires local temporal/NL1_shared.npz")
    def test_original_frame_clusters(self):
        pack = dict(np.load(OUT/"NL1_shared.npz"))
        for cond in schedules(340):
            parts = cluster(pack,cond,"gain","boosting","ABC")
            values = aggregate([parts],weights(340))
            np.testing.assert_allclose(values[0,:9],parts[2].mean(0),atol=1e-10)
            idx = pack[cond]
            mask = np.unpackbits(pack["gain_boosting_ABC_"+cond],axis=2,count=idx.shape[1])
            self.assertTrue((mask.sum(2)==idx.shape[1]*np.array(B)//100).all())

    @unittest.skipUnless((OUT / "NL1_shared.npz").is_file(), "Requires local temporal/NL1_shared.npz")
    def test_unaffected_static_scores(self):
        for e in og.SIZES:
            pack = dict(np.load(OUT/(e+"_shared.npz")))
            np.testing.assert_array_equal(pack["gain_boosting_F0_natural"],
                                          pack["gain_boosting_F0_reset_features"])
