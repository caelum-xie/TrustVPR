import unittest
import numpy as np
from trustvpr.mixed import streams, select, OUT, og, POLICIES, MODELS, B
from trustvpr.mixed_report import delay


class MixedTests(unittest.TestCase):
    def test_stream_layout(self):
        for n in (200,340):
            idx = streams(n)
            self.assertEqual(idx.shape,(48,210))
            self.assertTrue(np.all((idx>=0)&(idx<n)))
            self.assertTrue(np.all(abs(idx[:,90]-idx[:,89])>20))
            self.assertTrue(np.all(np.diff(idx[:,59:90],axis=1)==0))
            self.assertTrue(np.all(np.diff(idx[:,179:],axis=1)==-1))

    def test_prefix_no_current_vote(self):
        rho = np.random.default_rng(42).random((3,210))
        rho[:,0] = 0
        for j in (5,6,30,89,123,154,198):
            changed = rho.copy()
            changed[:,j:] = 0.1
            for policy in POLICIES:
                np.testing.assert_array_equal(select(changed,.5)[policy][:,:j+1],
                                              select(rho,.5)[policy][:,:j+1])

    def test_delay_censoring(self):
        data = np.array([[1,1,1,0,0],[1,0,1,1,1],[1,0,1,1,0]],dtype=bool)
        np.testing.assert_array_equal(delay(data),[0,2,5])

    @unittest.skipUnless((OUT / "NL1_separate.npz").is_file(), "Requires local mixed/NL1_separate.npz")
    def test_quota(self):
        for a in og.ARCH:
            for scene in og.SIZES:
                with np.load(OUT/(scene+"_"+a+".npz")) as pack:
                    for m in MODELS:
                        for t in ("gain","risk"):
                            for p in POLICIES:
                                mask = np.unpackbits(pack[f"{t}_{m}_{p}"],axis=-1,count=210)
                                self.assertTrue(np.all(mask.sum(2)==210*np.array(B)//100))
