import unittest
import numpy as np
from trustvpr.spatial_gain import B,sp,replay,targets
from trustvpr.spatial_gain_report import decisions,measures


class SpatialGainTests(unittest.TestCase):
    def test_labels(self):
        y = targets(np.array([0,3,6,21,22]),np.array([21,2,5,6,25]))
        np.testing.assert_array_equal(y["gain"],[-1,1,0,0,0])
        np.testing.assert_array_equal(y["risk"],[-10,1,2,7,0])

    def test_prefix_and_quota(self):
        x = np.random.default_rng(13).uniform(-1,2,200)
        z = dict(gain=x,ids=np.arange(len(x)))
        cuts = {"gain":-np.arange(.9,0,-.1)}
        rank = np.interp(x,-cuts["gain"][::-1],sp.RANK,left=0,right=1)
        for b in B:
            for policy in ("online","matched"):
                s = policy,"gain",b
                calls = [v[0] for v in replay(z,cuts,s)]
                np.testing.assert_array_equal(calls,decisions(rank[None,:],b,policy=="matched")[0])
                if policy=="matched":
                    self.assertEqual(sum(calls),2*b)
                else:
                    prefix = {k:v[:73] for k,v in z.items()}
                    self.assertEqual(calls[:73],[v[0] for v in replay(prefix,cuts,s)])

    def test_gain_identity(self):
        first = np.array([[4,3,2,30]])
        full = np.array([[0,4,8,0]])
        mask = np.array([[True,True,True,False]])
        v = measures(first,full,mask,75)
        self.assertEqual(v["r1"][0],25+v["fixed_pct"][0]-v["spoiled_pct"][0])
        self.assertEqual(v["gap_pp"][0],25)
        self.assertEqual(v["bias_pp"][0],0)
