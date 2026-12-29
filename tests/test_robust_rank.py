import unittest
import numpy as np
from trustvpr.robust_rank import sample_pairs,cg,paired_masks,B
from trustvpr.robust_replay import blocks


class RobustTests(unittest.TestCase):
    def test_pairs(self):
        rng = np.random.default_rng(1515)
        x = rng.normal(size=(2040,7))
        y = rng.integers(-1,2,len(x))
        i,j = sample_pairs(x,y,"within")
        np.testing.assert_array_equal(x[i]-x[j],cg.pair_examples(x,y)[0][:len(i)])
        for sampler in ("balanced","cross","hard"):
            i,j = sample_pairs(x,y,sampler)
            np.testing.assert_array_equal(np.bincount(i//340),np.repeat(4096,6))
            self.assertTrue(np.all(y[i]>y[j]))
            self.assertTrue(np.all((i//340)%2==(j//340)%2))
            self.assertTrue(np.all((i//680!=j//680)==(sampler=="cross")))

    def test_independent_quota_and_blocks(self):
        rng = np.random.default_rng(15)
        for k in (5,10,20):
            indices = blocks(111,k,rng)
            np.testing.assert_array_equal(indices[0],np.arange(111))
            self.assertTrue((indices<111).all())
            self.assertEqual(indices.shape,(2001,111))
        for b in B:
            _,matched = paired_masks(rng.random((20,111)),b)
            self.assertTrue((matched.sum(1)==111*b//100).all())
