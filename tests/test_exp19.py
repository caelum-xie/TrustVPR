import unittest
import numpy as np
from trustvpr import exp19 as e


class TestExp19(unittest.TestCase):
    def test_fixed_quota(self):
        for n in e.N.values():
            masks = e.route(np.random.default_rng(n).random(n))
            np.testing.assert_array_equal(masks.sum(1),np.array(e.B)*n//100)

    def test_labels(self):
        a = np.array([0,0,10,3])
        b = np.array([0,1,0,1])
        wrong,gain,multi = e.labels(a,b)
        np.testing.assert_array_equal(wrong,[0,0,1,1])
        np.testing.assert_array_equal(gain,[0,-1,1,0])
        np.testing.assert_array_equal(multi,[0,-11,20,2])

    def test_holdout(self):
        for family in set(e.FAMILY.values()):
            train = {s:None for s in e.N if e.FAMILY[s]!=family and e.FAMILY[s]!="NL"}
            self.assertTrue(train)
            self.assertFalse(any(e.FAMILY[s]==family for s in train))

    def test_resampling(self):
        w = e.weights(293,1)
        np.testing.assert_allclose(w.sum(1),1)
        np.testing.assert_allclose(w[0],1/293)
