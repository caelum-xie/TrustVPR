import unittest
import numpy as np
from trustvpr.independent_report import metrics,paired_masks,B,GATES,decisions


class OxfordTests(unittest.TestCase):
    def test_limits(self):
        err = np.array([[25.,25.01,50.,50.01,200.,200.01]])
        values = metrics(err,err,np.zeros_like(err,bool),0)
        self.assertAlmostEqual(values[0,0],100/6)
        self.assertAlmostEqual(values[1,0],18/6)
        self.assertAlmostEqual(values[2,0],100/6)
        self.assertAlmostEqual(values[4,0],100)

    def test_quotas(self):
        for n in (293,397):
            ranks = np.random.default_rng(16).random((10,n))
            for b in B:
                online,matched = paired_masks(ranks,b)
                np.testing.assert_array_equal(matched,decisions(ranks,b,True))
                self.assertTrue((matched.sum(1)==n*b//100).all())
                np.testing.assert_array_equal(online[:,:103],decisions(ranks[:,:103],b,False))

    def test_frozen(self):
        self.assertEqual(GATES,("confidence","within_gain","within_multi"))
