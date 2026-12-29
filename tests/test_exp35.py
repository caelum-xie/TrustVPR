import unittest
import numpy as np
from trustvpr.exp35 import rank
from trustvpr.exp35_report import summarize,random_tail


class TestCandidateCeiling(unittest.TestCase):
    def test_cosine_ties(self):
        a=np.eye(10,8448)
        a[3]=a[1]
        sim,order=rank(a,a[[3,8]])
        self.assertEqual(order[0,:2].tolist(),[1,3])
        self.assertEqual(order[1,0],8)
        self.assertTrue(np.allclose(sim[0,order[0,:2]],1))

    def test_denominators(self):
        c=np.array([[1]*4+[2]*5+[3],[1]*4+[2]*5+[3],[4]*10])
        row,_=summarize("test",c,np.full(3,4),np.zeros((3,2)))
        self.assertEqual(row["gain10_pp"],50)
        self.assertEqual(row["oracle10"],75)
        self.assertEqual(row["extra_6_10_pp"],25)
        self.assertAlmostEqual(row["capture10"],200/3)
        self.assertEqual(row["capture10_valid"],1)
        self.assertEqual(row["r10_valid"],2)

    def test_no_misses(self):
        row,_=summarize("perfect",np.ones((4,10)),np.ones(4),np.zeros((4,2)))
        self.assertTrue(np.isnan(row["capture5"]))
        self.assertEqual(row["capture5_valid"],0)
        self.assertEqual(row["gain5_pp"],0)

    def test_random_tail(self):
        self.assertAlmostEqual(random_tail(35,np.ones(1),10)[0],9/34)
        self.assertEqual(random_tail(10,np.array([2]),10)[0],1)
