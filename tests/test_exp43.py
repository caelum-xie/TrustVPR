import unittest
import numpy as np
from trustvpr.exp43_spatial import distribution,residual,repetition
from trustvpr.exp43 import train,decide


class SpatialTests(unittest.TestCase):
    def test_distribution(self):
        x=np.array([(i,j) for i in range(10,100,25) for j in range(10,100,25)],np.float32)
        a,e=distribution(x,(100,100))
        self.assertAlmostEqual(a,.5625)
        self.assertAlmostEqual(e,1.)
        self.assertEqual(distribution(x[:0],(100,100)),(0,0))

    def test_epipolar(self):
        F=np.array([[0,0,0],[0,0,-1],[0,1,0]])
        pts=np.array([[10,20,30,20],[20,30,50,30]])
        self.assertEqual(residual(F,pts),(0,0))
        pts[:,3]+=2
        self.assertAlmostEqual(residual(F,pts)[1],np.sqrt(2))

    def test_repetition(self):
        img=np.tile(np.random.default_rng(43).integers(0,255,(60,60),dtype=np.uint8),(1,2))
        pts=np.array([[15,15],[75,15]])
        self.assertEqual(repetition(img,pts),1.)
        self.assertEqual(repetition(img,pts[:1]),0.)
        self.assertEqual(repetition(img*0,pts),0.)

    def test_decision(self):
        a=dict(ids=np.array([0,2]),score=np.array([.2,.1,.3]),x=np.array([[1,1,0,0],[0,0,1,1]]),
               fixed8=2,risk=np.array([0,1,1]))
        self.assertEqual(decide(a,"guard",np.ones(4)),0)
        self.assertEqual(decide(a,"spatial",np.zeros(4)),2)
        a["score"][2]=.7
        self.assertEqual(decide(a,"spatial",np.ones(4)),2)
        self.assertEqual(train([a],3)["beta"][3],0)
        a["score"][1]=1
        self.assertEqual(decide(a,"spatial",np.zeros(4)),0)
