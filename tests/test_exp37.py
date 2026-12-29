import unittest
import numpy as np
import torch
from trustvpr.exp37_report import select
from trustvpr.exp37_local import solve, subset


class RerankingTests(unittest.TestCase):
    def test_minimum_and_margin(self):
        for joint in (False,True):
            for x,expected in [([0,7],0),([6,8],0),([5,8],1),([5,8,8],1),([9,9],0)]:
                self.assertEqual(select(np.array(x),np.ones(len(x)),joint),expected)

    def test_joint_protects_strong_global_result(self):
        support = np.array([10,14])
        self.assertEqual(select(support,np.array([.9,.8]),False),1)
        self.assertEqual(select(support,np.array([.9,.8]),True),0)
        self.assertEqual(select(support,np.array([.9,.89]),True),1)

    def test_geometry(self):
        xyz = np.random.default_rng(30).uniform(1,3,(40,3))
        xy = xyz[:,:2]/xyz[:,2:]*300
        other = (xyz[:,:2]+[.4,0])/xyz[:,2:]*300
        self.assertEqual(solve(xy,xy+10,"H"),40)
        self.assertEqual(solve(xy,other,"F"),40)
        for kind in ("H","F"):
            self.assertEqual(solve(xy[:7],other[:7],kind),0)

    def test_subset(self):
        p = dict(keypoint_scores=torch.tensor([[.2,.1,.5]]),keypoints=torch.arange(6).reshape(1,3,2),
                 image_size=torch.tensor([[384,256]]))
        self.assertIs(subset(p,3),p)
        q = subset(p,2)
        self.assertEqual(q["keypoints"].tolist(),[[[4,5],[0,1]]])
        self.assertIs(p["image_size"],q["image_size"])
