import unittest
import json
from pathlib import Path
import torch
import numpy as np
from trustvpr import deploy_gpu as gpu
from trustvpr import robust_rank as rr


class TestDeployment(unittest.TestCase):
    def test_lookup(self):
        torch.manual_seed(17)
        x = torch.rand(40,256)
        y = torch.rand(111,256)
        a = gpu.lookup(x,y)
        p,f = rr.d.lookup(x,y,torch.arange(111))
        np.testing.assert_array_equal(a[:,0],p.numpy())
        np.testing.assert_allclose(a[:,1:],f.numpy())

    def test_policies(self):
        rng = np.random.default_rng(17)
        trained = dict(center=[0.]*7,scale=[1.]*7,
                       models={"g":dict(w=[[1.]*7],bias=[.1])})
        features = torch.tensor(rng.normal(size=(397,7)))
        scores = rr.scores(features,trained)
        cuts = {"g":list(np.arange(-4.,5.))}
        rank = rr.order(scores,cuts,"g")
        for b in gpu.B:
            c = gpu.Controller(trained,"g",-np.array(cuts["g"])[::-1],b,len(rank))
            pairs = np.array([c.step(f) for f in features.numpy()])
            np.testing.assert_allclose(pairs[:,0],scores["g"])
            np.testing.assert_array_equal(pairs[:,1],rr.paired_masks(rank[None],b)[1][0])
            self.assertEqual(c.left,0)
