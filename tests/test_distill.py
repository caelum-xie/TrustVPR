import unittest
import numpy as np
import torch
from trustvpr.distill import HEAD,GATE,thresholds,choose,lookup,project,B
from trustvpr.distill_report import accuracy


class DistillTests(unittest.TestCase):
    def test_buffer(self):
        self.assertEqual(GATE.start-HEAD.stop,25)

    def test_validation_budget_and_prefix(self):
        scores = np.random.default_rng(0).normal(size=(680,2))
        cuts = thresholds(scores)
        routes = np.stack([choose(scores,cuts[str(b)]) for b in B])
        self.assertTrue((np.diff(routes,axis=0)>=0).all())
        self.assertTrue((abs((routes==2).mean(1)-np.array(B)/100)<.006).all())
        # Changing future confidence cannot alter an already taken exit.
        s = scores.copy()
        s[:,1] = 100
        np.testing.assert_array_equal(choose(s,cuts["50"])==0,routes[4]==0)

    def test_projection(self):
        x = torch.randn(20,768)
        head = dict(center=x.mean(0),weight=torch.randn(256,768))
        z = project(x,head)
        torch.testing.assert_close(z.norm(dim=1),torch.ones(20))
        p,f = lookup(z,z,torch.arange(20))
        torch.testing.assert_close(p,torch.arange(20))
        self.assertEqual(f.shape,(20,7))

    def test_metrics(self):
        a = accuracy([dict(error=e,exit=k) for e,k in zip([2,5,20,21],["8","8","10","full"])])
        self.assertEqual(a["r1"].mean(),25)
        self.assertEqual(a["risk"].mean(),3.5)
        self.assertEqual(a["severe"].mean(),25)
        self.assertEqual(a["early_pct"].mean(),75)
