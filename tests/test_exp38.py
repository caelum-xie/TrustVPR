import unittest
import numpy as np
import pandas as pd
from trustvpr.exp38 import prefix, features, schedule, fit
from trustvpr.exp38_report import pareto


class Exp38Tests(unittest.TestCase):
    def test_prefix_causality(self):
        c = np.ones(10)*.5
        for tail in (0,500):
            f = np.array([20,5,5,4,3]+[tail]*5)
            self.assertEqual(prefix(c,f,"stop5"),(5,0))
            self.assertEqual(prefix(c,f,"stop3"),(3,0))
        f = np.array([10,11,8,7,6,90,0,0,0,0])
        self.assertEqual(prefix(c,f,"stop5"),(10,5))
        self.assertEqual(prefix(c,f,"K5"),(5,0))

    def test_exact_causal_quota(self):
        a = dict(c=np.random.default_rng(2).normal(size=(35,10)),r=np.zeros((35,10)))
        cuts = dict(margin=np.linspace(-1,1,9))
        for b in range(10,100,10):
            path = list(schedule(a,{},cuts,"margin",b))
            self.assertEqual(sum(int(v[0]) for v in path),35*b//100)
            other = a["c"].copy()
            other[15:] *= -1
            again = list(schedule(dict(a,c=other),{},cuts,"margin",b))
            self.assertEqual([v[:3] for v in path[:15]],[v[:3] for v in again[:15]])

    def test_no_held_labels(self):
        rng = np.random.default_rng(33)
        src = dict(x=rng.normal(size=(30,7)),gain=np.tile([-1,0,1],10),reduction=np.tile([-3,0,1],10))
        models,cuts = fit(dict(Tokyo=None,KITTI=src,GP3=src),"Tokyo")
        self.assertEqual(set(models),{"gain","risk"})
        self.assertEqual(len(cuts["gain"]),9)
        self.assertEqual(features(np.ones(10),np.arange(10)).shape,(7,))

    def test_front(self):
        x = pd.DataFrame(dict(total_ms=[1,2,2,3],r1=[1,2,3,2],risk=[4,3,3,2]))
        self.assertEqual(pareto(x,"r1").tolist(),[True,False,True,False])
        self.assertEqual(pareto(x,"risk").tolist(),[True,True,True,True])
