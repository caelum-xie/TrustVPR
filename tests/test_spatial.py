import unittest
import numpy as np
import torch
from trustvpr.spatial import pool,route,B,MODES,PROBES,settings
from trustvpr.spatial_report import replay
from trustvpr.horizon import control


class SpatialTests(unittest.TestCase):
    def test_pooling(self):
        x = torch.rand(3,10,7)
        att = torch.zeros(7,requires_grad=True)
        v = pool(x,"attention",att)
        torch.testing.assert_close(v,x.mean(1))
        v.sum().backward()
        self.assertGreater(float(att.grad.norm()),0)
        torch.testing.assert_close(pool(x,"gem")**3,(x**3).mean(1))

    def setUp(self):
        rng = np.random.default_rng(1214)
        ids = np.arange(60)
        z = dict(ids=ids,full=ids)
        cuts = {}
        for m in MODES:
            for k in ("8","10"):
                z[m+k] = ids+int(k)
                z[m+k+"_score"] = rng.uniform(-.1,1.1,len(ids))
            for layout,probes in PROBES.items():
                cuts[m+layout] = {k:list(np.arange(.1,1,.1)) for k in probes}
        self.z,self.cuts = z,cuts

    def test_exp09_agreement(self):
        c = self.cuts["clssingle"]["10"]
        u = -self.z["cls10_score"]
        mask = control(u[None,:],dict(zip(B,c)))["dual"][0]
        for b,expected in zip(B,mask):
            r = route(self.z,self.cuts,("cls","single","online",b))
            np.testing.assert_array_equal([v[1]=="full" for v in r],expected)

    def test_bootstrap_and_causality(self):
        ids = self.z["ids"]
        records = dict(replay(self.z,self.cuts,np.stack([ids,ids[::-1]])))
        self.assertEqual(len(records),109)
        small = {k:v[:35] for k,v in self.z.items()}
        for s in settings():
            history = list(route(self.z,self.cuts,s))
            self.assertEqual(history[:35],list(route(small,self.cuts,s)))
            v = records[s]
            self.assertAlmostEqual(v["full_pct"][0]+v["exit8"][0]+v["exit10"][0],100)
            if s[1]=="single":
                self.assertEqual(v["exit8"][0],0)
            self.assertAlmostEqual(v["full_pct"][0],100*np.mean([r[1]=="full" for r in history]))
