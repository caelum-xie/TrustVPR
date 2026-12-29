import unittest
import numpy as np
from trustvpr.horizon import B, control
from trustvpr.horizon_report import metrics
from trustvpr.early_exit import calibrate, choose


class StreamingTests(unittest.TestCase):
    def test_prefix_and_caps(self):
        s = np.random.default_rng(9).normal(size=(4,137))
        prior = {k:k/50-1 for k in B}
        a = control(s,prior)
        for k,v in control(s[:,:79],prior).items():
            np.testing.assert_array_equal(v,a[k][:,:,:79])
        cap = np.array(B)[None,:,None]*np.arange(1,138)/100
        self.assertTrue((a["bucket"].cumsum(-1)<=cap+1e-8).all())
        self.assertFalse(metrics(a["strict"],s,s)["violation_pct"].any())

    def test_constant_burst(self):
        z = np.ones((1,9,25),bool)
        x = np.zeros((1,25))
        a = metrics(z,x,x)
        for k,v in dict(streak=25,episodes=1,censored=1,bad_windows=6).items():
            self.assertTrue((a[k]==v).all())

    def test_earliest_and_monotonic(self):
        s = np.random.default_rng(10).uniform(size=(200,6))
        cfg = calibrate(s)
        paths = np.stack([choose(s,t) for t in cfg.values()])
        self.assertTrue((np.diff(paths,axis=0)>=0).all())
        np.testing.assert_array_equal(choose(np.eye(6),[.5]*5),np.arange(6))
