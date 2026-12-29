import unittest
import numpy as np
from trustvpr.exp27 import rates,metrics,ALL,MET
from trustvpr.exp27_model import shared_fit,adaptive_cost,side,scores,METHODS


class TestAsymmetry(unittest.TestCase):
    def test_heads_and_cost(self):
        x = np.arange(29,dtype=float)[None,:]
        np.testing.assert_array_equal(side(x,0),side(x,1))
        np.testing.assert_array_equal(side(x,2),side(x,3))
        self.assertEqual(side(x,2)[0,0],7)
        prob = np.array([[0.,0,0,0],[.5,0,.5,0]])
        self.assertTrue(np.all(adaptive_cost(prob,.1)>adaptive_cost(prob,.9)))
        self.assertGreater(adaptive_cost(prob,.5)[1],adaptive_cost(prob,.5)[0])

    def test_shared_and_veto(self):
        rng = np.random.default_rng(27)
        x = rng.normal(size=(120,29))
        y = rng.normal(size=(120,6))
        coef = shared_fit(x,y,np.ones(len(x)))
        self.assertEqual(np.linalg.matrix_rank(coef),4)
        fit = dict(risk=[-1]+[0]*29,heads=[[0]*9]*4,multi=coef,
                   positive=[[0]*30]*3,cost=[[0]*30]*3)
        for name in METHODS:
            self.assertTrue(np.isneginf(scores(x,fit,name)[name]).all())
        fit["risk"][0] = 1
        for name,values in scores(x,fit).items():
            np.testing.assert_allclose(values,scores(x,fit,name)[name])

    def test_pooled_events(self):
        v = np.zeros((len(ALL),18,2))
        v[1,2:5,0] = [4,2,1]
        v[2,2:5,0] = [10,2,6]
        _,d,_ = list(metrics(v,90))[2]
        self.assertEqual(d[MET.index("extra_correct"),0],5)
        self.assertEqual(d[MET.index("add_vs_cost"),0],35)
        self.assertEqual(d[MET.index("harm_vs_cost"),0],-30)
        self.assertTrue(np.isnan(rates(v[2])[:,1]).all())
