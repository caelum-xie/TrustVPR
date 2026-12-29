import unittest
import numpy as np
from trustvpr import exp20_model as m
from trustvpr.exp20_eval import measures,block_weights,calibration


class TestDecomposition(unittest.TestCase):
    def test_events(self):
        a,b = np.array([0,1,1,0]),np.array([0,0,3,10])
        np.testing.assert_array_equal(m.events(a,b),[[0,0],[1,0],[0,0],[0,1]])
        z = measures(np.ones((1,4))/4,np.array([[0,0,0,1]],bool),a,b)
        np.testing.assert_allclose(z[0,:,0],[25,3,25,100,25])

    def test_probabilities(self):
        p = m.probabilities(np.array([[20,20],[-10,2],[0,0]]))
        self.assertTrue(np.all((p>=0)&(p<=1)))
        self.assertTrue(np.all(p.sum(1)<=1+1e-12))

    def test_ece(self):
        w = np.ones((1,4))/4
        p = np.array([0.,0.,.5,.5])
        y = np.array([0,0,0,1])
        np.testing.assert_allclose(calibration(w,p,y)[:,0],[0,.125,.25,.25])

    def test_revisits(self):
        w = block_weights(np.array([0,2,4,100,102]))
        np.testing.assert_allclose(w[:,:3].sum(1),.6)
        np.testing.assert_allclose(w[:,3:].sum(1),.4)

    def test_masses(self):
        w = m.mass(np.array([1,1,1,2]))
        self.assertAlmostEqual(w[:3].sum(),w[3])
        u = m.balance(w,np.array([0,1,1,1]))
        self.assertAlmostEqual(u[0],u[1:].sum())
