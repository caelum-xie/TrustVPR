import unittest
import numpy as np
from trustvpr.week4_analysis import classify, shap_values, MODEL
from trustvpr.gain_routing import predict


class Week4Tests(unittest.TestCase):
    def test_mutually_exclusive_outcomes(self):
        for first in (False, True):
            for full in (False, True):
                for call in (False, True):
                    tag=classify(first, full, call)
                    self.assertEqual(tag in ("both","harm","missed"), not (full if call else first))
                    self.assertEqual(tag=="harm", first and not full and call)
                    self.assertEqual(tag=="missed", not first and full and not call)

    def test_additivity_and_reference(self):
        x=np.array([MODEL["center"],np.asarray(MODEL["center"])+MODEL["scale"]])
        base,score,phi=shap_values(x)
        np.testing.assert_allclose(base+phi.sum(axis=1),predict(MODEL,x))
        np.testing.assert_allclose(phi[0],0.,atol=1e-12)
