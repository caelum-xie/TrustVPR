import json
import unittest
from unittest.mock import patch

import numpy as np
import torch

from trustvpr import adaptive, confidence
from trustvpr.gain_routing import PriorityBudget, allocate, predict, BUDGETS


class PriorityTests(unittest.TestCase):
    def setUp(self):
        self.model = dict(features=confidence.FEATURES, center=[0]*7, scale=[1]*7,
                          coef=[[-1]+[0]*6,[0]*7,[1]+[0]*6], intercept=[0]*3,
                          policy="gain", classes=[-1,0,1], prior={b:b/50-1 for b in BUDGETS})

    def test_serialized_stream_matches_replay(self):
        x = np.random.default_rng(21).normal(size=(200,7))
        scores = predict(self.model,x)
        for b in BUDGETS:
            c = PriorityBudget(json.loads(json.dumps(self.model)),len(x),b)
            seq = [c.step(c.score(f)) for f in x]
            np.testing.assert_array_equal(seq,allocate(scores,b,self.model["prior"]))
            self.assertEqual(sum(seq),2*b)

    def test_larger_benefit_first(self):
        for high in (True,False):
            c = PriorityBudget(self.model,2,50)
            self.assertEqual(c.step(.4 if high else -.4),high)
            self.assertEqual(c.step(0.),not high)

    def test_online_infer_skips_unselected_salad(self):
        engine = adaptive.OnlineRetrieval.__new__(adaptive.OnlineRetrieval)
        engine.device, engine.first_stage = "cpu", "dinov2"
        banks = {k: adaptive.ReferenceBank(np.arange(12),torch.eye(12)) for k in ("dinov2","salad")}
        controller = PriorityBudget(self.model,2,50)
        with patch.object(adaptive,"decode_image",return_value=None), patch.object(
                engine,"scores",side_effect=[torch.arange(12.),-torch.arange(12.),torch.arange(12.)]) as scores:
            one,two = [engine.infer(b"",banks,"learned_priority",controller=controller) for _ in range(2)]
            self.assertEqual((one[:2],two[:2]),((11,0),(11,None)))
            self.assertEqual(scores.call_count,3)
