import unittest
import numpy as np
from trustvpr.exp39 import search
from trustvpr.exp38 import prefix


class SequentialTests(unittest.TestCase):
    def test_fixed_parity(self):
        rng = np.random.default_rng(39)
        for _ in range(100):
            c = np.sort(rng.random(10))[::-1]
            f = rng.integers(0,60,10)
            for policy in ("K10","stop3","stop5"):
                self.assertEqual(prefix(c,f,policy),search(c,iter(f),policy)[:2])

    def test_no_future_match(self):
        c = np.ones(10)
        self.assertEqual(search(c,iter([30,1]),"dynamic")[:2],(2,0))
        self.assertEqual(search(c,iter([30,1,1]),"balanced")[:2],(3,0))
        self.assertEqual(search(c,iter([30,1,1,0,0]),"stop5")[:2],(5,0))
        c[5:] = 0
        self.assertEqual(search(c,iter([5]*5),"balanced")[-1],"low_potential")

    def test_veto(self):
        c = np.ones(10)
        f = [3,9]+[1]*8
        self.assertEqual(search(c,iter(f),"sequential_guard")[1:3],(0,1))
        self.assertEqual(search(c,iter(f),"sequential")[1:3],(1,1))
        self.assertEqual(search(c,zip(f,[20]*10),"sequential_vote")[1:3],(0,1))
        f[1] = 18
        self.assertEqual(search(c,iter(f),"balanced_guard")[1:3],(1,1))

    def test_minimum_five(self):
        c = np.ones(10)
        f = [30,1,1,60,2]
        self.assertEqual(search(c,iter(f),"balanced")[:2],(3,0))
        for rule in ("balanced5","balanced5_guard"):
            self.assertEqual(search(c,iter(f),rule)[:2],(5,3))

    def test_weak_prefix_continues(self):
        for policy in ("sequential","balanced","dynamic"):
            self.assertEqual(search(np.ones(10),iter([0]*9+[22]),policy)[:2],(10,9))
