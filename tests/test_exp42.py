import unittest
import numpy as np
from trustvpr.exp42 import choose,features,fit,FAMILIES,FOLD,SCENES,METHODS
from trustvpr.exp39 import search


class FusionTests(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(set(FOLD),set(SCENES))
        self.assertEqual(sum(map(len,FAMILIES.values())),len(SCENES))

    def test_no_tail(self):
        c=np.linspace(.85,.75,10)
        f=np.array([24,4,5,2,3]+[1]*5)
        m=f+3
        k,j,*_=search(c,zip(f,m),"balanced5")
        self.assertEqual(k,5)
        for method in METHODS:
            def compute():
                return choose(method,c[:k],f[:k],m[:k],np.ones(6),j)[0]
            u=compute()
            f[5:]=500
            m[5:]=512
            self.assertEqual(u,compute())

    def test_gate_and_finite_features(self):
        c=np.ones(3)
        f=np.array([10,12,0])
        m=np.array([15,12,0])
        self.assertTrue(np.isfinite(features(c,f,m)).all())
        for method in METHODS:
            self.assertEqual(choose(method,c,f,m,np.array([0,1,0,0,0,0]),0)[0],0)
        f[1]=13
        m[1]=13
        self.assertEqual(choose("fixed8",c,f,m,None,0)[0],1)

    def test_dynamic_monotone(self):
        def weight(n):
            return choose("dynamic",np.ones(2),np.array([n,1]),np.array([50,2]),None,0)[1]
        self.assertTrue(4<weight(40)<weight(10)<10)

    def test_learning_ignores_unseen_labels(self):
        a=dict(k=np.array([2,2]),c=np.array([[.7,.6,.55],[.8,.75,.6]]),risk=np.array([[0,1,1],[1,0,0]]),
               f=np.array([[22,5,6],[10,23,3]]),m=np.array([[25,10,9],[15,25,5]]))
        ref=fit({"source":a})
        a["risk"][:,2]=1-a["risk"][:,2]
        self.assertEqual(ref,fit({"source":a}))
