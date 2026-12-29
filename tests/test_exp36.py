import unittest
import pandas as pd
import numpy as np
from trustvpr.exp36_report import routes,measures,pool


class TestRerank(unittest.TestCase):
    def test_negative_realization(self):
        q=pd.DataFrame(dict(risk=[0,1,3,1],base_risk=[1,0,3,0],hit=[1,0,0,0],
          net=[1,-1,0,-1],corrected=[1,0,0,0],harmed=[0,1,0,1],changed=[1,1,0,1],reachable=[1,0,0,0]))
        for c in "decode encode search global query_local match extra_geometry select local total".split():
            q[c+"_ms"]=2.
        x=measures(q,np.array([[0,1,2,3],[1,1,3,3]]))
        v=pool([x],[1])
        self.assertEqual(v["realized_pct"][0],-100)
        self.assertEqual(v["gross_capture_pct"][0],100)
        self.assertTrue(np.isnan(v["realized_pct"][1]))

    def test_frozen_candidates(self):
        c=pd.DataFrame(dict(scene="a",i=0,rank=range(1,11),query_file="q",ref_index=range(10),
            ref_file=list("abcdefghij"),risk=[1]*5+[0]*5,positive=[False]*5+[True]*5))
        live=pd.DataFrame([dict(i=0,query_file="q",global_ms=5,live_top1=0)])
        d=c[["scene","i","rank"]].copy()
        for name in ("matches","sift_inliers","inliers"):
            d[name]=[6,8,2,8,1,9,1,1,1,1]
            d[name+"_chosen"]=0
            d.loc[9,name+"_chosen"]=5
            d[name+"_select_ms"]=.1
        d["sift_matches"]=12
        for field in ("sf","sp","sift","glue","geometry"):d[field+"_ms"]=1.
        q,_=routes("a",c,d,live)
        self.assertEqual(q[q.k==5].net.sum(),0)
        self.assertEqual(q[q.k==10].net.sum(),3)
        self.assertAlmostEqual(q[(q.k==10)&(q.method=="SP_LG_RANSAC")].total_ms.iat[0],26.1)

    def test_matching_if_installed(self):
        try:
            from trustvpr.exp36_local import geometric,select
        except ImportError:
            self.skipTest("Optional OpenCV unavailable")
        self.assertEqual(select([5,8,8]),1)
        self.assertEqual(select([6,8]),0)
        x=np.random.default_rng(36).uniform(0,200,(24,2)).astype(np.float32)
        self.assertEqual(geometric(x,x+7),24)
        self.assertEqual(geometric(x[:7],x[:7]),0)
