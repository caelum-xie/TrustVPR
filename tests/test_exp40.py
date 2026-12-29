import json
import unittest
import unittest.mock
import numpy as np
import pandas as pd
from trustvpr.exp40 import priors, SCENES, DEV, NEW, STRICT, search, replay


class Exp40(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(set(DEV)|set(NEW),set(SCENES))
        self.assertFalse(set(DEV)&set(NEW))
        self.assertEqual(len(STRICT),5)
        self.assertNotIn("GP2",STRICT)

    @unittest.mock.patch("trustvpr.exp40.PRIOR")
    def test_no_new_priors(self, prior):
        prior.__truediv__.return_value.read_text.return_value = json.dumps(
            {s: {"cuts": {"margin": [0.1]*9}} for s in DEV})
        df = pd.DataFrame([(s,i,j,float(i+j)) for s in SCENES for i in range(5)
                           for j in range(10)],columns=["scene","i","rank","cosine"])
        a = priors(df)
        df.loc[df.scene.isin(NEW),"cosine"] = -5.
        self.assertEqual(a,priors(df))

    def test_prefix_subset(self):
        rng = np.random.default_rng(40)
        for _ in range(200):
            c = np.sort(rng.random(10))[::-1]
            f = rng.integers(0,100,10)
            k,j,*_ = search(c,iter(f),"balanced5")
            limit,u,*_ = search(c,iter(f),"stop5")
            self.assertTrue(5<=k<=limit)
            if limit==5:self.assertEqual(j,u)
            self.assertEqual(search(c,iter(f[:k]),"balanced5")[:2],(k,j))

    def test_skip_and_prefix_cost(self):
        a = {k:np.ones((2,10),int) for k in ["F","matches","risk","match_ms","F_ms","extract_ms","ref_file"]}
        a.update(c=np.tile(np.linspace(1,0,10),(2,1)),query=["a","b"],global_ms=np.ones(2))
        a["F"][:,0] = 50
        z = replay("demo",a,50,[(False,0,0,0),(True,0,0,0)],"balanced5")
        self.assertEqual(z.pairs.tolist(),[0,5])
        self.assertEqual(z.match_ms.tolist(),[0,5])
        self.assertEqual(z.verify_ms.tolist(),[0,5])
        self.assertEqual(z.local_ms.iloc[0],0)
