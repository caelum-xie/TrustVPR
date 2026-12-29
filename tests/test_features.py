import unittest
import json
import numpy as np
from trustvpr.feature_ablation import augment, CONFIGS, OUT, og


class FeatureTests(unittest.TestCase):
    def test_prefix(self):
        rng = np.random.default_rng(44)
        x = rng.normal(size=(89,7))
        candidates = rng.integers(0,500,(89,10))
        whole = augment(x,candidates)
        for end in (1,8,64,70):
            prefix = augment(x[:end],candidates[:end])
            for k,v in prefix.items():
                np.testing.assert_array_equal(v,whole[k][:end])
        tail = augment(x[-65:],candidates[-65:])
        for k in whole:
            np.testing.assert_allclose(whole[k][-1],tail[k][-1])

    def test_reset_and_reference_translation(self):
        x = np.ones((6,7))
        ids = np.arange(60).reshape(6,10)
        data = augment(x,ids)
        self.assertTrue((data["A"]==.5).all())
        self.assertTrue((data["C"][0]==0).all())
        shifted = augment(x,ids+500)
        for k in data:
            np.testing.assert_allclose(data[k],shifted[k])

    @unittest.skipUnless((OUT / "calibration.json").is_file(), "Requires local features/calibration.json")
    def test_validation_choice(self):
        params = json.loads((OUT/"calibration.json").read_bytes())
        self.assertEqual(len(params),96)
        for choice in og.read(OUT/"validation_choice.csv"):
            matches = [p for p in params if all(p[k]==choice[k] for k in ("architecture","target","model"))]
            self.assertEqual([p["config"] for p in matches],list(CONFIGS))
            self.assertEqual(max(matches,key=lambda p:p["validation_total"])["config"],choice["config"])

    @unittest.skipUnless((OUT / "online_counts.csv").is_file(), "Requires local features/online_counts.csv")
    def test_consistent_decisions(self):
        def key(r):
            return tuple(r[k] for k in ("experiment","architecture","target","model","config","budget_pct"))
        counts = {key(r):r for r in og.read(OUT/"online_counts.csv")}
        scores = og.read(OUT/"summary.csv")
        self.assertEqual(len(scores),6048)
        for s in scores:
            r = counts[key(s)]
            for k,v,w in (("hits","r1_pct",100),("severe","severe_pct",100),("risk","mean_risk",1)):
                self.assertAlmostEqual(int(r[k])*w/int(r["queries"]),float(s[v]))
            self.assertLessEqual(int(r["selected_common"]),int(r["common"]))
