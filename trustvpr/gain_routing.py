"""Rank SALAD calls by predicted correction minus corruption under exact online quotas."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from . import confidence, nordland
from .benchmark import DEEP_BASELINES, write_table
from .budget_pareto import read
from .cached_sequences import load_sequences
from .online_budget import BUDGETS, MarginBudget, OUT as PREVIOUS, thresholds, WINDOW
from .online_budget_report import SCOPES, SIZES
from .retrieval import cosine_scores
from .gain_report import report

OUT = Path("results/gain_routing")
LEARNED = ("error", "gain")


@dataclass
class Stream:
    frames: np.ndarray
    features: np.ndarray
    first: np.ndarray
    second: np.ndarray
    margins: np.ndarray

    @property
    def change(self):
        return self.second - self.first


def training_data():
    banks = {}
    for model in ("dinov2", "salad"):
        backend = DEEP_BASELINES[model]
        enc = backend.SequenceFeatures(backend.DEFAULT_CACHE, "cpu", 32)
        banks[model], _ = load_sequences(nordland, ("NL1",), nordland.NL_EXPERIMENTS, enc)
    def split(name):
        part = nordland.ROUTE_SPLITS[name]
        streams = []
        for ref, query in nordland.NL_EXPERIMENTS.values():
            dr, dq = (banks["dinov2"][k].select(part) for k in (ref, query))
            sr, sq = (banks["salad"][k].select(part) for k in (ref, query))
            assert dr.frames == sr.frames and dq.frames == sq.frames
            features, first, _, _ = confidence.retrieval_features(dr, dq, 2)
            frames = np.array([f.number for f in dq.frames])
            ids = np.array([f.number for f in sr.frames])
            second = abs(ids[cosine_scores(sq.vectors, sr.vectors).argmax(axis=1)] - frames) <= 2
            streams.append(Stream(frames, features, first.astype(int), second.astype(int), features[:,1]))
        return streams
    return split("train"), split("validation")


def held_out():
    cached = read(Path("results/confidence/dinov2/per_query.csv"))
    recorded = {(r["experiment"], int(r["query_frame"]), r["policy"]): r
                for r in read(PREVIOUS/"per_query.csv")
                if r["policy"].startswith("always") or (r["policy"] == "online" and r["budget_pct"] == "10")}
    streams = {}
    for name, n in SIZES.items():
        rows = sorted((r for r in cached if r["experiment"] == name), key=lambda r:int(r["query_frame"]))
        frames = np.array([int(r["query_frame"]) for r in rows])
        assert len(set(frames)) == n == len(rows)
        x = np.array([[float(r[k]) for k in confidence.FEATURES] for r in rows])
        first, second, margins = [], [], []
        for i, row in zip(frames, rows, strict=True):
            a = recorded[name, i, "always_dinov2"]
            assert a["predicted_frame"] == row["top1_frame"]
            first.append(int(a["correct"]))
            second.append(int(recorded[name, i, "always_salad"]["correct"]))
            margins.append(float(recorded[name, i, "online"]["margin"]))
        streams[name] = Stream(frames, x, np.array(first), np.array(second), np.array(margins))
    return streams


def predict(model, features):
    """Input is one DINOv2 feature row or a matrix. No SALAD features are required."""
    z = (np.asarray(features)-model["center"])/model["scale"]
    logits = z @ np.asarray(model["coef"]).T + model["intercept"]
    if model["policy"] == "error":
        logits = np.concatenate((np.zeros_like(logits), logits), axis=-1)
    return softmax(logits, axis=-1) @ np.asarray(model["classes"])


def allocate(priority, b, prior):
    # MarginBudget selects low values, so negate the priority and its calibration.
    controller = MarginBudget(len(priority), b, {int(k): v for k, v in prior.items()})
    calls = np.array([controller.step(-float(s)) for s in priority])
    assert calls.sum() == len(priority)*b//100
    return calls


class PriorityBudget:
    """OnlineRetrieval controller. Higher priority spends the remaining quota first."""
    def __init__(self, model, length, b):
        if tuple(model["features"]) != confidence.FEATURES:
            raise ValueError("Retrieval feature order mismatch")
        self.model = model
        self.budget = MarginBudget(length, b, {int(k):v for k,v in model["prior"].items()})

    def score(self, features):
        return float(predict(self.model, features))

    def step(self, score):
        return self.budget.step(-score)


def fit(train, val, output=OUT, policies=LEARNED):
    x = np.vstack([s.features for s in train])
    scale = StandardScaler().fit(x)
    chosen, trials = {}, []
    for policy in policies:
        y = np.concatenate([s.change if policy == "gain" else 1-s.first for s in train])
        best = -1
        for c in confidence.CANDIDATE_C:
            clf = LogisticRegression(C=c, max_iter=2000).fit(scale.transform(x), y)
            model = dict(policy=policy, C=c, features=list(confidence.FEATURES),
                         center=scale.mean_.tolist(), scale=scale.scale_.tolist(),
                         classes=clf.classes_.tolist(), coef=clf.coef_.tolist(), intercept=clf.intercept_.tolist())
            scores = [predict(model, s.features) for s in val]
            np.testing.assert_allclose(np.concatenate(scores),
                clf.predict_proba(scale.transform(np.vstack([s.features for s in val]))) @ clf.classes_, atol=1e-10)
            prior = {b:float(np.percentile(-np.concatenate(scores), b)) for b in BUDGETS}
            model["prior"] = prior
            counts = [sum(int(s.first.sum()+s.change @ allocate(p, b, prior))
                          for s,p in zip(val,scores,strict=True)) for b in BUDGETS]
            total = sum(len(s.frames) for s in val)
            trials.append(dict(policy=policy, C=c, mean_recall=np.mean(counts)/total,
                               **{f"recall_{b}":v/total for b,v in zip(BUDGETS,counts,strict=True)}))
            if sum(counts) > best:
                best, chosen[policy] = sum(counts), model
    write_table(output/"validation.csv", trials)
    (output/"models.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    return chosen


def evaluate(streams, models):
    previous = {(r["experiment"],int(r["query_frame"]),int(r["budget_pct"])):int(r["salad_called"])
                for r in read(PREVIOUS/"per_query.csv") if r["policy"]=="online"}
    routes, decisions = {}, []
    for name,s in streams.items():
        priorities = {"margin": -s.margins, **{p:predict(models[p], s.features) for p in LEARNED}}
        for b in BUDGETS:
            calls = {p:allocate(scores,b,thresholds() if p=="margin" else models[p]["prior"])
                     for p,scores in priorities.items()}
            np.testing.assert_array_equal(calls["margin"], [previous[name,i,b] for i in s.frames])
            routes[name,b] = calls
            for j,frame in enumerate(s.frames):
                decisions.append(dict(experiment=name,query_frame=frame,budget_pct=b,
                    dino_hit=s.first[j],salad_hit=s.second[j],salad_gain=s.change[j],
                    margin=s.margins[j],error_probability=priorities["error"][j],
                    expected_gain=priorities["gain"][j],
                    **{f"{p}_call":int(c[j]) for p,c in calls.items()},
                    **{f"{p}_hit":s.first[j]+s.change[j]*c[j] for p,c in calls.items()}))
    write_table(OUT/"per_query.csv",decisions)
    rows = []
    for name,names in {**SCOPES, **{k:[k] for k in streams}}.items():
        first = np.concatenate([streams[k].first for k in names])
        change = np.concatenate([streams[k].change for k in names])
        n = len(first)
        for b in BUDGETS:
            calls = {p:np.concatenate([routes[k,b][p] for k in names]) for p in ("margin", *LEARNED)}
            hit = {p:first+change*c for p,c in calls.items()}
            expected = np.mean(first+change*(b/100))
            row = dict(experiment=name,budget_pct=b,queries=n,calls=int(calls["gain"].sum()),
                       actual_rate=calls["gain"].mean(),dino_recall=first.mean(),salad_recall=(first+change).mean(),
                       random_expected_recall=expected)
            for p,c in calls.items():
                assert c.sum()*100 == b*n
                row.update({p+"_recall":hit[p].mean(),p+"_corrections":int(((change==1)&c).sum()),
                            p+"_regressions":int(((change==-1)&c).sum()),p+"_net":int(change@c)})
            for p in ("margin","error"):
                row["gain_minus_"+p+"_pp"] = 100*np.mean(hit["gain"]-hit[p])
            row["gain_minus_random_pp"] = 100*(hit["gain"].mean()-expected)
            rows.append(row)
    write_table(OUT/"comparison.csv", rows)
    return rows


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    train,val = training_data()
    models = fit(train,val)
    streams = held_out()
    labels = []
    for label,group in [("train",train),("validation",val),*((k,[s]) for k,s in streams.items())]:
        y = np.concatenate([s.change for s in group])
        labels.append(dict(split=label,queries=len(y),corrected=int(sum(y==1)),unchanged=int(sum(y==0)),
                           regressed=int(sum(y==-1))))
    write_table(OUT/"outcomes.csv",labels)
    rows = evaluate(streams,models)
    report(OUT, rows)
    for r in rows[:18]:
        print(r["experiment"][:2],r["budget_pct"],*[round(100*r[k],2) for k in
              ("random_expected_recall","margin_recall","error_recall","gain_recall")],
              round(r["gain_minus_margin_pp"],2),r["gain_corrections"],r["gain_regressions"])


if __name__ == "__main__":
    main()
