"""EXP-03. Estimate the expected drop in frame-error loss using frozen retrieval features."""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import confidence, nordland, gardens_point, oracle_gap as og
from .benchmark import DEEP_BASELINES, write_table
from .cached_sequences import load_sequences, Sequence
from .gain_routing import predict, allocate
from .retrieval import cosine_scores
from .shared_backbone import DIM

OUT = Path("results/risk")
GATES = ("margin", "gain", "risk")
METRICS = ("r1_pct", "mean_risk", "severe_pct")
B = og.BUDGETS


def loss(d):
    return np.array([0, 1, 3, 10])[np.searchsorted([2, 5, 20], np.abs(d))]


@dataclass
class Route:
    ids: np.ndarray
    x: np.ndarray
    first: np.ndarray
    full: np.ndarray

    def costs(self):
        return loss(self.first-self.ids), loss(self.full-self.ids)


def banks(dataset, pairs):
    result = {}
    for name in ("dinov2", "salad"):
        backend = DEEP_BASELINES[name]
        encoder = backend.SequenceFeatures(backend.DEFAULT_CACHE, "cpu", 32)
        result[name], _ = load_sequences(dataset, tuple(pairs), pairs, encoder)
    return result


def routes(cache, pairs, part):
    result = {}
    for scene, labels in pairs.items():
        a, q = (cache["salad"][k].select(part) for k in labels)
        dr, dq = (cache["dinov2"][k].select(part) for k in labels)
        assert a.frames == dr.frames and q.frames == dq.frames
        ids = np.array([f.number for f in q.frames])
        refs = np.array([f.number for f in a.frames])
        full = refs[cosine_scores(q.vectors, a.vectors).argmax(1)]
        for arch in og.ARCH:
            ref, query = (dr, dq) if arch == "separate" else (
                Sequence(a.frames, a.vectors[:, :DIM]), Sequence(q.frames, q.vectors[:, :DIM]))
            x, _, top, _ = confidence.retrieval_features(ref, query, 2)
            result[scene, arch] = Route(ids, x, top[:, 0], full)
    return result


def fit(train, val, arch, trials):
    x = np.vstack([r.x for r in train])
    y = np.concatenate([a-b for a,b in (r.costs() for r in train)])
    scaler = StandardScaler().fit(x)
    candidates = []
    for c in confidence.CANDIDATE_C:
        clf = LogisticRegression(C=c, max_iter=2000).fit(scaler.transform(x), y)
        assert len(clf.classes_) > 2
        m = dict(policy="risk", C=c, features=list(confidence.FEATURES),
                 center=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                 classes=clf.classes_.tolist(), coef=clf.coef_.tolist(),
                 intercept=clf.intercept_.tolist())
        scores = [predict(m, r.x) for r in val]
        for r, score in zip(val, scores):
            np.testing.assert_allclose(score, clf.predict_proba(scaler.transform(r.x)) @ clf.classes_, atol=1e-10)
        m["prior"] = {b:float(np.percentile(-np.concatenate(scores), b)) for b in B}
        risks = []
        for b in B:
            costs = [np.where(allocate(p, b, m["prior"]), z, a)
                     for p,(a,z) in zip(scores, (r.costs() for r in val))]
            risks.append(float(np.concatenate(costs).mean()))
        trials.append(dict(architecture=arch, C=c, mean_risk=np.mean(risks),
                           **{f"risk_{b}":v for b,v in zip(B,risks)}))
        candidates.append((sum(risks), m))
    return min(candidates, key=lambda t:t[0])[1]


def evaluate(r, scene, arch, model, gain, calibration, idx, decisions):
    first, full = r.costs()
    assert len(r.ids) == og.SIZES[scene]
    results = {}
    for gate, priority, prior in [
        ("margin", -r.x[:,1], calibration),
        ("gain", predict(gain,r.x), gain["prior"]),
        ("risk", predict(model,r.x), model["prior"])]:
        calls = og.online(-priority[idx], {int(k):v for k,v in prior.items()})
        for j,b in enumerate(B):
            mask = calls[0,j]
            np.testing.assert_array_equal(mask, allocate(priority,b,prior))
            pred = np.where(mask,r.full,r.first)
            for i, f in enumerate(r.ids):
                decisions.append(dict(experiment=scene, architecture=arch, gate=gate, budget_pct=b,
                    query_frame=f, first_frame=r.first[i], full_frame=r.full[i], priority=priority[i],
                    called=int(mask[i]), predicted_frame=pred[i], error_frames=abs(pred[i]-f),
                    risk=full[i] if mask[i] else first[i]))
        costs = np.where(calls, full[idx][:,None,:], first[idx][:,None,:])
        results[gate] = np.stack([(costs==0).sum(2), costs.sum(2), (costs==10).sum(2)],axis=2)
    return results


def interval(row, values):
    for j,k in enumerate(METRICS):
        row[k] = values[0,j]
        row[k+"_lo95"], row[k+"_hi95"] = np.percentile(values[1:,j], [2.5,97.5])


def summarize(data):
    rows, contrasts = [], []
    for name, scenes in og.GROUPS.items():
        n = sum(og.SIZES[e] for e in scenes)
        for arch in og.ARCH:
            counts = {g:sum(data[e,arch][g] for e in scenes) for g in GATES}
            for j,b in enumerate(B):
                common = dict(experiment=name, architecture=arch, budget_pct=b, queries=n, calls=n*b//100)
                values = {g:counts[g][:,j]*np.array([100,1,100])/n for g in GATES}
                for g in GATES:
                    row = dict(common, gate=g, hits=counts[g][0,j,0], severe_count=counts[g][0,j,2])
                    interval(row, values[g])
                    rows.append(row)
                for base in GATES[:2]:
                    row = dict(common, baseline=base)
                    interval(row,values["risk"]-values[base])
                    row["point_success"] = int(row["r1_pct"] >= -1 and row["mean_risk"] < 0 and row["severe_pct"] < 0)
                    row["interval_success"] = int(row["r1_pct_lo95"] >= -1 and row["mean_risk_hi95"] < 0 and row["severe_pct_hi95"] < 0)
                    contrasts.append(row)
    write_table(OUT/"summary.csv",rows)
    write_table(OUT/"risk_minus_baseline.csv",contrasts)


def main():
    if not __debug__:
        raise RuntimeError("Run without -O for route audits")
    OUT.mkdir(exist_ok=True, parents=True)
    nl = banks(nordland,nordland.NL_EXPERIMENTS)
    train, val = [routes(nl,nordland.NL_EXPERIMENTS,nordland.ROUTE_SPLITS[k]) for k in ("train","validation")]
    trials, models = [], {}
    for arch in og.ARCH:
        models[arch] = fit(*[[part[e,arch] for e in nordland.NL_EXPERIMENTS] for part in (train,val)], arch, trials)
    write_table(OUT/"validation.csv",trials)
    (OUT/"models.json").write_text(json.dumps(models,indent=2)+"\n",encoding="utf8")
    test = routes(nl,nordland.NL_EXPERIMENTS,nordland.ROUTE_SPLITS["test"])
    gp = gardens_point.GP_EXPERIMENTS
    test.update(routes(banks(gardens_point,gp),gp,slice(None)))
    gain = {a:json.loads(Path("results",folder,"models.json").read_bytes())["gain"]
            for a,folder in zip(og.ARCH, ("gain_routing","shared_backbone"))}
    cal = json.loads((og.SRC/"calibration.json").read_bytes())
    rng = np.random.default_rng(og.SEED)
    data, decisions, audit = {}, [], []
    source = og.read(Path("results/ranking/per_query.csv"))
    for scenes in og.SCOPES.values():
        idx = og.samples(og.SIZES[scenes[0]],rng)
        for e in scenes:
            for a in og.ARCH:
                r = test[e,a]
                live = [x for x in source if x["experiment"]==e and x["architecture"]==a]
                assert r.ids.tolist() == [int(x["query_frame"]) for x in live]
                diffs = {k+"_changed":int(np.sum(v != [int(x[k]) for x in live]))
                         for k,v in (("first_frame",r.first),("full_frame",r.full))}
                audit.append(dict(experiment=e,architecture=a,**diffs))
                data[e,a] = evaluate(r,e,a,models[a],gain[a],cal[a],idx,decisions)
    write_table(OUT/"audit.csv",audit)
    write_table(OUT/"per_query.csv",decisions)
    summarize(data)
    print(len(decisions), "online decisions")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
