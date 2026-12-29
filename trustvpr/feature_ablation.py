"""EXP-05: causal retrieval-feature ablations using EXP-04 hyperparameters."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import estimators as est, oracle_gap as og, risk as r
from .retrieval import top_k_scores

OUT = Path("results/features")
MODELS = ("logistic","boosting","mlp")
CONFIGS = ("F0","A","B","C","AB","AC","BC","ABC")


def augment(x, candidates):
    """Inputs contain only first-stage statistics and ordered reference IDs."""
    n = len(x)
    quantiles = np.full_like(x, .5, dtype=float)
    temporal = np.zeros((n,4))
    top = candidates[:,0]
    for i in range(1,n):
        past = x[max(0,i-64):i]
        quantiles[i] = ((past<x[i]).sum(0)+.5*(past==x[i]).sum(0))/len(past)
        h = top[max(0,i-5):i]
        temporal[i] = (np.log1p(abs(top[i]-h[-1])),np.log1p(abs(top[i]-np.median(h))),
                       np.isin(candidates[i],candidates[i-1]).mean(),
                       (np.abs(candidates[i]-h[-1])<=2).mean())
    ordered = np.sort(candidates,axis=1)
    distance = np.abs(candidates-top[:,None])
    spatial = np.column_stack((np.log1p(distance[:,1]),np.log1p(np.median(distance,axis=1)),
                               np.log1p(np.ptp(ordered,axis=1)),np.log1p(candidates.std(1)),
                               (np.diff(ordered,axis=1)>2).sum(1)))
    return dict(A=quantiles,B=spatial,C=temporal)


def features(cache,pairs,part):
    routes = r.routes(cache,pairs,part)
    result = {}
    for (e,a),route in routes.items():
        bank = cache["salad" if a=="shared" else "dinov2"]
        ref,q = (bank[k].select(part) for k in pairs[e])
        end = r.DIM if a=="shared" else None
        sim = r.cosine_scores(q.vectors[:,:end],ref.vectors[:,:end])
        ix,_ = top_k_scores(sim,10)
        ids = np.array([f.number for f in ref.frames])[ix]
        np.testing.assert_array_equal(ids[:,0],route.first)
        extra = augment(route.x,ids)
        result[e,a] = (route,{c:np.column_stack([route.x]+[v for k,v in extra.items() if k in c])
                              for c in CONFIGS})
    return result


def frozen(a,t):
    if t=="risk":
        return json.loads((r.OUT/"models.json").read_bytes())[a]
    folder = "gain_routing" if a=="separate" else "shared_backbone"
    return json.loads(Path("results",folder,"models.json").read_bytes())["gain"]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    nl = r.banks(r.nordland,r.nordland.NL_EXPERIMENTS)
    pairs = r.nordland.NL_EXPERIMENTS
    train,val = [features(nl,pairs,r.nordland.ROUTE_SPLITS[s]) for s in ("train","validation")]
    params = {(p["architecture"],p["target"],p["model"]):p for p in json.loads((est.OUT/"selected.json").read_bytes())}
    records, models = [], {}
    for a in og.ARCH:
        for t in est.TARGETS:
            y = np.concatenate([est.label(train[e,a][0],t) for e in pairs])
            for c in CONFIGS:
                x = np.vstack([train[e,a][1][c] for e in pairs])
                scale = StandardScaler().fit(x)
                for m in MODELS:
                    p = params[a,t,m]
                    if c=="F0" and m=="logistic":
                        old = frozen(a,t)
                        scores = [r.predict(old,val[e,a][0].x) for e in pairs]
                        prior = old["prior"]
                    else:
                        model = est.build(m,p["param"],scale.transform(x),y,None)
                        models[a,t,c,m] = (scale,model)
                        scores = [est.score(m,model,scale.transform(val[e,a][1][c])) for e in pairs]
                        prior = p["prior"]
                    total,cal = est.validate(scores,[val[e,a][0] for e in pairs],t)
                    if c=="F0":
                        cal = {int(k):v for k,v in prior.items()}
                        total = sum(int(est.label(val[e,a][0],t) @ r.allocate(s,b,cal))
                                    for e,s in zip(pairs,scores) for b in og.BUDGETS)
                    records.append(dict(architecture=a,target=t,config=c,model=m,dim=x.shape[1],
                                        param=p["param"],validation_total=int(total),prior=cal))
            print("fit",a,t,flush=True)
    (OUT/"calibration.json").write_text(json.dumps(records,indent=2)+"\n",encoding="utf8")
    test = features(nl,pairs,r.nordland.ROUTE_SPLITS["test"])
    gp = r.gardens_point.GP_EXPERIMENTS
    test.update(features(r.banks(r.gardens_point,gp),gp,slice(None)))
    previous = defaultdict(list)
    for v in og.read(est.OUT/"evaluated_scores.csv"):
        previous[v["experiment"],v["architecture"],v["target"]].append(v)
    rows = []
    for (e,a),(route,matrices) in test.items():
        for t in est.TARGETS:
            old = previous[e,a,t]
            for k,v in (("query_frame",route.ids),("first_frame",route.first),("full_frame",route.full)):
                np.testing.assert_array_equal([int(row[k]) for row in old],v)
            for m in MODELS:
                scores = {"F0":np.array([float(row[m]) for row in old])}
                for c in CONFIGS[1:]:
                    scale,model = models[a,t,c,m]
                    scores[c] = est.score(m,model,scale.transform(matrices[c]))
                for i,f in enumerate(route.ids):
                    rows.append(dict(experiment=e,architecture=a,target=t,model=m,query_frame=f,
                                     first_frame=route.first[i],full_frame=route.full[i],
                                     **{c:v[i] for c,v in scores.items()}))
    est.write_table(OUT/"scores.csv",rows)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
