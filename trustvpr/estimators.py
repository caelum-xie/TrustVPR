"""EXP-04: fit six priority functions on the same seven frozen retrieval statistics."""
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import risk as r, ranking as rank
from .oracle_gap import ARCH, BUDGETS, SEED, online
from .benchmark import write_table

OUT = Path("results/estimators")
GRIDS = dict(logistic=r.confidence.CANDIDATE_C, ridge=(0.01,1,10,100,1000),
             forest=(2,5,10,25,50), boosting=(3,5,9,15,31),
             pairwise=(0.0001,0.001,0.01,0.1,1), mlp=(0.001,0.01,0.1,1,10))
TARGETS = ("gain","risk")


def label(route, target):
    a,b = route.costs()
    return (b==0).astype(int)-(a==0).astype(int) if target=="gain" else a-b


def pairs(parts):
    """Sample same-route unequal-label pairs, mirrored with utility-gap weights."""
    rng = np.random.default_rng(SEED)
    xs, ws = [], []
    for x,y in parts:
        i,j = np.where(y[:,None] > y[None,:])
        take = rng.choice(len(i), min(12000,len(i)), replace=False)
        i,j = i[take],j[take]
        xs.append(x[i]-x[j])
        ws.append(y[i]-y[j])
    x,w = np.vstack(xs),np.concatenate(ws)
    return np.vstack([x,-x]),np.repeat([1,0],len(w)),np.tile(w/w.mean(),2)


def build(key,p,x,y,pair):
    if key=="pairwise":
        u,v,w = pair
        return LogisticRegression(C=p,fit_intercept=False,max_iter=2000).fit(u,v,sample_weight=w)
    if key=="logistic":
        model = LogisticRegression(C=p,max_iter=2000)
    elif key=="ridge":
        model = Ridge(alpha=p)
    elif key=="forest":
        model = RandomForestRegressor(n_estimators=150,min_samples_leaf=p,random_state=SEED,n_jobs=1)
    elif key=="boosting":
        model = HistGradientBoostingRegressor(max_leaf_nodes=p,max_iter=100,learning_rate=.05,
                                              early_stopping=False,random_state=SEED)
    elif key=="mlp":
        model = MLPRegressor(hidden_layer_sizes=(16,8),alpha=p,max_iter=800,
                             learning_rate_init=.003,random_state=SEED)
    else:
        raise ValueError(key)
    return model.fit(x,y)


def score(key,model,x):
    if key=="pairwise":
        return model.decision_function(x)
    if key=="logistic":
        return model.predict_proba(x) @ model.classes_
    return model.predict(x)


def validate(scores, routes, target):
    prior = {b:float(np.percentile(-np.concatenate(scores),b)) for b in BUDGETS}
    gains = []
    for s,route in zip(scores,routes,strict=True):
        calls = online(-s[None,:],prior)[0]
        gains.append(calls @ label(route,target))
    return sum(gains).sum().item(), prior


def fit(train,val,arch,target,trials,params):
    sc = StandardScaler().fit(np.vstack([t.x for t in train]))
    parts = [(sc.transform(t.x),label(t,target)) for t in train]
    x,y = np.vstack([u for u,v in parts]),np.concatenate([v for u,v in parts])
    pair = pairs(parts)
    selected = {}
    for key,grid in GRIDS.items():
        candidates = []
        for p in grid:
            m = build(key,p,x,y,pair)
            scores = [score(key,m,sc.transform(t.x)) for t in val]
            total,prior = validate(scores,val,target)
            row = dict(architecture=arch,target=target,model=key,param=p,
                       validation_total=total,selected=0)
            trials.append(row)
            candidates.append((total,m,prior,row))
        total,m,prior,row = max(candidates,key=lambda t:t[0])
        row["selected"] = 1
        params.append(dict(**row,prior=prior,
            train_rho=float(np.mean([rank.correlation(score(key,m,u)[None,:],v[None,:])[0] for u,v in parts])),
            validation_rho=float(np.mean([rank.correlation(score(key,m,sc.transform(t.x))[None,:],
                                       label(t,target)[None,:])[0] for t in val]))))
        selected[key] = m
    return sc,selected


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    nl = r.banks(r.nordland,r.nordland.NL_EXPERIMENTS)
    train,val = [r.routes(nl,r.nordland.NL_EXPERIMENTS,r.nordland.ROUTE_SPLITS[k]) for k in ("train","validation")]
    trials,params,models = [],[],{}
    for a in ARCH:
        for t in TARGETS:
            models[a,t] = fit(*[[part[e,a] for e in r.nordland.NL_EXPERIMENTS] for part in (train,val)],
                              a,t,trials,params)
            print("Selected",a,t,flush=True)
    write_table(OUT/"validation.csv",trials)
    (OUT/"selected.json").write_text(json.dumps(params,indent=2)+"\n",encoding="utf8")
    test = r.routes(nl,r.nordland.NL_EXPERIMENTS,r.nordland.ROUTE_SPLITS["test"])
    gp = r.gardens_point.GP_EXPERIMENTS
    test.update(r.routes(r.banks(r.gardens_point,gp),gp,slice(None)))
    rows = []
    for (e,a),route in test.items():
        for t in TARGETS:
            sc,chosen = models[a,t]
            scores = {k:score(k,m,sc.transform(route.x)) for k,m in chosen.items()}
            for i,f in enumerate(route.ids):
                rows.append(dict(experiment=e,architecture=a,target=t,query_frame=f,
                                 first_frame=route.first[i],full_frame=route.full[i],
                                 **{k:v[i] for k,v in scores.items()}))
    write_table(OUT/"scores.csv",rows)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
