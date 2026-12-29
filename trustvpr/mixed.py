"""EXP-08. Mixed streams with no state boundaries visible to the routing policy."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from . import fusion as fu
from .fusion import tr, r, est, og, MODELS, B, l2_normalize, top_k_scores

OUT = Path("results/mixed")
STATES = ("normal","variable","stop","jump","shuffle","resume","reverse")
L = 30
REPS = 48
POLICIES = ("ABC","history","three")


def streams(n):
    rng = np.random.default_rng(808+n)
    routes = []
    for _ in range(REPS):
        steps = rng.permutation(np.repeat([1,2,3],10))
        start = rng.integers(n-(L-1)-steps.sum())
        normal = start+np.arange(L)
        variable = normal[-1]+steps.cumsum()
        stop = np.repeat(variable[-1],L)
        valid = np.arange(n-L+1)
        jump = rng.choice(valid[abs(valid-stop[-1])>20])+np.arange(L)
        disorder = rng.choice(n,L,replace=False)
        resume = rng.integers(1,n-L+1)+np.arange(L)
        reverse = resume[-1]-1-np.arange(L)
        routes.append(np.concatenate([normal,variable,stop,jump,disorder,resume,reverse]))
    return np.stack(routes)


def select(rho,threshold):
    # 2 = ABC, 1 = AB, 0 = F0. As in EXP-07 the current transition only affects later decisions.
    votes = fu.recent_votes(rho,threshold)
    history = np.where(votes>=.5,2,1)
    three = np.where(votes<=.2,0,history)
    # No F0 until there have been five completed transitions.
    three[...,:6] = history[...,:6]
    return dict(ABC=np.full_like(history,2),history=history,three=three)


def setup(nl,params):
    choice = {(a,t,m):"ABC" for a in og.ARCH for t in est.TARGETS for m in MODELS}
    models = tr.fit(nl,params,choice)
    frozen = json.loads((fu.OUT/"calibration.json").read_bytes())
    val = tr.features(nl,r.nordland.NL_EXPERIMENTS,r.nordland.ROUTE_SPLITS["validation"])
    old = {(v["architecture"],v["target"],v["model"]):v for v in
           json.loads((est.OUT/"selected.json").read_bytes())}
    align = {}
    for a,t,m in choice:
        key = "_".join((a,t,m))
        abc = fu.predict(models,(a,t,m,"ABC"),np.vstack([val[e,a][1]["ABC"] for e in r.nordland.NL_EXPERIMENTS]))
        # Reuse the original validation score distribution via its nine frozen deciles.
        original = params[a,t,m,"F0"]["prior"]
        assert old[a,t,m]["param"]==params[a,t,m,"F0"]["param"]
        p0 = -np.array([original[str(b)] for b in B])
        pc = np.percentile(abc,[100-b for b in B])
        slope = float(pc.std()/p0.std())
        align[key] = dict(slope=slope,bias=float(pc.mean()-slope*p0.mean()))
    frozen["F0_to_ABC"] = align
    frozen["seed"] = 808
    frozen["replays"] = REPS
    frozen["states"] = STATES
    frozen["length_per_state"] = L
    (OUT/"calibration.json").write_text(json.dumps(frozen,indent=2)+"\n",encoding="utf8")
    return models,frozen


def replay(cache,pairs,part,models,cal,params,old):
    for (e,a),route in r.routes(cache,pairs,part).items():
        idx = streams(len(route.ids))
        ref,q = (cache["salad" if a=="shared" else "dinov2"][k].select(part) for k in pairs[e])
        end = r.DIM if a=="shared" else None
        v = l2_normalize(q.vectors[:,:end])
        ix,_ = top_k_scores(r.cosine_scores(q.vectors[:,:end],ref.vectors[:,:end]),10)
        ids = np.array([f.number for f in ref.frames])[ix]
        np.testing.assert_array_equal(ids[:,0],route.first)
        extra = [tr.histories(route.x[p],ids[p]) for p in idx]
        matrices = {c:np.column_stack([route.x[idx.ravel()]]+[np.vstack([z[k] for z in extra]) for k in c])
                    for c in ("AB","ABC")}
        cfg = cal["reliability"][a]
        rho = np.stack([fu.reliability(v[p],cfg) for p in idx])
        gates = select(rho,cfg["threshold"])
        pack = dict(ids=route.ids,first=route.first,full=route.full,idx=idx,rho=rho,**gates)
        for t in est.TARGETS:
            for m in MODELS:
                frozen = old[e,a,t,m]
                for k,u in (("query_frame",route.ids),("first_frame",route.first),("full_frame",route.full)):
                    np.testing.assert_array_equal([int(o[k]) for o in frozen],u)
                key = "_".join((a,t,m))
                scale = cal["F0_to_ABC"][key]
                base = scale["slope"]*np.array([float(o["F0"]) for o in frozen])[idx]+scale["bias"]
                ab,abc = [fu.predict(models,(a,t,m,c),matrices[c]).reshape(idx.shape) for c in ("AB","ABC")]
                mapped = cal["align"][key]
                ab = mapped["slope"]*ab+mapped["bias"]
                prior = {int(k):v for k,v in params[a,t,m,"ABC"]["prior"].items()}
                for name,gate in gates.items():
                    score = np.choose(gate,[base,ab,abc])
                    mask = fu.calls(score,prior,False)
                    for j,b in enumerate(B):
                        np.testing.assert_array_equal(np.unpackbits(mask[0,j],count=idx.shape[1]),
                                                      r.allocate(score[0],b,prior))
                    pack["_".join((t,m,name))] = mask
        np.savez_compressed(OUT/(e+"_"+a+".npz"),**pack)
        print(e,a,flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    params = {(v["architecture"],v["target"],v["model"],v["config"]):v
              for v in json.loads((tr.PREV/"calibration.json").read_bytes())}
    old = defaultdict(list)
    for v in og.read(tr.PREV/"scores.csv"):
        old[v["experiment"],v["architecture"],v["target"],v["model"]].append(v)
    nl = r.banks(r.nordland,r.nordland.NL_EXPERIMENTS)
    models,cal = setup(nl,params)
    replay(nl,r.nordland.NL_EXPERIMENTS,r.nordland.ROUTE_SPLITS["test"],models,cal,params,old)
    gp = r.gardens_point.GP_EXPERIMENTS
    replay(r.banks(r.gardens_point,gp),gp,slice(None),models,cal,params,old)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
