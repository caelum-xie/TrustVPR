"""EXP-06. Stress query order only. Keep reference galleries and all labels fixed."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .feature_ablation import est, og, r, OUT as PREV, MODELS, augment, features, top_k_scores

OUT = Path("results/temporal")
REPEATS = 16
RESET = 20
B = og.BUDGETS


def schedules(n):
    """Zero-based indexes in the original route. All playback lengths divisible by ten."""
    rng = np.random.default_rng(og.SEED+n)
    ids = np.arange(n)
    drop = 10*round(n*.7/10)
    # Each 20-frame section has ten steps of one or three, averaging two.
    variable = (np.arange(n//20)[:,None]*20 + np.array([0,1,2,3,4,5,8,11,14,17])).ravel()
    return dict(natural=ids[None],stride=np.stack([ids[::2],ids[1::2]]),
                drop=np.stack([np.sort(rng.choice(n,drop,replace=False)) for _ in range(REPEATS)]),
                variable=np.stack([variable, n-1-variable[::-1]]),
                stop=np.repeat(ids,np.where(ids%20==9,11,1))[None],
                reverse=ids[None,::-1],
                jumps=np.stack([rng.permutation(ids.reshape(-1,20),axis=0).ravel() for _ in range(REPEATS)]),
                reset_features=ids[None],reset_both=ids[None],
                shuffle=np.stack([rng.permutation(n) for _ in range(REPEATS)]))


def histories(x,ids,reset=False):
    width = RESET if reset else len(x)
    parts = [augment(x[i:i+width],ids[i:i+width]) for i in range(0,len(x),width)]
    return {k:np.vstack([v[k] for v in parts]) for k in "ABC"}


def reset_calls(s,prior,b):
    ctl = og.MarginBudget(len(s),b,prior)
    calls = []
    for i,v in enumerate(s):
        if i and i%RESET==0:
            ctl.history.clear()
            ctl.history.extend(prior[j] for j in B)
        calls.append(ctl.step(-v))
    assert ctl.left==ctl.quota==0
    return calls


def configs(choice):
    return tuple(dict.fromkeys(("F0","AB","ABC",choice,choice.replace("C",""))))


def fit(nl,params,choice):
    train = features(nl,r.nordland.NL_EXPERIMENTS,r.nordland.ROUTE_SPLITS["train"])
    models = {}
    for (a,t,m),best in choice.items():
        y = np.concatenate([est.label(train[e,a][0],t) for e in r.nordland.NL_EXPERIMENTS])
        for c in configs(best):
            if c=="F0":
                continue
            x = np.vstack([train[e,a][1][c] for e in r.nordland.NL_EXPERIMENTS])
            scale = StandardScaler().fit(x)
            model = est.build(m,params[a,t,m,c]["param"],scale.transform(x),y,None)
            models[a,t,m,c] = (scale,model)
    return models


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    params = {(v["architecture"],v["target"],v["model"],v["config"]):v
              for v in json.loads((PREV/"calibration.json").read_bytes())}
    choice = {(v["architecture"],v["target"],v["model"]):v["config"]
              for v in og.read(PREV/"validation_choice.csv")}
    original = defaultdict(list)
    for v in og.read(PREV/"scores.csv"):
        original[v["experiment"],v["architecture"],v["target"],v["model"]].append(v)
    nl = r.banks(r.nordland,r.nordland.NL_EXPERIMENTS)
    models = fit(nl,params,choice)
    gp = r.gardens_point.GP_EXPERIMENTS
    print("Training replay done",flush=True)
    audit = []
    for cache,pairs,part in [(nl,r.nordland.NL_EXPERIMENTS,r.nordland.ROUTE_SPLITS["test"]),
                             (r.banks(r.gardens_point,gp),gp,slice(None))]:
        for (e,a),route in r.routes(cache,pairs,part).items():
            ref,q = (cache["salad" if a=="shared" else "dinov2"][k].select(part) for k in pairs[e])
            end = r.DIM if a=="shared" else None
            ix,_ = top_k_scores(r.cosine_scores(q.vectors[:,:end],ref.vectors[:,:end]),10)
            ids = np.array([v.number for v in ref.frames])[ix]
            np.testing.assert_array_equal(ids[:,0],route.first)
            paths = schedules(len(ids))
            # Build features strictly inside each repetition. Batch score only after reset.
            extras = {}
            for condition,seqs in paths.items():
                if condition=="reset_both":
                    extras[condition] = extras["reset_features"]
                    continue
                h = [histories(route.x[p],ids[p],condition.startswith("reset")) for p in seqs]
                extras[condition] = {k:np.vstack([v[k] for v in h]) for k in "ABC"}
            allidx = np.concatenate([v.ravel() for v in paths.values()])
            matrices = {c:np.column_stack([route.x[allidx]]+
                         [np.vstack([z[k] for z in extras.values()]) for k in "ABC" if k in c])
                        for c in ("A","B","AC","BC","AB","ABC")}
            pack = dict(ids=route.ids,first=route.first,full=route.full,**paths)
            for t in est.TARGETS:
                for m in MODELS:
                    old = original[e,a,t,m]
                    for k,v in (("query_frame",route.ids),("first_frame",route.first),("full_frame",route.full)):
                        np.testing.assert_array_equal([int(o[k]) for o in old],v)
                    for c in configs(choice[a,t,m]):
                        prior = {int(k):v for k,v in params[a,t,m,c]["prior"].items()}
                        frozen = np.array([float(o[c]) for o in old])
                        if c=="F0":
                            scores = frozen[allidx]
                        else:
                            sc,model = models[a,t,m,c]
                            scores = est.score(m,model,sc.transform(matrices[c]))
                        diff = np.max(abs(scores[:len(ids)]-frozen))
                        audit.append(dict(scene=e,architecture=a,target=t,model=m,config=c,max_abs_diff=diff))
                        if diff>1e-7:
                            raise ValueError(audit[-1])
                        start = 0
                        for cond,idx in paths.items():
                            s = scores[start:start+idx.size].reshape(idx.shape)
                            start += idx.size
                            if cond=="reset_both":
                                calls = np.array([[reset_calls(p,prior,b) for b in B] for p in s])
                            else:
                                calls = og.online(-s,prior)
                            np.testing.assert_array_equal(calls.sum(2),np.tile(idx.shape[1]*np.array(B)//100,(len(s),1)))
                            pack["_".join((t,m,c,cond))] = np.packbits(calls,axis=2)
                        assert start==len(scores)
            np.savez_compressed(OUT/(e+"_"+a+".npz"),**pack)
            print(e,a,flush=True)
    est.write_table(OUT/"audit.csv",audit)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
