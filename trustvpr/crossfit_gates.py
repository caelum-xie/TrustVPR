"""EXP-14. Identical gate inputs and inference head across training subsets."""
from itertools import combinations
import json
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from . import spatial_gain as prev
from .crossfit import OUT,FOLDS,sp,d,write_table

SUBSETS = tuple("".join(map(str,s)) for n in (1,2,3) for s in combinations(FOLDS,n))
METHODS = ("confidence","gain","weighted","hard","pairwise","risk","multi")
OLD = ("confidence","gain","risk")


def fit(x,y,weights=None):
    model = LogisticRegression(C=1,max_iter=2000).fit(x,y,sample_weight=weights)
    return dict(w=model.coef_.tolist(),bias=model.intercept_.tolist(),classes=model.classes_.tolist())


def predict(x,model):
    z = x@np.array(model["w"]).T+model["bias"]
    if z.shape[1]==1:
        z = np.column_stack([np.zeros(len(z)),z])
    p = np.exp(z-z.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)


def pair_examples(x,y):
    # Within each fold and direction, rank correctable > neutral > harmful.
    rng = np.random.default_rng(1401)
    chunks = []
    for start in range(0,len(y),340):
        labels = y[start:start+340]
        i,j = np.where(labels[:,None]>labels[None,:])
        if len(i):
            use = rng.choice(len(i),min(4096,len(i)),replace=False)
            chunks.append(x[start+i[use]]-x[start+j[use]])
    diff = np.vstack(chunks)
    return np.vstack([diff,-diff]),np.repeat([1,0],len(diff))


def hard_weights(x,y):
    # Score ambiguous cases on held-out 68-position blocks, both directions together.
    pos = np.arange(len(x))%340
    surprise = np.zeros(len(y))
    for i in range(5):
        test = pos//68==i
        train = (pos<i*68-10)|(pos>=(i+1)*68+10)
        model = fit(x[train],y[train])
        prob = predict(x[test],model)
        surprise[test] = 1-(prob*(y[test,None]==model["classes"])).sum(1)
    weights = np.ones(len(y))
    weights[np.argsort(-surprise,kind="stable")[:len(y)//4]] = 3
    return weights/weights.mean()


def train(data):
    raw = torch.from_numpy(data["x"])
    y = data["gain"]
    center,scale = raw.mean(0),raw.std(0).clamp_min(1e-6)
    x = ((raw-center)/scale).numpy()
    _,idx,count = np.unique(y,return_inverse=True,return_counts=True)
    weights = len(y)/(len(count)*count[idx])
    models = dict(confidence=fit(x,data["wrong"]),gain=fit(x,y),risk=fit(x,data["risk"]),
                  weighted=fit(x,y,weights),hard=fit(x,y,hard_weights(x,y)),
                  pairwise=fit(*pair_examples(x,y)))
    return dict(center=center.tolist(),scale=scale.tolist(),models=models)


def priorities(x,trained):
    x = (x.numpy().astype(float)-trained["center"])/trained["scale"]
    values = {}
    for name,model in trained["models"].items():
        if name in ("confidence","pairwise"):
            values[name] = x@np.asarray(model["w"])[0]+model["bias"][0]
        else:
            values[name] = predict(x,model)@np.asarray(model["classes"])
    values["multi"] = .5*values["gain"]+.05*values["risk"]
    return values


def main():
    head = torch.load(sp.OUT/"model.pt",weights_only=True,map_location="cpu")[0]["gem"]["10"]
    folds = [dict(np.load(OUT/f"fold{k}.npz")) for k in FOLDS]
    models,history = {},[]
    for s in SUBSETS:
        data = {k:np.concatenate([folds[int(i)][k] for i in s]) for k in ("x","wrong","gain","risk")}
        models[s] = train(data)
        history.append(dict(folds="F"+s,n=len(data["gain"]),positive=int((data["gain"]==1).sum()),
                            negative=int((data["gain"]==-1).sum()),zero=int((data["gain"]==0).sum())))
    write_table(OUT/"training_sets.csv",history)
    (OUT/"gates.json").write_text(json.dumps(models,indent=2))
    for split,ds,pairs,_ in prev.groups():
        val = {}
        for e,z,x in prev.features(split,pairs,head):
            old = dict(np.load(prev.OUT/f"{split}_{e}.npz"))
            for k in z:
                np.testing.assert_array_equal(z[k],old[k])
            for s in SUBSETS:
                scores = priorities(x,models[s])
                if s=="2":
                    for g in OLD:
                        print(e,g,np.max(abs(scores[g]-old[g])),flush=True)
                        np.testing.assert_allclose(scores[g],old[g],atol=.002,rtol=.002)
                        # Keep bit-identical frozen EXP-13 baselines.
                        scores[g] = old[g]
                    scores["multi"] = .5*scores["gain"]+.05*scores["risk"]
                z.update({s+"_"+g:v for g,v in scores.items()})
            np.savez_compressed(OUT/f"{split}_{e}.npz",**z)
            val[e] = z
        if split=="validation":
            cuts = {}
            for s in SUBSETS:
                for g in METHODS:
                    key = s+"_"+g
                    t = d.thresholds(-np.concatenate([v[key] for v in val.values()])[:,None])
                    cuts[key] = [t[str(b)][0] for b in prev.B]
            (OUT/"cuts.json").write_text(json.dumps(cuts,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
