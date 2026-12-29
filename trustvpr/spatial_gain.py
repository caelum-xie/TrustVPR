"""EXP-13: GeM-10 gain gates with causal and quota-matched replays."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from . import spatial as sp
from .spatial import d,B,groups,write_table
from .risk import loss

OUT = Path("results/spatial_gain")
GATES = ("confidence","gain","risk")
POLICIES = ("online","matched")
BASE = ("base","salad",100)


def settings():
    yield BASE
    for policy in POLICIES:
        for gate in GATES:
            for b in B:
                yield policy,gate,b


def targets(first,full):
    return {"gain":(full<=2).astype(int)-(first<=2).astype(int),
            "risk":loss(first)-loss(full)}


def features(split,pairs,head,part=slice(None)):
    bank = {}
    for label in dict.fromkeys(s for pair in pairs.values() for s in pair):
        x = d.read(split,label,part)
        bank[label] = (x["ids"],sp.encode(split,label,"10","gem",head,part),x["full"])
    for e,(a,q) in pairs.items():
        ref,u,v = bank[a]
        ids,x,y = bank[q]
        first,f = d.lookup(x,u,ref)
        full = ref[(y@v.T).argmax(1)]
        yield e,dict(ids=ids.numpy(),first=first.numpy(),full=full.numpy()),f


def score(gate,f,model):
    if gate=="confidence":
        return -d.confidence(f,model)
    logits = ((f-model["mean"])/model["scale"])@model["w"].T+model["bias"]
    return logits.softmax(1)@model["classes"]


def train(head,correctness):
    feats,errors = [],[]
    for _,z,x in features("train",d.nl.NL_EXPERIMENTS,head,d.GATE):
        feats.append(x)
        errors.append(np.stack([abs(z[k]-z["ids"]) for k in ("first","full")]))
    f = torch.cat(feats)
    mean,scale = f.mean(0),f.std(0).clamp_min(1e-6)
    x = ((f-mean)/scale).numpy()
    models = {"confidence":correctness}
    labels = targets(*np.hstack(errors))
    hist = []
    for gate,y in labels.items():
        clf = LogisticRegression(C=1,max_iter=2000).fit(x,y)
        w,bias = clf.coef_,clf.intercept_
        if len(clf.classes_)==2:
            w = np.vstack([np.zeros_like(w),w])
            bias = np.array([0,bias[0]])
        models[gate] = dict(mean=mean,scale=scale,w=torch.Tensor(w),bias=torch.Tensor(bias),
                            classes=torch.tensor(clf.classes_,dtype=torch.float32))
        np.testing.assert_allclose(score(gate,f,models[gate]),clf.predict_proba(x)@clf.classes_,atol=1e-5)
        hist.extend(dict(gate=gate,gain=int(k),count=int((y==k).sum())) for k in clf.classes_)
    write_table(OUT/"labels.csv",hist)
    torch.save(models,OUT/"gates.pt")
    return models


def step(priority,cuts,b,price,remaining,length):
    call = not sp.stop(-priority,cuts,b,price)
    if remaining is not None:
        call = remaining>0 and (call or remaining==length)
    return call,sp.update(price,call,b)


def replay(z,cuts,setting):
    policy,gate,b = setting
    n = len(z["ids"])
    left = n*b//100 if policy=="matched" else None
    price = 1-b/100
    for i in range(n):
        if setting==BASE:
            yield True,None,None
            continue
        call,new = step(z[gate][i],cuts[gate],b,price,left,n-i)
        yield call,price,left
        price = new
        if left is not None:
            left -= int(call)
    assert left in (None,0)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    heads,old = torch.load(sp.OUT/"model.pt",weights_only=True,map_location="cpu")
    head = heads["gem"]["10"]
    models = train(head,old["gem"]["10"])
    with (sp.OUT/"queries.csv").open() as stream:
        baseline = {(r["split"],r["scene"],int(r["budget"]),int(r["frame"])):(r["exit"],int(r["prediction"]))
                    for r in csv.DictReader(stream) if r["pool"]=="gem" and r["layout"]=="single" and r["policy"]=="online"}
    rows = []
    for split,ds,pairs,_ in groups():
        records = {}
        for e,z,f in features(split,pairs,head):
            prev = dict(np.load(sp.OUT/f"{split}_{e}.npz"))
            for k,v in (("ids","ids"),("first","gem10"),("full","full")):
                np.testing.assert_array_equal(z[k],prev[v])
            for g in GATES:
                z[g] = score(g,f,models[g]).numpy()
            np.testing.assert_allclose(-z["confidence"],prev["gem10_score"],atol=1e-5)
            records[e] = z
            np.savez(OUT/f"{split}_{e}.npz",**z)
        if split=="validation":
            cuts = {}
            for g in GATES:
                t = d.thresholds(-np.concatenate([v[g] for v in records.values()])[:,None])
                cuts[g] = np.array([t[str(b)][0] for b in B])
            (OUT/"cuts.json").write_text(json.dumps({g:v.tolist() for g,v in cuts.items()},indent=2))
        for e,z in records.items():
            for s in settings():
                policy,gate,b = s
                for i,(call,price,left) in enumerate(replay(z,cuts,s)):
                    frame = z["ids"][i]
                    y = z["full" if call else "first"][i]
                    k = "full" if call else "10"
                    if policy=="online" and gate=="confidence":
                        assert baseline.pop((split,e,b,frame))==(k,y)
                    rows.append(dict(split=split,scene=e,policy=policy,gate=gate,budget=b,frame=frame,
                                     priority=z[gate][i] if gate in GATES else None,price=price,remaining=left,
                                     exit=k,prediction=y,error=abs(y-frame),first=z["first"][i],full=z["full"][i]))
    assert not baseline
    write_table(OUT/"queries.csv",rows)
    print(len(rows),"decisions",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=4):
        main()
