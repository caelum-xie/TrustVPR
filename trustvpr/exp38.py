"""EXP-38. Source-only gain models and causal prefix reranking."""
from pathlib import Path
from time import perf_counter_ns
import json
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from . import spatial_gain as sg
from .exp37_report import select, SCENES

OUT = Path("results/exp38")
B = tuple(range(10,100,10))
POLICIES = {"K10":(10,), "K5":(5,), "stop5":(5,10), "stop3":(3,5,10)}
GATES = ("margin","gain","risk")
KEY = ["gate","budget","policy"]


def features(c,r):
    # Gallery indices, never query locations or relevance labels.
    return np.array([c[0],c[0]-c[1],c[0]-c[4],c[0]-c[9],c.std(ddof=1),
                     (abs(r-r[0])<=2).mean(),np.log1p(abs(r[0]-r[1]))])


def prefix(c,f,policy):
    for k in POLICIES[policy]:
        counts = f[:k]
        j = select(counts,c[:k],True)
        if k==POLICIES[policy][-1]:
            return k,j
        # Require both a strong consensus and a clear lead over every competitor seen.
        scores = np.log1p(counts.astype(float))+10*c[:k]
        if counts[j]>=16 and scores[j]-np.delete(scores,j).max()>=np.log(1.5):
            return k,j


def load():
    candidates = pd.read_csv("results/exp35/candidates.csv")
    pairs = pd.read_csv("results/exp37/pairs.csv")
    old = pd.read_csv("results/exp37/queries.csv")
    old = old[(old["size"]==640)&(old.cap==512)&(old.geometry=="F")&(old.rule=="joint")]
    data = {}
    for s in SCENES:
        p = pairs[(pairs.scene==s)&(pairs["size"]==640)&(pairs.cap==512)]
        g = candidates[candidates.scene==s].merge(p,on=["scene","i","rank"],validate="1:1").sort_values(["i","rank"])
        z = old[(old.scene==s)&(old.k==10)].sort_values("i")
        n = len(z)
        mat = lambda col:g[col].to_numpy().reshape(n,10)
        np.testing.assert_array_equal(g.i,np.repeat(np.arange(n),10))
        np.testing.assert_array_equal(g["rank"],np.tile(np.arange(1,11),n))
        np.testing.assert_array_equal(mat("query_file")[:,0],z.query_file)
        c,r = mat("cosine"),mat("ref_index")
        assert (np.diff(c,axis=1)<=1e-6).all()
        data[s] = dict(c=c,r=r,f=mat("F"),risk=mat("risk"),file=mat("ref_file"),
            match=mat("match_ms"),verify=mat("F_ms"),extract=mat("extract_ms")[:,0],
            x=np.array([features(a,b) for a,b in zip(c,r)]),gain=z.net.to_numpy(),
            reduction=(z.base_risk-z.risk).to_numpy(),global_ms=z.global_ms.to_numpy(),
            query=z.query_file.to_numpy(),old={k:old[(old.scene==s)&(old.k==k)].sort_values("i").chosen_rank.to_numpy() for k in (5,10)})
    return data


def fit(data,held):
    src = [data[s] for s in SCENES if s!=held]
    x = np.vstack([a["x"] for a in src])
    mean,sd = x.mean(0),x.std(0,ddof=1).clip(1e-6)
    models = {}
    scores = {"margin":-x[:,1]}
    for gate,target in [("gain","gain"),("risk","reduction")]:
        y = np.concatenate([a[target] for a in src])
        clf = LogisticRegression(C=1,max_iter=2000).fit((x-mean)/sd,y)
        w,b = clf.coef_,clf.intercept_
        if len(clf.classes_)==2:
            w,b = np.vstack([np.zeros_like(w),w]),np.r_[0,b]
        models[gate] = {name:torch.tensor(v,dtype=torch.float64) for name,v in
                        dict(mean=mean,scale=sd,w=w,bias=b,classes=clf.classes_).items()}
        scores[gate] = sg.score(gate,torch.from_numpy(x),models[gate]).numpy()
        np.testing.assert_allclose(scores[gate],clf.predict_proba((x-mean)/sd)@clf.classes_,atol=1e-7)
    cuts = {}
    for gate,v in scores.items():
        t = sg.d.thresholds(-v[:,None])
        cuts[gate] = np.array([t[str(b)][0] for b in B])
    return models,cuts


def priority(c,r,gate,models):
    if gate=="margin":
        return float(c[1]-c[0])
    return sg.score(gate,torch.from_numpy(features(c,r)[None,:]),models[gate]).item()


def schedule(a,models,cuts,gate,b):
    n = len(a["c"])
    price,left = 1-b/100,n*b//100
    if gate in GATES:
        priority(a["c"][0],a["r"][0],gate,models)
    for i,(c,r) in enumerate(zip(a["c"],a["r"])):
        if gate not in GATES:
            yield bool(b),0.,0.,0.
            continue
        t = perf_counter_ns()
        score = priority(c,r,gate,models)
        call,new = sg.step(score,cuts[gate],b,price,left,n-i)
        left -= int(call)
        elapsed = (perf_counter_ns()-t)/1e6
        yield call,score,price,elapsed
        price = new
    assert gate not in GATES or left==0


def replay(s,a,gate,b,route,policy):
    rows = []
    for i,(call,score,price,gate_ms) in enumerate(route):
        k,j,decision = 0,0,0.
        if call:
            c,f = a["c"][i],a["f"][i]
            t = perf_counter_ns()
            k,j = prefix(c,f,policy)
            decision = (perf_counter_ns()-t)/1e6
        extract = a["extract"][i] if call else 0.
        match = a["match"][i,:k].sum()
        verify = a["verify"][i,:k].sum()
        cost = extract+match+verify+decision
        base,risk = a["risk"][i,[0,j]]
        net = int(base>0)-int(risk>0)
        rows.append(dict(scene=s,gate=gate,budget=b,policy=policy,i=i,query_file=a["query"][i],
            priority=score,price=price,call=call,pairs=k,chosen_rank=j+1,chosen_file=a["file"][i,j],
            base_risk=base,risk=risk,hit=risk==0,corrected=net==1,harmed=net==-1,net=net,
            gate_ms=gate_ms,extract_ms=extract,match_ms=match,verify_ms=verify,decision_ms=decision,
            global_ms=a["global_ms"][i],local_ms=cost,total_ms=a["global_ms"][i]+gate_ms+cost))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    data = load()
    logs,meta = [],{}
    for s,a in data.items():
        models,cuts = fit(data,s)
        meta[s] = dict(source=[v for v in SCENES if v!=s],cuts={k:v.tolist() for k,v in cuts.items()},
                       models={k:{m:t.tolist() for m,t in d.items()} for k,d in models.items()})
        for gate,b in [("SALAD",0),("all",100)]+[(g,b) for g in GATES for b in B]:
            route = list(schedule(a,models,cuts,gate,b))
            assert sum(int(v[0]) for v in route)==len(route)*b//100
            for policy in (POLICIES if b else ["none"]):
                z = replay(s,a,gate,b,route,policy)
                if b==100 and policy in ("K5","K10"):
                    np.testing.assert_array_equal(z.chosen_rank,a["old"][int(policy[1:])])
                assert (z.chosen_rank<=z.pairs.clip(lower=1)).all()
                logs.append(z)
    q = pd.concat(logs,ignore_index=True)
    assert len(q)==675*113 and not q.duplicated(["scene","i"]+KEY).any()
    q.to_csv(OUT/"queries.csv",index=False)
    (OUT/"models.json").write_text(json.dumps(meta,indent=2))
    print(len(q))


if __name__=="__main__":
    with threadpool_limits(1):
        main()


