"""Paired block bootstrap with online control rerun for each resampled stream."""
import csv
import json
import numpy as np
from collections import defaultdict
from threadpoolctl import threadpool_limits
from .spatial import OUT,PROBES,MODES,B,RANK,groups,route,settings,write_table
from .distill_report import DOMAINS,ALL
from .risk import loss

N = 2000
METRICS = ("r1","risk","severe","exit8","exit10","full_pct","early_pct","blocks","bias_pp","abs_bias_pp")


def metrics(err,depth,b):
    full = (depth==2).mean(-1)*100
    return dict(r1=(err<=2).mean(-1)*100,risk=loss(err).mean(-1),severe=(err>20).mean(-1)*100,
                exit8=(depth==0).mean(-1)*100,exit10=(depth==1).mean(-1)*100,full_pct=full,
                early_pct=100-full,blocks=8+depth.mean(-1)*2,bias_pp=full-b,abs_bias_pp=abs(full-b))


def replay(z,cuts,indices):
    full = abs(z["ids"]-z["full"])
    yield ("salad","none","base",100),metrics(full[indices],np.full(indices.shape,2),100)
    for m in MODES:
        errors = np.stack([abs(z["ids"]-z[m+k]) for k in ("8","10")]+[full])
        for layout,probes in PROBES.items():
            thresholds = {k:np.array(v) for k,v in cuts[m+layout].items()}
            rank = {k:np.interp(-z[m+k+"_score"],-thresholds[k][::-1],RANK,left=0,right=1) for k in probes}
            r10 = rank["10"][indices].T.copy()
            r8 = rank["8"][indices].T.copy() if "8" in probes else None
            for b in B:
                for policy in ("fixed","online"):
                    setting = (m,layout,policy,b)
                    ref = list(route(z,cuts,setting))
                    codes = np.array([{"8":0,"10":1,"full":2}[row[1]] for row in ref])
                    if policy=="fixed":
                        depth = codes[indices]
                    else:
                        price = np.full(len(indices),1-b/100)
                        out = np.empty(r10.shape,dtype=np.int8)
                        for t,x in enumerate(r10):
                            step = 1+(x>=price).astype(np.int8)
                            if r8 is not None:
                                step[r8[t]<price] = 0
                            out[t] = step
                            price += .05*((step==2)-b/100)
                        depth = out.T
                        np.testing.assert_array_equal(depth[0],codes)
                    yield setting,metrics(errors[depth,indices],depth,b)


def times():
    data = defaultdict(list)
    with (OUT/"timing.csv").open() as f:
        for r in csv.DictReader(f):
            data[r["scene"],(r["pool"],r["layout"],r["policy"],int(r["budget"]))].append(r)
    return data


def summarize(timing=True):
    rng = np.random.default_rng(1213)
    def resample(n,size):
        starts = rng.integers(n//size,size=(N,n//size))*size
        return np.vstack((np.arange(n),(starts[:,:,None]+np.arange(size)).reshape(N,n)))
    ix = {n:resample(n,20) for n in (200,340)}
    measured = times() if timing else {}
    cuts = json.loads((OUT/"cuts.json").read_text())
    output,paired = [],[]
    cache = {}
    for split,ds,pairs,part in groups():
        for e in pairs:
            z = dict(np.load(OUT/f"{split}_{e}.npz"))
            sample = resample(20,1)
            for setting,v in replay(z,cuts,ix[len(z["ids"])]):
                if timing and split!="validation":
                    items = sorted(measured[e,setting],key=lambda r:int(r["frame"]))
                    frames = [r["frame"] for r in items]
                    if setting[0]=="salad":
                        base = frames
                    assert len(set(frames))==20 and frames==base
                    v["ms"] = np.array([float(r["ms"]) for r in items])[sample].mean(1)
                    v["timed_full_pct"] = np.array([100*(r["exit"]=="full") for r in items])[sample].mean(1)
                cache[split=="validation",e,setting] = v
            print(split,e,flush=True)
    for val in (False,True):
        domains = {"Nordland":DOMAINS["Nordland"]} if val else {**DOMAINS,"all":ALL}
        singles = DOMAINS["Nordland"] if val else ALL
        for group,scenes in {**domains,**{e:(e,) for e in singles}}.items():
            stats = {}
            for setting in settings():
                values = [cache[val,e,setting] for e in scenes]
                stats[setting] = {k:np.mean([r[k] for r in values],0) for k in values[0]}
            for m in MODES:
                for layout in PROBES:
                    for policy in ("fixed","online"):
                        seq = [stats[m,layout,policy,b] for b in B]
                        stats[m,layout,policy,"mean"] = {k:np.mean([r[k] for r in seq],0) for k in seq[0]}
            for (m,l,p,b),v in stats.items():
                def emit(target,comparison,x):
                    row = dict(split="validation" if val else "eval",scene=group,pool=m,layout=l,policy=p,
                               budget=b,comparison=comparison)
                    keys = list(METRICS)+(["ms","timed_full_pct"] if timing else [])
                    for k in keys:
                        if k in x:
                            row[k] = x[k][0]
                            row[k+"_lo"],row[k+"_hi"] = np.percentile(x[k][1:],[2.5,97.5])
                        else:
                            row[k]=row[k+"_lo"]=row[k+"_hi"]=None
                    target.append(row)
                emit(output,"absolute",v)
                if m=="salad":
                    continue
                refs = {"salad":("salad","none","base",100)}
                if m!="cls":
                    refs["cls"] = ("cls",l,p,b)
                if p=="online":
                    refs["fixed"] = (m,l,"fixed",b)
                if l=="double":
                    refs["single"] = (m,"single",p,b)
                for name,other in refs.items():
                    emit(paired,name,{k:v[k]-stats[other][k] for k in v})
    write_table(OUT/"summary.csv",output)
    write_table(OUT/"paired.csv",paired)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        summarize()
