"""EXP-13 paired full-trajectory replays, including hard equal-count checks."""
import csv
import json
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from .spatial_gain import OUT,GATES,POLICIES,BASE,B,groups,settings,sp,loss,write_table,replay
from .distill_report import DOMAINS,ALL

N = 2000


def decisions(rank,b,matched):
    # Each row represents an independent stream, with no state shared across rows.
    rows,n = rank.shape
    price = np.full(rows,1-b/100)
    left = np.full(rows,n*b//100)
    mask = np.empty((n,rows),bool)
    for i,r in enumerate(rank.T.copy()):
        choose = r>=price
        if matched:
            choose = (left>0)&(choose|(left==n-i))
            left -= choose
        price += .05*(choose-b/100)
        mask[i] = choose
    if matched:
        assert not left.any()
    return mask.T


def measures(first,full,mask,b):
    err = np.where(mask,full,first)
    hit = err<=2
    rate = 100*mask.mean(1)
    return dict(r1=100*hit.mean(1),risk=loss(err).mean(1),severe=100*(err>20).mean(1),
                full_pct=rate,exit_pct=100-rate,bias_pp=rate-b,abs_bias_pp=abs(rate-b),
                fixed_pct=100*(hit&(first>2)).mean(1),spoiled_pct=100*(~hit&(first<=2)).mean(1),
                gap_pp=100*((full<=2).mean(1)-hit.mean(1)))


def read(name):
    with (OUT/name).open() as stream:
        yield from csv.DictReader(stream)


def timing():
    bank = defaultdict(list)
    runs = {}
    reps = set()
    for x in read("timing.csv"):
        s = (x["policy"],x["gate"],int(x["budget"]))
        assert x["same_exit"]==x["same_pred"]=="1" and float(x["ms"])>0
        key = (x["scene"],x["frame"],s[:2],x["exit"],x["prediction"],x["ms"],x["measured_budget"])
        assert runs.setdefault(x["run_id"],key)==key
        if x["measured_budget"]==x["budget"]:
            reps.add(x["run_id"])
        bank[x["scene"],s].append(x)
    assert reps==runs.keys() and len(bank)==len(ALL)*len(list(settings()))
    return bank,len(runs)


def main():
    timed,nruns = timing()
    rng = np.random.default_rng(1314)
    def indices(n,size):
        starts = rng.integers(n//size,size=(N,n//size))*size
        return np.vstack((np.arange(n),(starts[:,:,None]+np.arange(size)).reshape(N,n)))
    block = {n:indices(n,20) for n in (200,340)}
    cuts = {g:np.array(v) for g,v in json.loads((OUT/"cuts.json").read_text()).items()}
    cache = {}
    queried = defaultdict(list)
    for x in read("queries.csv"):
        queried[x["split"],x["scene"],(x["policy"],x["gate"],int(x["budget"]))].append(x)
    total = 0
    for split,ds,pairs,part in groups():
        for e in pairs:
            z = dict(np.load(OUT/f"{split}_{e}.npz"))
            ix = block[len(z["ids"])]
            first,full = [abs(z[k]-z["ids"])[ix] for k in ("first","full")]
            ranks = {g:np.interp(z[g],-cuts[g][::-1],sp.RANK,left=0,right=1)[ix] for g in GATES}
            sub = indices(20,1)
            for setting in settings():
                p,g,b = setting
                mask = np.ones_like(first,bool) if setting==BASE else decisions(ranks[g],b,p=="matched")
                records = queried[split,e,setting]
                total += len(records)
                np.testing.assert_array_equal(mask[0],[r["exit"]=="full" for r in records])
                np.testing.assert_array_equal(np.where(mask[0],full[0],first[0]),[int(r["error"]) for r in records])
                v = measures(first,full,mask,b)
                if split!="validation":
                    t = sorted(timed[e,setting],key=lambda x:int(x["frame"]))
                    frames = [x["frame"] for x in t]
                    if setting==BASE:
                        expected = frames
                    assert len(set(frames))==len(t)==20 and frames==expected
                    v["ms"] = np.array([float(x["ms"]) for x in t])[sub].mean(1)
                    v["timed_full_pct"] = np.array([100*(x["exit"]=="full") for x in t])[sub].mean(1)
                cache[split=="validation",e,setting] = v
            print(split,e,flush=True)
    absolute,paired = [],[]
    for val in (False,True):
        domains = {"Nordland":DOMAINS["Nordland"]} if val else {**DOMAINS,"all":ALL}
        for scene,items in {**domains,**{e:(e,) for e in (DOMAINS["Nordland"] if val else ALL)}}.items():
            stats = {}
            for s in settings():
                a = [cache[val,e,s] for e in items]
                stats[s] = {k:np.mean([v[k] for v in a],0) for k in a[0]}
            for p in POLICIES:
                for g in GATES:
                    a = [stats[p,g,b] for b in B]
                    stats[p,g,"mean"] = {k:np.mean([v[k] for v in a],0) for k in a[0]}
            for (p,g,b),v in stats.items():
                def emit(target,ref,a):
                    row = dict(split="validation" if val else "eval",scene=scene,policy=p,gate=g,budget=b,reference=ref)
                    bounds = np.percentile(np.stack(list(a.values()))[:,1:],[2.5,97.5],axis=1)
                    for j,(k,x) in enumerate(a.items()):
                        row[k],row[k+"_lo"],row[k+"_hi"] = x[0],*bounds[:,j]
                    for k in ("ms","timed_full_pct"):
                        if val:
                            row[k]=row[k+"_lo"]=row[k+"_hi"]=None
                    target.append(row)
                emit(absolute,"absolute",v)
                if g=="salad":
                    continue
                refs = {"salad":BASE}
                if g!="confidence":
                    refs["confidence"] = (p,"confidence",b)
                if p=="matched":
                    refs["online"] = ("online",g,b)
                for name,s in refs.items():
                    emit(paired,name,{k:v[k]-stats[s][k] for k in v})
    write_table(OUT/"summary.csv",absolute)
    write_table(OUT/"paired.csv",paired)
    audit = dict(queries=total,exp12_identical=total//55*9,runs=nruns,timing_rows=sum(map(len,timed.values())),
                 mismatches=0,bootstrap=N)
    (OUT/"audit.json").write_text(json.dumps(audit,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
