"""EXP-07 paired intervals and early post-jump diagnostics."""
import json

import numpy as np
from threadpoolctl import threadpool_limits
from .fusion import OUT, POLICIES, r, est, og, tr, B, MODELS
from .temporal_report import cluster, weights, aggregate, append

COMPARISONS = [(c,b) for c in ("hard","soft","history_hard","history_soft") for b in ("ABC","AB","F0")]+[("soft","hard"),("history_hard","hard"),("history_soft","soft")]


def jump_parts(pack,t,m,c):
    """Evaluation-only event masks based on original indices. Not used by routing."""
    idx = pack["jumps"]
    jumps = np.abs(np.diff(idx,axis=1,prepend=idx[:,:1]))>20
    mask = np.unpackbits(pack[f"{t}_{m}_{c}_jumps"],axis=2,count=idx.shape[1]).astype(bool)
    first = r.loss(pack["first"]-pack["ids"])[idx]
    full = r.loss(pack["full"]-pack["ids"])[idx]
    loss = np.where(mask,full[:,None,:],first[:,None,:])
    vals = np.stack([100*(loss==0),loss,100*(loss==10)],axis=-1)
    result = {}
    for label,offsets in [("first",[0]),("next4",range(1,5)),("later",range(5,20))]:
        select = np.logical_or.reduce([np.roll(jumps,i,axis=1) for i in offsets])
        assert select.sum()==jumps.sum()*len(offsets)
        groups = np.eye(len(pack["ids"])//og.BLOCK)[idx[select]//og.BLOCK]
        outcome = vals.transpose(0,2,1,3)[select].reshape(len(groups),-1)
        result[label] = (groups.sum(0),groups.T @ outcome)
    return result


def main():
    cal = json.loads((OUT/"calibration.json").read_bytes())["reliability"]
    rows,diffs,diag,early,early_diff,runs = [],[],[],[],[],[]
    old = {(x["experiment"],x["architecture"],x["target"],x["model"],x["config"],x["condition"],x["budget_pct"]):x
           for x in og.read(tr.OUT/"summary.csv") if x["config"] in POLICIES}
    for a in og.ARCH:
        packs = {e:dict(np.load(OUT/(e+"_"+a+".npz"))) for e in og.SIZES}
        for cond in tr.schedules(200):
            for name,scenes in og.GROUPS.items():
                rho = np.concatenate([packs[e]["rho_"+cond].ravel() for e in scenes])
                votes = np.concatenate([packs[e]["votes_"+cond].ravel() for e in scenes])
                diag.append(dict(mean_vote=votes.mean(),history_hard_ABC_pct=100*np.mean(votes>=.5),experiment=name,architecture=a,condition=cond,
                                 mean_reliability=rho.mean(),hard_ABC_pct=100*np.mean(rho>=cal[a]["threshold"])))
        for t in est.TARGETS:
            for m in MODELS:
                trace = {(e,c):jump_parts(pack,t,m,c) for e,pack in packs.items() for c in POLICIES}
                for cond in tr.schedules(200):
                    data = {(e,c):cluster(pack,cond,t,m,c) for e,pack in packs.items() for c in POLICIES}
                    for name,scenes in og.GROUPS.items():
                        n = og.SIZES[scenes[0]]
                        count,length = packs[scenes[0]][cond].shape
                        meta = dict(experiment=name,architecture=a,target=t,model=m,condition=cond,
                                    repeats=count,queries_per_run=length*len(scenes))
                        w = weights(n)
                        values = {c:aggregate([data[e,c] for e in scenes],w) for c in POLICIES}
                        for c,v in values.items():
                            append(rows,dict(meta,policy=c),v)
                            if c in ("F0","AB","ABC"):
                                for j,b in enumerate(B):
                                    ref = old[name,a,t,m,c,cond,str(b)]
                                    assert all(abs(v[0,j,k]-float(ref[field]))<1e-9 for k,field in enumerate(r.METRICS))
                        for c,base in COMPARISONS:
                            tag = dict(meta,policy=c,baseline=base)
                            append(diffs,tag,values[c]-values[base])
                            if count>1 and name in og.SCOPES:
                                run = np.mean([data[e,c][2]-data[e,base][2] for e in scenes],axis=(0,2))
                                for i,val in enumerate(run):
                                    runs.append(dict(tag,run=i,**dict(zip(r.METRICS,val))))
                        if cond=="jumps":
                            for window in ("first","next4","later"):
                                sub = {c:[trace[e,c][window] for e in scenes] for c in POLICIES}
                                denom = w @ sum(z[0] for z in sub["ABC"])
                                positive = w[denom>0]
                                points = {c:aggregate(sub[c],positive) for c in POLICIES}
                                details = dict(meta,window=window,events=int(denom[0]),valid=len(positive)-1)
                                for c,v in points.items():
                                    append(early,dict(details,policy=c),v)
                                for c,base in COMPARISONS:
                                    append(early_diff,dict(details,policy=c,baseline=base),points[c]-points[base])
                print(a,t,m,flush=True)
    for file,table in [("summary",rows),("paired",diffs),("jump_windows",early),("jump_paired",early_diff)]:
        for suffix,mean in [("",False),("_mean",True)]:
            est.write_table(OUT/(file+suffix+".csv"),[row for row in table if (row["budget_pct"]=="mean")==mean])
    est.write_table(OUT/"reliability.csv",diag)
    est.write_table(OUT/"per_run.csv",runs)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
