"""Matched quotas, paired block intervals and reliability diagnostics for EXP-20."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .exp20_model import OUT,DEPTHS,METHODS,predict,events,e,TARGETS
from .exp20_kitti import LOCK,digest

MET = ("r1","risk","miss_pp","miss_rate","severe")
EVENT = ("correct","harm")
KIT = "KITTI"
SCENES = [*e.N,KIT]
SCOPE = {"eight":list(e.N),"external":list(e.N)[2:],"independent":[KIT]}
REPS = e.REPS


def kitti():
    z = np.load(OUT/"kitti.npz")
    assert str(z["lock"])==digest(OUT/"frozen.json")==LOCK
    assert str(z["manifest"])==digest(OUT/"manifest.csv")
    df = pd.read_csv(OUT/"manifest.csv")
    pos = df[["x","z"]].values
    ref,q = pos[~df["query"]],pos[df["query"]]
    assert np.linalg.norm(q[:,None]-ref,axis=2).min(1).max()<=10
    def errors(idx):
        return np.linalg.norm(q-ref[idx.astype(int)],axis=1)
    def risk(err):
        return np.array([0,1,3,10])[np.searchsorted([25,50,200],err)]
    full = errors(z["full"])
    out = {}
    dfq = df[df["query"]].copy()
    dfq["full_m"] = full
    for k in DEPTHS:
        a = z[str(k)]
        first = errors(a[:,0])
        dfq[f"gem{k}_m"] = first
        out[k] = (a[:,1:].astype(float),risk(first),risk(full))
    dfq.to_csv(OUT/"kitti_errors.csv",index=False)
    return out,dfq.frame.values


def block_weights(frames):
    # Resample each continuous revisit separately to avoid crossing temporal gaps.
    groups = np.split(frames,np.where(np.diff(frames)>2)[0]+1)
    return np.hstack([e.weights(len(g),20100+i)*len(g)/len(frames) for i,g in enumerate(groups)])


def bins(p):
    return np.minimum((10*p).astype(int),9)


def calibration(w,p,y):
    residual = p-y
    matrix = np.eye(10)[bins(p)]*residual[:,None]
    return np.stack([abs(w@matrix).sum(1),w@(residual**2),w@p,w@y])


def measures(w,mask,a,b):
    error = np.where(mask,b,a)
    fix = (a>0)&(b==0)
    miss = 100*((~mask&fix)@w.T)
    den = w@fix
    rate = np.divide(miss,den,out=np.full_like(miss,np.nan),where=den>0)
    return np.stack([100*((error==0)@w.T),error@w.T,miss,rate,100*((error==10)@w.T)],1)


def summarize(rows,info,val,base):
    for j,b in enumerate([*e.B,0]):
        entry = dict(info,budget=b)
        for name,z in [("",val),("delta_",val-base)]:
            mat = z[j] if b else z.mean(0)
            for col,d in zip(MET,mat):
                e.ci(entry,name+col,d)
        entry["valid_miss_reps"] = int(np.isfinite(val[0,3,1:]).sum())
        rows.append(entry)


def run(include):
    block = e.data()
    frozen = json.loads((OUT/"frozen.json").read_text())
    kit,frames = kitti() if include else (None,None)
    scenes = SCENES if include else list(e.N)
    rows,calrows,curves,macros,calmacro,queries=[],[],[],[],[],[]
    masks = {}
    for k in DEPTHS:
        cache,cs = {},{}
        bank = block[322,k]
        v = np.vstack([bank[s][0] for s in e.VAL])
        for s in scenes:
            target = e.FAMILY.get(s,KIT)
            model = frozen["models"][f"{k}_{target}"]
            assert all(t=="NL_train" or e.FAMILY[t]!=target for t in model["sources"])
            x,a,b = kit[k] if s==KIT else bank[s]
            w = block_weights(frames) if s==KIT else e.weights(len(x),2000+TARGETS.index(target))
            y = events(a,b)
            pred,trust,flag = predict(model,x,v)
            trace = pd.DataFrame(dict(scene=s,depth=k,i=np.arange(len(x)),early_risk=a,full_risk=b,
                                      correction=y[:,0],harm=y[:,1],trust=trust,fallback=flag))
            for method in METHODS:
                rank,p = pred[method]
                trace[method+"_rank"] = rank
                mask = e.route(rank)
                assert np.array_equal(mask.sum(1),len(a)*np.array(e.B)//100)
                masks[f"{s}_{k}_{method}"] = mask
                val = measures(w,mask,a,b)
                cache[s,method] = val
                info = dict(depth=k,scene=s,method=method,n=len(x),corrections=int(y[:,0].sum()),
                            harms=int(y[:,1].sum()),fallback_pct=100*flag.mean() if method=="learned" else 0.)
                summarize(rows,info,val,cache[s,"confidence"])
                if method in ("confidence","learned"):
                    continue
                assert np.all(p.sum(1)<=1+1e-9)
                for j,event in enumerate(EVENT):
                    trace[method+"_"+event] = p[:,j]
                    m = calibration(w,p[:,j],y[:,j])
                    cs[s,method,event] = m
                    row = dict(info,event=event)
                    for col,d in zip(("ece","brier","forecast","observed"),m):
                        e.ci(row,col,d)
                    calrows.append(row)
                    for ix in np.unique(bins(p[:,j])):
                        take = bins(p[:,j])==ix
                        curves.append(dict(scene=s,depth=k,method=method,event=event,bin=ix,n=take.sum(),
                                           mean=p[take,j].mean(),frequency=y[take,j].mean()))
            queries.append(trace)
        for scope,names in SCOPE.items():
            if not include and scope=="independent":
                continue
            for method in METHODS:
                value = np.mean([cache[s,method] for s in names],0)
                if method=="confidence":
                    ref = value
                info = dict(scope=scope,depth=k,method=method)
                summarize(macros,info,value,ref)
                if method in ("confidence","learned"):
                    continue
                for event in EVENT:
                    row = dict(info,event=event)
                    mat = np.mean([cs[s,method,event] for s in names],0)
                    initial = np.mean([cs[s,"hard",event] for s in names],0)
                    for col,d in zip(("ece","brier","forecast","observed"),mat):
                        e.ci(row,col,d)
                    e.ci(row,"ece_vs_hard",mat[0]-initial[0])
                    calmacro.append(row)
    df = pd.DataFrame(rows)
    df["calls"] = np.where(df.budget>0,df.n*df.budget//100,np.nan)
    df["rate_pct"] = 100*df.calls/df.n
    df.to_csv(OUT/"summary.csv",index=False)
    for name,items in zip(["macro","calibration","calibration_macro","bins"],[macros,calrows,calmacro,curves]):
        pd.DataFrame(items).to_csv(OUT/(name+".csv"),index=False)
    pd.concat(queries).to_csv(OUT/"queries.csv.gz",index=False)
    np.savez_compressed(OUT/"calls.npz",**masks)
    print("settings",sum(df.budget>0),"routes",int(df[df.budget>0].n.sum()),"min valid",df.valid_miss_reps.min())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run(True)
