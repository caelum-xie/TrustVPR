"""EXP-21 equal-call replay, event calibration, tie-aware NDCG and paired intervals."""
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import exp20_eval as prior
from . import exp21_tokyo as tokyo
from .exp21_model import e,m,CAL,OUT,METHODS,predict,LOCK20

SCENES = [*prior.SCENES,"Tokyo"]
SCOPE = {"nine":prior.SCENES,"external":prior.SCENES[2:],"Tokyo":["Tokyo"]}
MET = [*prior.MET,"ndcg"]
SAMPLES = e.REPS


def site_weights(groups):
    # Keep the same number of images; resample entire sites within size strata.
    rng=np.random.default_rng(2121)
    _,ids,count=np.unique(groups,return_inverse=True,return_counts=True)
    w=np.ones((SAMPLES+1,len(count)))
    for size in np.unique(count):
        idx=np.flatnonzero(count==size)
        w[1:,idx]=rng.multinomial(len(idx),np.ones(len(idx))/len(idx),size=SAMPLES)
    weights=w[:,ids]/len(groups)
    np.testing.assert_allclose(weights.sum(1),1)
    return weights


def ndcg(w,gain,score,budgets):
    # Shift signed utility -1/0/1 to linear relevance 0/1/2.
    # Average relevance over tied scores before applying truncated discounts.
    n=len(gain)
    count=np.rint(w*n).astype(np.int16)
    assert np.all(count.sum(1)==n)
    dc=np.r_[0,np.cumsum(1/np.log2(np.arange(n)+2))]
    _,inv=np.unique(-score,return_inverse=True)
    order=np.argsort(inv,kind="stable")
    starts=np.r_[0,np.flatnonzero(np.diff(inv[order]))+1]
    num=np.add.reduceat(count[:,order],starts,axis=1,dtype=np.int32)
    rel=np.add.reduceat(count[:,order]*(gain[order]+1),starts,axis=1)
    means=rel/np.maximum(1,num)
    right=num.cumsum(1,dtype=np.int32)
    left=right-num
    pos=count@(gain==1)
    valid=count@(gain>=0)
    out=[]
    for b in budgets:
        k=n*b//100
        ideal=dc[np.minimum(k,pos)]+dc[np.minimum(k,valid)]
        actual=((dc[np.minimum(k,right)]-dc[np.minimum(k,left)])*means).sum(1)
        out.append(np.divide(actual,ideal,out=np.full_like(actual,np.nan),where=ideal>0))
    return np.stack(out)


def summary(rows,info,val,baseline):
    for j,b in enumerate([*e.B,0]):
        row=dict(info,budget=b)
        for tag,z in [("",val),("delta_",val-baseline)]:
            mat=z[j] if b else z.mean(0)
            for name,arr in zip(MET,mat):
                e.ci(row,tag+name,arr)
        row["valid_miss_reps"]=np.isfinite(val[0,3,1:]).sum()
        rows.append(row)


def run(independent=True):
    assert tokyo.digest(OUT/"frozen.json")==tokyo.LOCK and tokyo.digest(m.OUT/"frozen.json")==LOCK20
    current=json.loads((OUT/"frozen.json").read_text())["models"]
    original=json.loads((m.OUT/"frozen.json").read_text())["models"]
    kit,frames=prior.kitti()
    if independent:
        new,groups=tokyo.load()
    bank=e.data()
    settings,averages,cals,mcals,traces,contrasts=[],[],[],[],[],[]
    calls,scores={},{}
    for k in m.DEPTHS:
        values,cal={},{}
        d=bank[322,k]
        v=np.vstack([d[s][0] for s in e.VAL])
        for s in SCENES if independent else prior.SCENES:
            if s=="Tokyo":
                (x,a,b),w=new[k],site_weights(groups)
            elif s=="KITTI":
                (x,a,b),w=kit[k],prior.block_weights(frames)
            else:
                (x,a,b),w=d[s],e.weights(len(d[s][0]),2000+m.TARGETS.index(e.FAMILY[s]))
            key=f"{k}_{e.FAMILY.get(s,'KITTI')}"
            fit,model=current[key],original[key]
            assert fit["sources"]==model["sources"]
            assert all(t=="NL_train" or e.FAMILY[t]!=e.FAMILY.get(s,s) for t in fit["sources"])
            y=m.events(a,b)
            gain=y[:,0]-y[:,1]
            trace=pd.DataFrame(dict(scene=s,depth=k,i=np.arange(len(a)),first=a,full=b,
                                    correct=y[:,0],harm=y[:,1]))
            for method,series,p in predict(x,v,model,fit):
                raw,priority=map(np.stack,zip(*series))
                mask=np.vstack([e.decisions(r[None],budget,True)[0] for r,budget in zip(priority,e.B)])
                assert np.all(mask.sum(1)==len(a)*np.array(e.B)//100)
                calls[f"{k}_{s}_{method}"]=mask
                scores[f"{k}_{s}_{method}"]=raw
                if method.startswith("budget"):
                    quality=np.vstack([ndcg(w,gain,r,[budget]) for r,budget in zip(raw,e.B)])
                else:
                    quality=ndcg(w,gain,raw[0],e.B)
                val=np.concatenate([prior.measures(w,mask,a,b),quality[:,None]],axis=1)
                values[s,method]=val
                info=dict(depth=k,scene=s,method=method,n=len(a),corrections=y[:,0].sum(),harms=y[:,1].sum())
                summary(settings,info,val,values[s,"confidence"])
                if p is None:
                    continue
                for j,event in enumerate(prior.EVENT):
                    trace[f"{method}_{event}"]=p[:,j]
                    vec=prior.calibration(w,p[:,j],y[:,j])
                    cal[s,method,event]=vec
                    row=dict(info,event=event,unique=len(np.unique(p[:,j])),
                             mass_over_one_pct=100*np.mean(p.sum(1)>1+1e-10))
                    for label,arr in zip(("ece","brier","forecast","observed"),vec):
                        e.ci(row,label,arr)
                    cals.append(row)
            traces.append(trace)
            print(k,s,flush=True)
        for scope,names in SCOPE.items():
            if scope=="Tokyo" and not independent:
                continue
            avg={g:np.mean([values[s,g] for s in names],axis=0) for g in METHODS}
            for g in METHODS:
                info=dict(scope=scope,depth=k,method=g)
                summary(averages,info,avg[g],avg["confidence"])
                if g in CAL:
                    for event in prior.EVENT:
                        vec=np.mean([cal[s,g,event] for s in names],axis=0)
                        row=dict(info,event=event)
                        for label,arr in zip(("ece","brier","forecast","observed"),vec):
                            e.ci(row,label,arr)
                        e.ci(row,"delta_ece",vec[0]-np.mean([cal[s,"raw",event][0] for s in names],axis=0))
                        mcals.append(row)
            for g,ref in [("temperature","raw"),("positive","raw"),("isotonic","raw"),
                          ("budget","pair"),("hard","pair"),("budget_hard","budget"),("budget_hard","hard")]:
                summary(contrasts,dict(scope=scope,depth=k,method=g,reference=ref),avg[g],avg[ref])
    table=pd.DataFrame(settings)
    table["calls"]=np.where(table.budget>0,table.n*table.budget//100,np.nan)
    table["rate_pct"]=100*table.calls/table.n
    table.to_csv(OUT/"summary.csv",index=False)
    for label,rows in zip(["macro","calibration","calibration_macro","contrasts"],[averages,cals,mcals,contrasts]):
        pd.DataFrame(rows).to_csv(OUT/f"{label}.csv",index=False)
    pd.concat(traces).to_csv(OUT/"queries.csv.gz",index=False)
    np.savez_compressed(OUT/"calls.npz",**calls)
    np.savez_compressed(OUT/"scores.npz",**scores)
    print("settings",sum(table.budget>0),"decisions",int(table[table.budget>0].n.sum()))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
