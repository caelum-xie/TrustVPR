"""EXP-22 matched replay and simultaneous lower bounds over predeclared domains."""
import pandas as pd
from .exp22_model import (np,json,hashlib,threadpool_limits,OUT,PROTOCOL as P,METHODS,
                          prev,m,e,evidence,replay)
from . import exp22_model
from scipy.stats import rankdata

FAMILIES=P["families"]
SCOPE={"all":prev.SCENES,"nine":prev.SCENES[:-1],"external":prev.SCENES[2:],**FAMILIES}
SIGNS={"r1":1,"risk":-1,"miss_rate":-1,"ndcg":1}


def load():
    cfg=json.loads((OUT/"protocol.json").read_text())
    assert prev.tokyo.digest(prev.OUT/"frozen.json")==cfg["exp21"]
    assert prev.tokyo.digest(m.OUT/"frozen.json")==cfg["exp20"]
    assert prev.tokyo.digest(e.Path(exp22_model.__file__))==cfg["source"]
    models=json.loads((m.OUT/"frozen.json").read_text())["models"]
    fit=json.loads((prev.OUT/"frozen.json").read_text())["models"]
    params=np.load(OUT/"residuals.npz")
    for key in params.files:
        assert hashlib.sha256(params[key].tobytes()).hexdigest()==cfg["weights"][key]
    return models,fit,params


def streams():
    models,fits,params=load()
    kit,frames=prev.prior.kitti()
    new,groups=prev.tokyo.load()
    bank=e.data()
    for k in m.DEPTHS:
        d=bank[322,k]
        v=np.vstack([d[n][0] for n in e.VAL])
        for s in prev.SCENES:
            if s=="Tokyo":
                (x,a,b),w=new[k],prev.site_weights(groups)
            elif s=="KITTI":
                (x,a,b),w=kit[k],prev.prior.block_weights(frames)
            else:
                (x,a,b),w=d[s],e.weights(len(d[s][0]),2000+m.TARGETS.index(e.FAMILY[s]))
            key=f"{k}_{e.FAMILY.get(s,'KITTI')}"
            model=models[key]
            assert all(t=="NL_train" or e.FAMILY[t]!=e.FAMILY.get(s,s) for t in model["sources"])
            yield k,s,a,b,w,evidence(x,model,fits[key],params[key],v)


def scores(method,c,r,rank):
    if method=="pair":
        return r
    if method=="confidence":
        return c
    # Lexicographic ordering by realized priority, then confidence logit.
    return rankdata(rank)*2+rankdata(c)/len(c)


def infer(k,method,diffs,results,details,tag="fixed"):
    families={name:np.mean([diffs[s] for s in scenes],axis=0) for name,scenes in FAMILIES.items()}
    sets={"family":{n:v.mean(0) for n,v in families.items()},
          "scene":{s:v.mean(0) for s,v in diffs.items()},
          "cell":{f"{s}_{b}":v[j] for s,v in diffs.items() for j,b in enumerate(e.B)}}
    for split,units in sets.items():
        for metric,sign in SIGNS.items():
            if tag!="fixed" and metric!="r1":
                continue
            vals=sign*np.stack([v[prev.MET.index(metric)] for v in units.values()])
            point=vals[:,0]
            boot=vals[:,1:]
            ok=np.all(np.isfinite(boot),axis=0)
            boot=boot[:,ok]
            # Paired unstudentized max-error bands avoid division by zero for identical routes.
            crit=max(0.,np.quantile(np.max(boot-point[:,None],axis=0),.95))
            lower=point-crit
            marginal=np.quantile(boot,.05,axis=1)
            margins=P["ni_pp"] if metric=="r1" else [P["secondary_margins"][metric]]
            meta=dict(depth=k,method=method,replay=tag,level=split,metric=metric,
                      units=len(units),valid=int(ok.sum()),worst=list(units)[point.argmin()],
                      min_benefit=point.min(),sim_lower=lower.min(),critical=crit)
            for margin in margins:
                results.append(dict(**meta,margin=margin,pass_count=int((lower>-margin).sum()),
                                    noninferior=bool(lower.min()>-margin),
                                    iut_pass=bool(marginal.min()>-margin)))
            for i,name in enumerate(units):
                details.append(dict(depth=k,method=method,replay=tag,level=split,unit=name,metric=metric,
                                    benefit=point[i],sim_lower=lower[i],one_sided_low=marginal[i]))


def run():
    old=np.load(prev.OUT/"calls.npz")
    store,all_scores={},{}
    rows,macro,ni,details,trace,edits,contrasts=[],[],[],[],[],[],[]
    values={}
    for k,s,a,b,w,inputs in streams():
        c,r,cp,rp,lo=inputs
        gain=(b==0).astype(int)-(a==0)
        trace.append(pd.DataFrame(dict(depth=k,scene=s,i=np.arange(len(a)),early=a,full=b,
                        confidence=c,pair=r,prior_rank=cp,pair_rank=rp,lower=lo)))
        for method in METHODS:
            key=f"{k}_{s}_{method}"
            mask,rank,price,veto=[np.stack(v) for v in zip(*[replay(cp,rp,lo,t,method) for t in e.B])]
            if method in ("confidence","pair"):
                np.testing.assert_array_equal(mask,old[key])
            store[key]=mask
            base=store[f"{k}_{s}_confidence"]
            for j,t in enumerate(e.B):
                swap=int((mask[j]&~base[j]).sum())
                edits.append(dict(depth=k,scene=s,budget=t,method=method,swaps=swap,
                                worst_possible_pp=swap*100/len(a),changed_rank=int((rank[j]!=cp).sum()),
                                price_diverged=int((np.abs(price[j]-(1-t/100+.05*np.r_[0,np.cumsum(base[j][:-1]-t/100)]))>1e-8).sum()),
                                veto=int(veto[j].sum()),max_shift=abs(rank[j]-cp).max(),
                                positive_lcb_pct=100*(lo>0).mean()))
            raw=np.stack([scores(method,c,r,u) for u in rank])
            all_scores[key]=raw
            if np.all(raw==raw[0]):
                quality=prev.ndcg(w,gain,raw[0],e.B)
            else:
                quality=np.vstack([prev.ndcg(w,gain,u,[t]) for u,t in zip(raw,e.B)])
            val=np.concatenate([prev.prior.measures(w,mask,a,b),quality[:,None]],axis=1)
            values[s,method]=val
            prev.summary(rows,dict(depth=k,scene=s,method=method,n=len(a)),
                         val,values[s,"confidence"])
        print(k,s,flush=True)
        if s!="Tokyo":
            continue
        for scope,names in SCOPE.items():
            avg={g:np.mean([values[t,g] for t in names],axis=0) for g in METHODS}
            if scope=="all":
                fam={g:np.mean([np.mean([values[t,g] for t in names2],axis=0)
                              for names2 in FAMILIES.values()],axis=0) for g in METHODS}
                for g in METHODS:
                    prev.summary(macro,dict(depth=k,scope="six_equal",method=g),fam[g],fam["confidence"])
            for g in METHODS:
                prev.summary(macro,dict(depth=k,scope=scope,method=g),avg[g],avg["confidence"])
            for g,ref in [("bounded","pair"),("local","pair"),("lcb","bounded"),
                          ("joint","local"),("joint","lcb"),("guard","local"),("guard","joint")]:
                prev.summary(contrasts,dict(depth=k,scope=scope,method=g,reference=ref),avg[g],avg[ref])
        for g in METHODS[1:]:
            infer(k,g,{t:values[t,g]-values[t,"confidence"] for t in prev.SCENES},ni,details)
        values.clear()
    df=pd.DataFrame(rows)
    df["calls"]=np.where(df.budget>0,df.n*df.budget//100,np.nan)
    df["rate_pct"]=100*df.calls/df.n
    df.to_csv(OUT/"summary.csv",index=False)
    for label,data in zip(["macro","noninferiority","bounds","edits","contrasts"],[macro,ni,details,edits,contrasts]):
        pd.DataFrame(data).to_csv(OUT/f"{label}.csv",index=False)
    pd.concat(trace).to_csv(OUT/"queries.csv.gz",index=False)
    np.savez_compressed(OUT/"calls.npz",**store)
    np.savez_compressed(OUT/"scores.npz",**all_scores)
    print("settings",sum(df.budget>0),"decisions",int(df[df.budget>0].n.sum()))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
