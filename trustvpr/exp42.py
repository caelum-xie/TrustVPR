"""EXP-42. Frozen balanced5 search, grouped cross-fitting of the final ranker."""
import json
from pathlib import Path
from time import perf_counter_ns
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .exp40 import SCENES,OUT as SOURCE,B,sg,schedule,search,freeze
from .exp41_transfer import FAMILIES

OUT=Path("results/exp42")
METHODS=("fixed10","fixed8","dynamic","learned")
NAMES=("cosine","log_inliers","log_matches","fraction","log_inliers_x_fraction","cosine_x_fraction")
FOLD={s:name for name,group in FAMILIES.items() for s in group}


def features(c,f,m):
    v=np.log1p(f.astype(float))
    ratio=f/np.maximum(m,1)
    return np.column_stack([c,v,np.log1p(m.astype(float)),ratio,v*ratio,c*ratio])


def choose(method,c,f,m,coef,original):
    if method=="fixed10":
        return original,10.
    if method=="learned":
        scores=features(c,f,m)@coef
        weight=np.nan
    else:
        weight=8.
        if method=="dynamic":
            h=int(f.argmax())
            strength=f[h]/(f[h]+32.)
            purity=f[h]/max(1,m[h])
            weight=10.-6.*strength*purity
        scores=np.log1p(f.astype(float))+weight*c
    j=int(scores.argmax())
    return (j if f[j]>=8 and f[j]>=f[0]+3 else 0),weight


def load():
    freeze()
    p=pd.read_csv(SOURCE/"pairs.csv")
    log=pd.read_csv(SOURCE/"queries.csv")
    log=log[log.policy=="balanced5"]
    data={}
    for s in SCENES:
        z=log[(log.scene==s)&(log.budget==100)].sort_values("i")
        g=p[p.scene==s].sort_values(["i","rank"])
        n=len(z)
        np.testing.assert_array_equal(g.i,np.repeat(np.arange(n),10))
        np.testing.assert_array_equal(g["rank"],np.tile(np.arange(1,11),n))
        mat=lambda v:g[v].to_numpy().reshape(-1,10)
        a=dict(c=mat("cosine"),r=mat("ref_index"),f=mat("F"),m=mat("matches"),risk=mat("risk"),
               files=mat("ref_file"),queries=z.query_file.to_numpy(),k=z.pairs.to_numpy(),
               j=z.chosen_rank.to_numpy()-1,global_ms=z.global_ms.to_numpy(),
               local=z.local_ms.to_numpy(),search=z.decision_ms.to_numpy())
        np.testing.assert_array_equal(mat("query_file")[:,0],a["queries"])
        for i,k in enumerate(a["k"]):
            result=search(a["c"][i],zip(a["f"][i],a["m"][i]),"balanced5")
            assert result[:2]==(k,a["j"][i])
        data[s]=a
    return data,log


def fit(source):
    # Equal total weight per query with at least one positive and one negative.
    diffs,weights,margins=[],[],[]
    for a in source.values():
        margins.extend(a["c"][:,0]-a["c"][:,1])
        for i,k in enumerate(a["k"]):
            ok=a["risk"][i,:k]==0
            if ok.all() or not ok.any():continue
            x=features(a["c"][i,:k],a["f"][i,:k],a["m"][i,:k])
            d=(x[ok,None,:]-x[None,~ok,:]).reshape(-1,len(NAMES))
            diffs.append(d)
            weights.extend([1/len(d)]*len(d))
    d=np.vstack(diffs)
    sd=np.sqrt(np.average(d*d,axis=0,weights=weights)).clip(1e-6)
    X=np.vstack([d,-d])/sd
    y=np.repeat([1,0],len(d))
    clf=LogisticRegression(C=1,fit_intercept=False,max_iter=2000).fit(X,y,sample_weight=np.tile(weights,2)/2)
    cuts=sg.d.thresholds(np.array(margins)[:,None])
    return dict(scenes=list(source),training_queries=len(diffs),pairs=len(d),features=NAMES,
                coef=(clf.coef_[0]/sd).tolist(),cuts=[float(cuts[str(b)][0]) for b in B])


def benchmark(a,coef):
    n=len(a["k"])
    out={}
    for i,k in enumerate(a["k"]):
        args=(*(a[v][i,:k] for v in ("c","f","m")),coef,a["j"][i])
        values={method:choose(method,*args) for method in METHODS}
        elapsed={method:[] for method in METHODS[1:]}
        for rep in range(9):
            for t in range(3):
                method=METHODS[1+(rep+t+i)%3]
                start=perf_counter_ns()
                choose(method,*args)
                elapsed[method].append((perf_counter_ns()-start)/1e6)
        out[i]={method:(*values[method],0. if method=="fixed10" else float(np.median(elapsed[method]))) for method in METHODS}
    return out


def evaluate():
    OUT.mkdir(parents=True,exist_ok=True)
    data,log=load()
    models={name:fit({s:a for s,a in data.items() if s not in held}) for name,held in FAMILIES.items()}
    (OUT/"models.json").write_text(json.dumps(models,indent=2))
    rows,check=[],[]
    for s,a in data.items():
        fold=FOLD[s]
        params=models[fold]
        assert set(params["scenes"]).isdisjoint(FAMILIES[fold])
        scored=benchmark(a,np.array(params["coef"]))
        for b in (*B,100):
            gate="margin" if b<100 else "all"
            routes=list(schedule(a,{},dict(margin=np.array(params["cuts"])),gate,b))
            old=log[(log.scene==s)&(log.budget==b)].sort_values("i")
            assert sum(int(x[0]) for x in routes)==len(routes)*b//100
            for i,(call,priority,price,gate_ms) in enumerate(routes):
                k=a["k"][i] if call else 0
                orig=a["j"][i] if call else 0
                base=a["risk"][i,0]
                ref=a["risk"][i,orig]
                for method in METHODS:
                    choice,w,extra=scored[i][method]
                    j=choice if call else 0
                    risk=a["risk"][i,j]
                    net=int(base>0)-int(risk>0)
                    total=a["global_ms"][i]+gate_ms+(a["local"][i]+extra if call else 0.)
                    rows.append(dict(scene=s,fold=fold,budget=b,method=method,i=i,query_file=a["queries"][i],
                        call=call,price=price,priority=priority,pairs=k,chosen_rank=j+1,chosen_file=a["files"][i,j],
                        weight=w if call else np.nan,base_risk=base,risk=risk,hit=risk==0,net=net,
                        corrected=net==1,harmed=net==-1,improved=ref>0 and risk==0,worsened=ref==0 and risk>0,
                        changed=j!=orig,global_ms=a["global_ms"][i],gate_ms=gate_ms,
                        local_ms=a["local"][i] if call else 0.,fusion_ms=extra if call else 0.,total_ms=total))
                    prev=old.call.iat[i]
                    oldj=choice if prev else 0
                    if method=="fixed10":
                        assert oldj+1==old.chosen_rank.iat[i] and (a["k"][i] if prev else 0)==old.pairs.iat[i]
                    check.append((s,b,method,i,call!=prev,a["risk"][i,oldj],old.risk.iat[i]))
    q=pd.DataFrame(rows)
    assert len(q)==2556*40 and not q.duplicated(["scene","budget","method","i"]).any()
    assert (q.chosen_rank<=q.pairs.clip(lower=1)).all()
    assert (q.groupby(["scene","budget","i"]).pairs.nunique()==1).all()
    q.to_csv(OUT/"queries.csv",index=False)
    q[q.changed].to_csv(OUT/"changes.csv",index=False)
    prev=pd.DataFrame(check,columns=["scene","budget","method","i","call_changed","risk","old_risk"])
    prev["r1"]=100*(prev.risk==0)
    prev["delta_pp"]=prev.r1-100*(prev.old_risk==0)
    grouped=prev.groupby(["scene","budget","method"]).agg({"r1":"mean","risk":"mean","delta_pp":"mean","call_changed":"sum"}).reset_index()
    grouped.to_csv(OUT/"exp40_routes.csv",index=False)
    print(len(q))


if __name__=="__main__":
    with threadpool_limits(1):evaluate()
