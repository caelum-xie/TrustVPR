"""Cross-fitted, bounded spatial corrections on frozen EXP-42 balanced5 lists."""
from time import perf_counter_ns as ns
import json
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
from .exp42 import FOLD,FAMILIES,SCENES,OUT as PRIOR
from .exp43_cache import OUT

FEATURES=("coverage","entropy","p90_px","repeat")
METHODS=("fixed8","dynamic","spatial","guard","no_texture","no_coverage","no_entropy","no_residual","heuristic")
OMIT={"no_coverage":0,"no_entropy":1,"no_residual":2,"no_texture":3}
KEY=["scene","i"]


def transform(x):
    return np.column_stack((np.sqrt(x[:,0]),x[:,1],-x[:,2]/3,-x[:,3]))


def train(examples,omit=None):
    # Each query with both labels has unit mass. Keep the fixed8 score as a prior.
    diff,offset,weights=[],[],[]
    for a in examples:
        ids=a["ids"]
        ok=a["risk"][ids]==0
        if not ok.any() or ok.all():continue
        x=transform(a["x"])
        score=a["score"][ids]
        d=(x[ok,None,:]-x[None,~ok,:]).reshape(-1,4)
        delta=(score[ok,None]-score[None,~ok]).ravel()
        diff.extend(d)
        offset.extend(delta)
        weights.extend([1/len(d)]*len(d))
    X=np.array(diff)
    base=np.asarray(offset)
    w=np.array(weights)
    if omit is not None:X[:,omit]=0
    def loss(beta):
        z=4*(base+X@beta)
        return w@np.logaddexp(0,-z)+2*(beta@beta),-4*X.T@(w*expit(-z))+4*beta
    result=minimize(loss,np.zeros(4),jac=True,method="L-BFGS-B",bounds=[(0.,1.)]*4)
    if not result.success:raise RuntimeError(result.message)
    return dict(beta=result.x.tolist(),pairs=len(w),queries=round(sum(weights)))


def decide(a,method,beta):
    ids=a["ids"]
    scores=a["score"].copy()
    x=transform(a["x"])
    correction=np.clip((x-x[0])@beta,-.35,.35)
    scores[ids]+=correction
    j=int(scores.argmax())
    if j not in ids:j=0
    if method=="guard":
        return a["fixed8"] if j==a["fixed8"] else 0
    return j


def build():
    p=pd.read_csv("results/exp40/pairs.csv").sort_values(KEY+["rank"])
    z=pd.read_csv(OUT/"spatial.csv")
    p=p.merge(z[KEY+["rank",*FEATURES,"geometry_ms","texture_ms","reconstruction_ms"]],
              on=KEY+["rank"],how="left",validate="1:1")
    prior=pd.read_csv(PRIOR/"queries.csv")
    prior=prior[prior.method.isin(["fixed8","dynamic"])].copy()
    full=prior[(prior.budget==100)&(prior.method=="fixed8")].set_index(KEY)
    lists={}
    for key,g in p.groupby(KEY):
        r=full.loc[key]
        g=g.iloc[:int(r.pairs)]
        f=g.F.to_numpy()
        score=np.log1p(f.astype(float))+8*g.cosine.to_numpy()
        ids=np.r_[0,np.flatnonzero((f>=8)&(f>=f[0]+3))]
        j=int(score.argmax())
        assert (j if j in ids else 0)==r.chosen_rank-1
        u=g.iloc[ids]
        if len(ids)>1:assert u[list(FEATURES)].notna().all().all()
        lists[key]=dict(ids=ids,x=u[list(FEATURES)].to_numpy(),score=score,fixed8=r.chosen_rank-1,
                        risk=g.risk.to_numpy(),files=g.ref_file.to_numpy(),k=len(g),
                        geometry=u.geometry_ms.sum(),texture=u.texture_ms.sum(),refit=u.reconstruction_ms.sum())
    return lists,prior


def main():
    lists,prior=build()
    models={}
    for fold,held in FAMILIES.items():
        source=[a for (s,i),a in lists.items() if s not in held and len(a["ids"])>1]
        models[fold]={"spatial":train(source),**{m:train(source,j) for m,j in OMIT.items()}}
        models[fold]["guard"]=models[fold]["spatial"]
        models[fold]["heuristic"]=dict(beta=[.25,.25,.25,.25])
        models[fold]["source"]=[s for s in SCENES if s not in held]
    (OUT/"models.json").write_text(json.dumps(models,indent=2))
    outcomes={}
    for (s,i),a in lists.items():
        for method in METHODS[2:]:
            if len(a["ids"])==1 or (method=="guard" and a["fixed8"]==0):
                outcomes[s,i,method]=(a["fixed8"],0.,0.,0.,0.)
                continue
            beta=np.array(models[FOLD[s]][method]["beta"])
            j=decide(a,method,beta)
            times=[]
            for _ in range(7):
                t=ns()
                decide(a,method,beta)
                times.append((ns()-t)/1e6)
            outcomes[s,i,method]=(j,a["geometry"],0. if method=="no_texture" else a["texture"],
                                   np.median(times),a["refit"])
    ref=prior[prior.method=="fixed8"].copy().reset_index(drop=True)
    logs=[]
    for method in METHODS:
        g=prior[prior.method==method].copy().reset_index(drop=True) if method=="dynamic" else ref.copy()
        assert (g[KEY+["budget","pairs"]]==ref[KEY+["budget","pairs"]]).all().all()
        g["method"]=method
        for k in ("geometry_ms","texture_ms","adjust_ms","refit_ms"):g[k]=0.
        if method not in METHODS[:2]:
            values=[]
            for v in ref.itertuples():
                a=lists[v.scene,v.i]
                if v.call:
                    j,geom,texture,extra,refit=outcomes[v.scene,v.i,method]
                else:j,geom,texture,extra,refit=0,0.,0.,0.,0.
                values.append((j+1,a["files"][j],a["risk"][j],geom,texture,extra,refit))
            cols=["chosen_rank","chosen_file","risk","geometry_ms","texture_ms","adjust_ms","refit_ms"]
            g[cols]=pd.DataFrame(values,columns=cols)
            add=g.geometry_ms+g.texture_ms+g.adjust_ms
            g["total_ms"]+=add
            g["fusion_ms"]+=add
        g["hit"]=g.risk==0
        g["corrected"]=g.hit&(g.base_risk>0)
        g["harmed"]=~g.hit&(g.base_risk==0)
        g["net"]=g.corrected.astype(int)-g.harmed
        g["improved"]=g.hit&~ref.hit
        g["worsened"]=~g.hit&ref.hit
        g["changed"]=g.chosen_rank!=ref.chosen_rank
        g["saved_harm"]=ref.harmed&~g.harmed
        g["new_harm"]=~ref.harmed&g.harmed
        g["lost_fix"]=ref.corrected&~g.corrected
        g["new_fix"]=~ref.corrected&g.corrected
        g["extra_ms"]=g.total_ms-ref.total_ms
        g["recompute_ms"]=g.total_ms+g.refit_ms
        logs.append(g)
    q=pd.concat(logs,ignore_index=True)
    assert len(q)==2556*10*len(METHODS)
    assert (q.chosen_rank<=q.pairs.clip(lower=1)).all()
    assert np.allclose(q.total_ms,q.global_ms+q.gate_ms+q.local_ms+q.fusion_ms)
    q.to_csv(OUT/"queries.csv",index=False)
    q[q.changed].to_csv(OUT/"changes.csv",index=False)
    print(q[q.budget==70].groupby("method")[["corrected","harmed","saved_harm","new_harm","lost_fix","new_fix"]].sum())


if __name__=="__main__":
    with threadpool_limits(1):main()
