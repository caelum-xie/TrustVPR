"""Equal-scene aggregation and paired ablations for EXP-28."""
import json
import numpy as np
import pandas as pd
from .exp28_eval import W,POLICIES,ORACLE,ROUTE,CLASS,OUT,CACHE,TAGS,prev,e,REPS
from .exp28_features import GROUPS
from .exp28_classify import div

ALL = (*POLICIES,ORACLE)
SCENES = tuple(prev.SCENES)
SCOPES = {"all":SCENES,"independent":("KITTI","Tokyo"),"legacy":SCENES[:-2]}
COMPS = [("DCXL","F0"),("tree_DCXL","tree_F0"),("refit_F0","F0"),
         ("tree_F0","F0"),("DCXL","refit_F0")]
for name in GROUPS:
    COMPS += [(name,"F0"),("DCXL","DCXL".replace(name,""))]


def reduce_route(z,init,count):
    # Input sums over numerator metrics within eligible streams.
    r1 = z[:,0]/count
    return np.stack((r1,z[:,1]/count,z[:,2],z[:,3],z[:,4],
                     div(z[:,3]*100,z[:,2]),div(z[:,4]*100,z[:,2]),
                     r1[-1]-r1,r1-init/count),axis=1)


def rows(info,tags,names,values,baseline):
    j = tags.index(baseline)
    both = np.concatenate([values,values-values[j]],axis=1)
    keys = (*names,*("delta_"+n for n in names))
    yield from intervals(info,tags,keys,both)


def intervals(info,tags,keys,arr):
    point = arr[:,:,0]
    flat = arr[:,:,1:].reshape(-1,REPS)
    use = np.isfinite(flat)
    count = use.sum(1)
    ok = count==REPS
    lo,hi = np.full((2,len(flat)),np.nan)
    if ok.any():
        lo[ok],hi[ok] = np.percentile(flat[ok],[2.5,97.5],axis=1)
    for i in np.flatnonzero((count>0)&~ok):
        lo[i],hi[i] = np.percentile(flat[i,use[i]],[2.5,97.5])
    for i,tag in enumerate(tags):
        rec = dict(**info,method=tag)
        for k,key in enumerate(keys):
            idx = i*len(keys)+k
            v = point[i,k]
            rec[key] = v
            rec[key+"_lo"] = lo[idx] if np.isfinite(v) else np.nan
            rec[key+"_hi"] = hi[idx] if np.isfinite(v) else np.nan
            if key in ("auc","add_rate","delta_add_rate"):
                rec[key+"_valid"] = count[idx]
        yield rec


def contrast(info,cls,route):
    keys = (*CLASS,*ROUTE)
    pairs = []
    for tag,ref in COMPS:
        i,j = TAGS.index(tag),TAGS.index(ref)
        pairs.append(np.vstack([cls[i]-cls[j],route[i]-route[j]]))
    comps = COMPS+[("F0_newrisk","F0"),("DCXL_newrisk","DCXL"),("DCXL_newrisk","F0_newrisk"),("DCXL_newrisk","F0")]
    for tag,ref in comps[len(COMPS):]:
        pairs.append(np.vstack([np.full_like(cls[0],np.nan),route[ALL.index(tag)]-route[ALL.index(ref)]]))
    for row,(tag,ref) in zip(intervals(info,[t for t,r in comps],keys,np.stack(pairs)),comps):
        row["reference"] = ref
        yield row


def class_mean(arr,axis=0):
    return div(np.nansum(arr,axis=axis),np.isfinite(arr).sum(axis=axis))


def main():
    class_rows,route_rows,checks,overall = [],[],[],{}
    candidates = pd.read_csv(OUT/"candidates.csv")
    z = pd.read_csv("results/exp22/queries.csv.gz")
    initial = np.load("results/exp22/calls.npz")
    from .exp22_replay import indices,e as engine
    for scene in SCENES:
        print(scene,flush=True)
        data = np.load(CACHE/f"eval_{scene}.npz")
        cv,rv = data["classes"],data["outcomes"]
        df = z[(z.depth==10)&(z.scene==scene)]
        idx = indices(scene,len(df))[:REPS+1]
        cp = df.prior_rank.values[idx]
        init = []
        for b in e.B:
            mask = engine.decisions(cp,b,True)
            np.testing.assert_array_equal(mask[0],initial[f"10_{scene}_confidence"][e.B.index(b)])
            init.append((np.where(mask,df.full.values[idx],df.early.values[idx])==0).mean(1)*100)
        init = np.stack(init)
        assert np.max(np.abs(rv[:,:, :,0]-init[None,:,None,:]))<=2+1e-9
        for wi,w in enumerate(W):
            for bi,b in enumerate((*e.B,0)):
                vv = rv[wi,bi] if b else rv[wi].sum(0)
                start = init[bi] if b else init.sum(0)
                vals = reduce_route(vv,start,1 if b else 9)
                info = dict(scope=scene,window=w,budget=b)
                route_rows.extend(rows(info,ALL,ROUTE,vals,"F0"))
                class_rows.extend(rows(info,TAGS,CLASS,cv[wi,bi],"F0"))
                if not b:
                    checks.extend(contrast(info,cv[wi,bi],vals))
        info = dict(scope=scene,window=0,budget=0)
        pooled_r = reduce_route(rv.sum((0,1)),init.sum(0)*3,27)
        pooled_c = class_mean(cv[:,9])
        checks.extend(contrast(info,pooled_c,pooled_r))
        route_rows.extend(rows(info,ALL,ROUTE,pooled_r,"F0"))
        class_rows.extend(rows(info,TAGS,CLASS,pooled_c,"F0"))
        for scope,subset in SCOPES.items():
            if scene not in subset:
                continue
            if scope not in overall:
                overall[scope] = [np.zeros_like(cv),np.zeros_like(cv,dtype=np.int16),
                                  np.zeros_like(rv),np.zeros_like(init)]
            acc = overall[scope]
            acc[0] += np.nan_to_num(cv)
            acc[1] += np.isfinite(cv)
            acc[2] += rv
            acc[3] += init
    for scope,(sums,nvalid,r,init) in overall.items():
        cl = div(sums,nvalid)
        for wi,w in enumerate((*W,0)):
            for bi,b in enumerate((*e.B,0)):
                if not w and b:
                    continue
                if w:
                    cval = cl[wi,bi]
                    v = r[wi,bi] if b else r[wi].sum(0)
                    v0 = init[bi] if b else init.sum(0)
                else:
                    cval = class_mean(cl[:,9])
                    v = r.sum((0,1))
                    v0 = init.sum(0)*3
                vals = reduce_route(v,v0,len(SCOPES[scope])*(1 if b else 9)*(1 if w else 3))
                info = dict(scope=scope,window=w,budget=b)
                route_rows.extend(rows(info,ALL,ROUTE,vals,"F0"))
                class_rows.extend(rows(info,TAGS,CLASS,cval,"F0"))
                if not b:
                    checks.extend(contrast(info,cval,vals))
    rt,ct,ab = map(pd.DataFrame,(route_rows,class_rows,checks))
    rt.to_csv(OUT/"routing.csv",index=False)
    ct.to_csv(OUT/"classification.csv",index=False)
    ab.to_csv(OUT/"ablation.csv",index=False)
    keys = ["scope","window","budget","method"]
    merged = rt[(rt.scope=="all")&(rt.budget==0)].merge(ct,on=keys,how="left",validate="one_to_one")
    merged.to_csv(OUT/"main.csv",index=False)
    orig = pd.read_csv("results/exp26/summary.csv").query("interval==20 and method=='cost'")
    baseline = rt[(rt.method=="F0")&rt.scope.isin(SCENES)&(rt.budget>0)]
    assert len(baseline)==270
    both = baseline.merge(orig,left_on=["scope","window","budget"],right_on=["scene","window","budget"],validate="one_to_one")
    assert len(both)==270
    for met in ("r1","risk","swaps","harm_rate"):
        for suffix in ("","_lo","_hi"):
            k = met+suffix
            np.testing.assert_allclose(both[k+"_x"],both[k+"_y"],equal_nan=True,atol=1e-8)
    cost = ct[(ct.method=="F0")&ct.scope.isin(SCENES)&(ct.budget>0)]
    assert cost.auc.isna().sum()==(candidates.positive==0).sum()
    (OUT/"audit.json").write_text(json.dumps(dict(checked=len(both),reps=REPS,
        comparisons=len(COMPS)+4,tags=ALL,classification_rows=len(ct),routing_rows=len(rt),
        no_positive=int((candidates.positive==0).sum()),worst_pp=float(rt.vs_base.min())),indent=2))


if __name__=="__main__":
    main()
