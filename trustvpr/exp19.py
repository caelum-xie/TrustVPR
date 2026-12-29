"""EXP-19 matched-budget crossed interventions and target-family excluded supervision."""
from functools import cache
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .deploy_report import N,B,decisions
from . import robust_rank as rr

OUT = Path("results/exp19")
RAW = Path("results/exit18/run18")
GATES = ("confidence","within_gain","within_multi")
VAL = ("val_NL1","val_NL2")
FAMILY = {s:("Oxford" if s.startswith("Oxford") else s[:2] if s!="Corridor" else s) for s in N}
MODES = ("original","stop","balanced","multi")
RANK = np.array(B)/100
MET = ("r1","risk","miss_pp","miss_rate")
REPS = 2000


@cache
def old_gate():
    return json.loads(Path("results/independent/locked.json").read_text())["trained"]


@cache
def new_gates():
    return json.loads((RAW/"gates.json").read_text())["trained"]


def data():
    z = np.load(OUT/"features.npz")
    assert str(z["head_sha"])==hashlib.sha256((RAW/"heads.pt").read_bytes()).hexdigest()
    with ZipFile("data/deploy17/frames.zip") as f:
        scenes = json.loads(f.read("config.json"))["scenes"]
    result = {}
    for res in (140,322):
        for k in ((0,10) if res==140 else (0,6,8,10)):
            block = {}
            for s,(ref,q) in scenes.items():
                p = f"{res}_{s}_"
                ids = np.array([r[2] for r in ref])
                loc = np.array([r[2] for r in q])
                def error(pred):
                    err = np.linalg.norm(ids[pred.astype(int)]-loc,axis=1)
                    lim = [25,50,200] if s.startswith("Oxford") else [2,5,20]
                    return np.array([0,1,3,10])[np.searchsorted(lim,err)]
                a = z[p+str(k)]
                block[s] = (a[:,1:].astype(float),error(a[:,0]),error(z[p+"full"]))
            result[res,k] = block
    return result


def oof(k):
    z = np.load(RAW/f"oof{k}.npz")
    a,b = [np.array([0,1,3,10])[np.searchsorted([2,5,20],z[key])] for key in ("early","full")]
    return z["features"].astype(float),a,b


def labels(a,b):
    gain = (b==0).astype(int)-(a==0).astype(int)
    return (a>0).astype(int),gain,10*gain+a-b


def fit(k,block,mode,target,stop):
    base = new_gates()[str(k)]
    if mode=="original":
        return base
    external = [s for s in N if mode=="multi" and FAMILY[s] not in ("NL",target)]
    assert all(FAMILY[s]!=target for s in external)
    train = [oof(k)]+[block[s] for s in external]
    x,a,b = (np.concatenate(v) for v in zip(*train))
    x = (x-base["center"])/base["scale"]
    sources = np.concatenate([np.repeat(f,len(t[0])) for f,t in zip(["NL"],train[:1])]+
                             [np.repeat(FAMILY[s],len(block[s][0])) for s in external])
    y = labels(a,b)
    models = {}
    for col,g in enumerate(GATES):
        if not col:
            u,v=x,y[0]
            l=r=np.arange(len(x))
        else:
            l,r = rr.sample_pairs(x[:2040],y[col][:2040],"within")
            rng = np.random.default_rng(1901)
            start = 2040
            for s in external:
                end = start+len(block[s][0])
                t = y[col][start:end]
                i,j = np.where(t[:,None]>t[None,:])
                sel = rng.choice(len(i),min(len(i),4096),replace=False)
                l,r = np.r_[l,start+i[sel]],np.r_[r,start+j[sel]]
                start=end
            diff=x[l]-x[r]
            u,v = np.vstack([diff,-diff]),np.repeat([1,0],len(l))
        if mode=="stop":
            w = np.where(stop[l]|stop[r],.1,1.)
        elif mode=="balanced":
            # Equal mass per occupied pair of contiguous 68-position segments.
            ids = (l//68)*30+r//68
            w = 1/np.bincount(ids)[ids]
        else:
            assert np.all(sources[l]==sources[r])
            _,ids,num = np.unique(sources[l],return_inverse=True,return_counts=True)
            w = 1/num[ids]
        if col:
            w = np.tile(w,2)
        # Maintain the original total training weight and regularization strength.
        mass = 2040 if not col else 2*len(rr.sample_pairs(x[:2040],y[col][:2040],"within")[0])
        models[g] = rr.cg.fit(u,v,w*(mass/w.sum()))
    return dict(center=base["center"],scale=base["scale"],models=models,external=external)


def priorities(model,block,s):
    val = np.vstack([block[n][0] for n in VAL])
    x = block[s][0]
    ranks = {}
    for g,m in model["models"].items():
        def score(f):
            return ((f-model["center"])/model["scale"])@np.array(m["w"][0])+m["bias"][0]
        a = np.sort(-score(val))
        r = np.searchsorted(a,-score(val),side="right")
        cuts = -a[np.percentile(r,B,method="higher")[::-1]-1]
        ranks[g] = np.interp(score(x),cuts,RANK,left=0,right=1)
    return ranks


def route(rank):
    return np.stack([decisions(rank[None,:],b,True)[0] for b in B])


def interventions(blocks,stop):
    frozen = {}
    for s in N:
        for res in (140,322):
            for k in (0,10):
                for gate_res,model in [(140,old_gate()),(322,new_gates()["10"])]:
                    block = blocks[res,k]
                    for g,r in priorities(model,block,s).items():
                        yield ("factor",10,res,k,gate_res,"original",s,g,False),route(r),0.
        for k in (6,8,10):
            block = blocks[322,k]
            for mode in MODES:
                target = FAMILY[s] if mode=="multi" else "all"
                key = f"{k}_{mode}_{target}"
                if key not in frozen:
                    frozen[key] = fit(k,block,mode,target,stop)
                ranks = priorities(frozen[key],block,s)
                for g,r in ranks.items():
                    yield ("train",k,322,k,322,mode,s,g,False),route(r),0.
                    if g!="confidence":
                        # Two validation deciles of disagreement trigger confidence fallback.
                        c = ranks["confidence"]
                        flag = abs(c-r)>.20+1e-12
                        yield ("train",k,322,k,322,mode,s,g,True),route(np.where(flag,c,r)),100*flag.mean()
    (OUT/"models.json").write_text(json.dumps(frozen,indent=2))


def weights(n,seed):
    rng = np.random.default_rng(seed)
    start = rng.integers(n,size=(REPS,(n+19)//20,1))
    ix = ((start+np.arange(20))%n).reshape(REPS,-1)[:,:n]
    return np.vstack([np.ones(n),np.stack([np.bincount(r,minlength=n) for r in ix])])/n


def ci(row,name,v):
    row[name] = v[0]
    good = v[1:][np.isfinite(v[1:])]
    row[name+"_lo"],row[name+"_hi"] = np.percentile(good,[2.5,97.5]) if len(good) else (np.nan,np.nan)


def run():
    blocks = data()
    motion = pd.read_csv(OUT/"motion.csv").stop.to_numpy()
    stop = np.repeat(motion.reshape(3,1,340),2,axis=1).ravel()
    ws = {s:weights(n,1900+list(dict.fromkeys(FAMILY.values())).index(FAMILY[s])) for s,n in N.items()}
    records,store,macro,base = [],{}, {},{}
    columns = ["study","depth","input","head_key","gate_training","supervision","scene","gate","fallback"]
    for j,(key,masks,usage) in enumerate(interventions(blocks,stop)):
        study,k,res,h,t,mode,s,g,fb = key
        _,a,b = blocks[res,h][s]
        err = np.where(masks,b,a)
        possible = (a>0)&(b==0)
        missed = (~masks)&possible
        assert np.all(masks.sum(1)==len(a)*np.array(B)//100)
        w = ws[s]
        den = w@possible
        val = np.stack([100*((err==0)@w.T),err@w.T,100*(missed@w.T)],1)
        cond = np.divide(val[:,2],den,out=np.full_like(val[:,2],np.nan),where=den>0)
        val = np.concatenate([val,cond[:,None,:]],axis=1)
        if g=="confidence":
            ref = val
            if mode=="original":
                base[study,k,res,h,t,s] = val
        baseline = base[study,k,res,h,t,s]
        delta = val-ref
        for i,budget in enumerate(B):
            row = dict(zip(columns,key),budget=budget,run=j,head_training=140 if h==0 else 322,
                       rate=100*masks[i].mean(),fallback_pct=usage,correctable=int(possible.sum()),
                       missed=int(missed[i].sum()),valid_boot=int(np.isfinite(cond[i,1:]).sum()))
            for m,name in enumerate(MET):
                ci(row,name,val[i,m])
                ci(row,"vs_conf_"+name,delta[i,m])
            records.append(row)
        store[str(j)] = masks
        mk = key[:6]+key[7:]
        macro.setdefault(mk,[]).append((val,delta,val-baseline,usage))
    np.savez_compressed(OUT/"calls.npz",**store)
    pd.DataFrame(records).to_csv(OUT/"summary.csv",index=False)
    rows,ext = [],[]
    for key,parts in macro.items():
        assert len(parts)==8
        val,diff,orig,usage = [np.nanmean(v,axis=0) for v in zip(*parts)]
        item = dict(zip(columns[:6]+columns[7:],key))
        for label,mat in zip(["","vs_conf_","vs_original_conf_"],zip(*parts[2:])):
            ext_values = np.nanmean(mat,axis=0).mean(0)
            for m,name in enumerate(MET):
                ci(item,label+name,ext_values[m])
        ext.append(item)
        for i in [*range(9),-1]:
            row = dict(zip(columns[:6]+columns[7:],key),budget=B[i] if i>=0 else 0,
                       fallback_pct=usage,head_training=140 if key[3]==0 else 322)
            for label,mat in [("",val),("vs_conf_",diff),("vs_original_conf_",orig)]:
                z = mat[i] if i>=0 else mat.mean(0)
                for m,name in enumerate(MET):
                    ci(row,label+name,z[m])
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT/"macro.csv",index=False)
    pd.DataFrame(ext).to_csv(OUT/"external.csv",index=False)
    np.savez_compressed(OUT/"paired_samples.npz",**{str(i):np.mean([p[0][:,:3].mean(0) for p in parts],0)
                      for i,parts in enumerate(macro.values())})
    print(len(records),len(rows))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
