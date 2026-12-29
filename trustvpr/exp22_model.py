"""EXP-22. Predeclared constrained updates to the EXP-21 confidence ordering."""
from pathlib import Path
import hashlib
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import exp21_eval as prev
from .exp21_model import e,m,priority

OUT=Path("results/exp22")
METHODS=("confidence","pair","bounded","local","lcb","joint","guard")
PROTOCOL=dict(primary="L10 joint vs confidence, six families, equal budget and within-family scene weights",
    families=dict(Nordland=["NL1","NL2"],Gardens=["GP1","GP2","GP3"],Corridor=["Corridor"],
                  Oxford=["Oxford_Night","Oxford_Day"],KITTI=["KITTI"],Tokyo=["Tokyo"]),
    cap=.05,window=.10,swap_pct=1,bootstrap=2000,lower_tail=.05,seed=2201,
    ni_pp=[.5,1,2],primary_margin_pp=1,
    secondary_margins=dict(risk=.05,miss_rate=2,ndcg=.01),
    lcb="5th percentile of directional expected gain residual from 1000 source and segment bootstrap fits",
    joint="cap + local window + LCB",guard="cap + local window + immutable shadow quota swap bound",
    inference="one-sided paired 95% max-error lower band over families; repeat separately over 10 scenes and 90 cells",
    preserve="positive mean recall change vs confidence and noninferior across six families",
    ordering="NDCG of realized scores with original logit breaking equal percentiles, not an offline controller")


def bootstrap_ridge(k,model,block):
    # Reuse only the source domains from the frozen model. Form paired 20-position
    # blocks for Nordland directions and separate blocks per external sequence.
    sets=[e.oof(k)]+[block[s] for s in model["sources"][1:]]
    names=["NL"]+[e.FAMILY[s] for s in model["sources"][1:]]
    x,a,b=(np.concatenate(c) for c in zip(*sets))
    x=(x-model["center"])/model["scale"]
    c=m.score(x,model["models"]["confidence"])
    design=np.column_stack([np.ones(len(c)),c,x])
    y=(b==0).astype(float)-(a==0)
    groups=[]
    start=0
    for ix,(xx,_,_) in enumerate(sets):
        if ix==0:
            g=np.repeat(np.arange(3),680)*17+(np.arange(2040)%340)//20
        else:
            g=np.arange(len(xx))//20
        groups.append(g+start)
        start+=g.max()+1
    group=np.concatenate(groups)
    domain=np.concatenate([np.repeat(d,len(t[0])) for d,t in zip(names,sets)])
    stats=[]
    for d in np.unique(domain):
        items=[]
        for i in np.unique(group[domain==d]):
            idx=group==i
            t=design[idx]
            items.append(np.c_[t.T@t,t.T@y[idx],np.full(t.shape[1],idx.sum())])
        stats.append(np.stack(items))
    rng=np.random.default_rng(PROTOCOL["seed"]+k)
    reps=1000
    agg=np.zeros((reps,design.shape[1],design.shape[1]+2))
    multiplicity=rng.multinomial(len(stats),np.ones(len(stats))/len(stats),size=reps)
    for j,ss in enumerate(stats):
        cnt=rng.multinomial(len(ss),np.ones(len(ss))/len(ss),size=reps)
        draws=(cnt@ss.reshape(len(ss),-1)).reshape(reps,*ss.shape[1:])
        agg+=draws/draws[:,:,-1:]*multiplicity[:,j,None,None]/len(stats)
    xx=agg[:,:,:-2]
    xy=agg[:,:,-2]
    def solve(p):
        reg=np.eye(p)*.05
        reg[0,0]=0
        return np.linalg.solve(xx[:,:p,:p]+reg,xy[:,:p,None])[:,:,0]
    coef=solve(design.shape[1])
    coef[:,:2]-=solve(2)
    return coef


def evidence(x,model,fit,coef,val):
    x,v=[(z-model["center"])/model["scale"] for z in (x,val)]
    c,cv=[m.score(t,model["models"]["confidence"]) for t in (x,v)]
    direction=fit["rank"]["pair"]["0"]
    r=c+x@direction
    cp,rp=priority(c,cv),priority(r,cv+v@direction)
    residual=np.column_stack([np.ones(len(x)),c,x])@coef.T
    lower=np.quantile(residual*np.sign(rp-cp)[:,None],.05,axis=1)
    return c,r,cp,rp,lower


def replay(cp,rp,lower,b,method):
    n=len(cp)
    shadow=e.decisions(cp[None,:],b,True)[0]
    price=1-b/100
    left=n*b//100
    limit=n*PROTOCOL["swap_pct"]//100
    mask=np.zeros(n,bool)
    rank=np.empty(n)
    costs=np.empty(n)
    veto=np.zeros(n,bool)
    extra=removed=0
    for i,(c,r,lo) in enumerate(zip(cp,rp,lower)):
        costs[i]=price
        shift=r-c
        if method=="confidence":
            shift=0.
        if method in ("bounded","lcb","joint","guard"):
            shift=np.clip(shift,-PROTOCOL["cap"],PROTOCOL["cap"])
        if method in ("local","joint","guard") and abs(c-price)>PROTOCOL["window"]:
            shift=0.
        if method in ("lcb","joint") and lo<=0:
            shift=0.
        rank[i]=r if method=="pair" else c+shift
        choice=bool(left and (rank[i]>=price or left==n-i))
        if method=="guard" and choice!=shadow[i]:
            if (choice and extra==limit) or (not choice and removed==limit):
                choice=bool(shadow[i])
                veto[i]=True
        if choice!=shadow[i]:
            if choice:
                extra+=1
            else:
                removed+=1
        mask[i]=choice
        left-=int(choice)
        price+=.05*(int(choice)-b/100)
    assert left==0 and extra==removed
    if method=="guard":
        assert extra<=limit
    return mask,rank,costs,veto


def freeze():
    OUT.mkdir(exist_ok=True,parents=True)
    model_path=m.OUT/"frozen.json"
    pair_path=prev.OUT/"frozen.json"
    assert prev.tokyo.digest(pair_path)==prev.tokyo.LOCK
    cfg=json.loads(pair_path.read_text())
    assert prev.tokyo.digest(model_path)==cfg["base_sha"]
    old=json.loads(model_path.read_text())["models"]
    blocks=e.data()
    params={}
    for key,model in old.items():
        k=int(key.split("_")[0])
        params[key]=bootstrap_ridge(k,model,blocks[322,k])
    meta=dict(**PROTOCOL,exp21=prev.tokyo.LOCK,exp20=cfg["base_sha"],
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        weights={key:hashlib.sha256(a.tobytes()).hexdigest() for key,a in params.items()})
    dest=OUT/"protocol.json"
    content=json.dumps(meta,indent=2)
    if dest.exists() and dest.read_text()!=content:
        raise ValueError("Locked EXP-22 protocol changed")
    dest.write_text(content)
    np.savez_compressed(OUT/"residuals.npz",**params)
    print(len(params),"locked bootstrap ensembles")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        freeze()
