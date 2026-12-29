"""Three one-vs-rest calibrators from source-only out-of-domain predictions."""
from .exp29_model import (p,pairs,e,m,features,ridge,project,platt,np,expit,logit,
                          DOMAINS,json,joblib,threadpool_limits,hashlib,SRC)
from .exp28_model import tree
from .exp30 import CACHE as PREV,OUT as OLD
CACHE=PREV.parent/"exp31"
OUT=OLD.parent/"exp31"
LAMBDA=.1


def calibrate(prob,params):
    a,b=np.asarray(params).T
    z=expit(logit(prob.clip(1e-8,1-1e-8))*a+b)
    return z/z.sum(-1,keepdims=True)


def fit(spec,bank):
    x,y,r,dom,w,harm,severe,i,j,b=pairs(spec,bank)
    sets=[e.oof(10)]+[bank[s] for s in spec["sources"][1:]]
    a,f=[np.concatenate([s[k] for s in sets]) for k in (1,2)]
    g=(f==0).astype(int)-(a==0)
    hit=g[i]-g[j]
    assert np.array_equal(np.sign(hit),y)
    group=np.char.add(dom.astype(str),w.astype(str))
    prob=np.zeros((len(y),3))
    safe=np.zeros(len(y),bool)
    for d in np.unique(dom):
        tr=dom!=d
        weights=m.mass(group[tr])
        safe[~tr]=project(x[~tr],ridge(x[tr],r[tr],weights,.03))>=0
        weights*=1+2.*harm[tr]+3.*severe[tr]+np.maximum(-r[tr],0)
        model=tree(x[tr],y[tr],weights*tr.sum()/weights.sum())
        prob[~tr]=model.predict_proba(x[~tr])
    mass=m.mass(group[safe])
    params=[]
    gain=[]
    cost=[]
    for k in range(3):
        mask=y[safe]==k-1
        params.append(platt(logit(prob[safe,k].clip(1e-8,1-1e-8)),mask.astype(float),mass))
        gain.append(float(np.average(hit[safe][mask],weights=mass[mask])))
        cost.append(float(np.average(np.maximum(0,-10*r[safe][mask]),weights=mass[mask])))
    return dict(sources=spec["sources"],pairs=len(y),safe=int(safe.sum()),params=params,
                gain=gain,cost=cost,counts=np.bincount(y[safe]+1).tolist())


if __name__=="__main__":
    CACHE.mkdir(exist_ok=True,parents=True)
    OUT.mkdir(exist_ok=True,parents=True)
    with threadpool_limits(limits=1):
        refs,specs=p.models()
        bank=e.data()[322,10]
        cfg=dict(classes=["negative","zero","positive"],risk_weight=LAMBDA,models={})
        for target in DOMAINS:
            spec=specs["10_"+target]
            assert all(e.FAMILY[s]!=target for s in spec["sources"][1:])
            cfg["models"][target]=fit(spec,bank)
            print(target,cfg["models"][target],flush=True)
        (OUT/"frozen.json").write_text(json.dumps(cfg,indent=2))
