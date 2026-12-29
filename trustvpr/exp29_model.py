"""EXP-29 frozen source-domain calibration and within-window advantage regression."""
from pathlib import Path
import json,hashlib,joblib
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import expit,logit
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingRegressor
from .exp28_model import p,pairs,e,m,features
from .exp24_model import ridge,project

OUT=Path("results/exp29")
CACHE=Path("data/features/exp29")
SRC=Path("results/exp28")
POLICIES=("none","fixed","calibrated","soft","adaptive")
METHODS=[f"{name}_{policy}" for name in ("tree","rank") for policy in POLICIES]
DOMAINS=("NL","GP","Corridor","Oxford")


def platt(score,label,w):
    def obj(v):
        z=score*v[0]+v[1]
        err=w*(expit(z)-label)
        return w@(np.logaddexp(0,z)-label*z),np.array([err@score,err.sum()])
    res=minimize(obj,[1.,-1.],jac=True,method="L-BFGS-B",bounds=[(.0001,200),(-20,20)])
    assert res.success
    return res.x.tolist()


def fit(spec,bank,ref):
    x,y,r,dom,w,_,_,i,j,b=pairs(spec,bank)
    sets=[e.oof(10)]+[bank[s] for s in spec["sources"][1:]]
    a,f=[np.concatenate([s[k] for s in sets]) for k in (1,2)]
    g=(f==0).astype(int)-(a==0)
    delta=g[i]-g[j]
    assert np.array_equal(np.sign(delta),y)
    # Unique group: original traversal segment, budget, window length and ordinal.
    starts=np.cumsum([0]+[340]*6+[len(s[0]) for s in sets[1:]])
    seg=np.searchsorted(starts,i,side="right")-1
    assert np.all((j>=starts[seg])&(j<starts[seg+1]))
    k=(i-starts[seg])//w
    assert np.all(k==(j-starts[seg])//w)
    _,ids,num=np.unique(np.column_stack((seg,b,w,k)),axis=0,return_inverse=True,return_counts=True)
    group=np.char.add(dom.astype(str),w.astype(str))
    mass=m.mass(group)
    np.testing.assert_allclose(ridge(x,r,mass,.03),ref["risk"],atol=1.e-9)
    held=np.empty(len(y))
    for d in np.unique(dom):
        tr=dom!=d
        coef=ridge(x[tr],r[tr],m.mass(group[tr]),.03)
        held[~tr]=-project(x[~tr],coef)
    cal=platt(held,(r<0).astype(int),mass)
    # Mean pairwise utility difference against all other sampled candidates.
    # Feature-only prediction is available before the controller spends a swap.
    avg=np.bincount(ids,weights=delta)/num
    active=num[ids]>1
    target=(delta-avg[ids])*num[ids]/np.maximum(num[ids]-1,1)
    weights=mass/num[ids]
    learner=HistGradientBoostingRegressor(max_iter=60,max_leaf_nodes=15,
        learning_rate=.08,min_samples_leaf=60,l2_regularization=2,random_state=2901,
        early_stopping=False).fit(x[active],target[active],
                                  sample_weight=weights[active]*active.sum()/weights[active].sum())
    return learner,dict(platt=cal,pairs=len(x),competing=int(active.sum()),windows=len(num),
        sources=spec["sources"],base_rate=float(np.average(r<0,weights=mass)),
        oof_brier=float(np.average((expit(held*cal[0]+cal[1])-(r<0))**2,weights=mass)))


def train():
    for path in (OUT,CACHE):
        path.mkdir(exist_ok=True,parents=True)
    refs,specs=p.models()
    bank=e.data()[322,10]
    cfg=dict(methods=METHODS,windows=[4,8,16],reps=1000,
        primary="Paired against tree_fixed. Equal scenes, budgets and window lengths.",
        thresholds="calibrated p(worse)<=0.20; adaptive 0.10 + 0.20*positive margin + 0.05*budget fraction; soft penalty 0.5*p(worse)",
        rank="tree margin + 0.5 * predicted within-window utility difference",models={})
    for target in DOMAINS:
        spec=specs["10_"+target]
        assert all(e.FAMILY[s]!=target for s in spec["sources"][1:])
        reg,info=fit(spec,bank,refs[target])
        path=OUT/(target+".joblib")
        joblib.dump(reg,path,compress=3)
        info["sha256"]=hashlib.sha256(path.read_bytes()).hexdigest()
        cfg["models"][target]=info
        print(target,info,flush=True)
    (OUT/"frozen.json").write_text(json.dumps(cfg,indent=2))


def prepare():
    cfg=json.loads((OUT/"frozen.json").read_text())
    old=json.loads((SRC/"frozen.json").read_text())["models"]
    for s in p.prev.SCENES:
        dom=e.FAMILY.get(s,"NL")
        fit=cfg["models"][dom]
        assert s not in fit["sources"] and fit["sources"]==old[dom]["sources"]
        path=SRC/(dom+"_tree_F0.joblib")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==old[dom]["models"]["tree_F0"]
        tree=joblib.load(path)
        path=OUT/(dom+".joblib")
        assert hashlib.sha256(path.read_bytes()).hexdigest()==fit["sha256"]
        reg=joblib.load(path)
        c=np.load(CACHE.parent/"exp28"/f"control_{s}.npz")
        x=c["x"]
        n=len(x)
        # Restrict prediction to pairs that can actually share a replay window.
        ix=c["ix"]
        keep=np.zeros((n,n),bool)
        for lo in range(0,n,16):
            sub=ix[:,lo:lo+16]
            keep[sub[:,:,None],sub[:,None,:]]=True
        i,j=np.where(keep)
        values={}
        for b in e.B:
            z=features(x[i],x[j],b)
            pr=tree.predict_proba(z)
            margin=pr[:,2]-pr[:,0]
            risk=project(z,old[dom]["risk"])
            prob=expit(-risk*fit["platt"][0]+fit["platt"][1])
            data=np.full((n,n,4),np.nan)
            data[i,j]=np.column_stack([margin,margin+.5*reg.predict(z),risk,prob])
            values[str(b)]=data
        np.savez_compressed(CACHE/(s+".npz"),**values)
        print(s,len(i),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        train()
        prepare()
