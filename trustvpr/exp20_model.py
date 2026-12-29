"""EXP-20 source-held-out correction/harm models and learned routing fallback."""
import json
import hashlib
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from . import exp19 as e
from .exp20_fetch import OUT

METHODS = ("confidence","raw","balanced","hard","calibrated","learned")
DEPTHS = (6,8,10)
TARGETS = ("NL","GP","Corridor","Oxford","KITTI")


def mass(domain):
    _,idx,count = np.unique(domain,return_inverse=True,return_counts=True)
    return (1/count[idx])*len(idx)/len(count)


def linear(x,y,w,C=1):
    if np.unique(y).size==1:
        p = (w@y+.5)/(w.sum()+1)
        return [float(np.log(p/(1-p))),*np.zeros(x.shape[1])]
    m = LogisticRegression(C=C,max_iter=2000).fit(x,y,sample_weight=w)
    return [float(m.intercept_[0]),*m.coef_[0].tolist()]


def score(x,m):
    return x@np.asarray(m[1:])+m[0]


def events(a,b):
    return np.column_stack([(a>0)&(b==0),(a==0)&(b>0)]).astype(int)


def balance(w,y):
    return w*len(w)/(2*np.maximum(np.bincount(y,weights=w,minlength=2)[y],1e-9))


def fit_base(x,y,dom):
    w = mass(dom)
    out = {"confidence":linear(x,y[:,0],w)}
    for name in METHODS[1:4]:
        out[name]=[]
    for j in (1,2):
        label = y[:,j]
        out["raw"].append(linear(x,label,w))
        bw = balance(w,label)
        out["balanced"].append(linear(x,label,bw))
        # Cross-domain error, including a smoothed constant if no harm was observed.
        err = np.empty(len(x))
        for source in np.unique(dom):
            ix = dom!=source
            model = linear(x[ix],label[ix],mass(dom[ix]))
            err[~ix] = abs(label[~ix]-expit(score(x[~ix],model)))
        # Duplicate the hardest quartile twice within each class.
        repeat = np.ones(len(x),int)
        for c in (0,1):
            idx = np.flatnonzero(label==c)
            repeat[idx[np.argsort(-err[idx],kind="stable")[:int(np.ceil(len(idx)/4))]]] = 3
        idx = np.repeat(np.arange(len(x)),repeat)
        weights = balance(w[idx],label[idx])*len(x)/len(idx)
        out["hard"].append(linear(x[idx],label[idx],weights))
    return out


def logits(x,models):
    return np.stack([score(x,m) for m in models],1)


def probabilities(z,cal=None):
    if cal is not None:
        z = np.stack([score(z[:,i:i+1],m) for i,m in enumerate(cal)],1)
    p = expit(z)
    return p/np.maximum(1,p.sum(1,keepdims=True))


def calibrator(z,y,domain):
    return [linear(z[:,j:j+1],y[:,j],mass(domain)) for j in (0,1)]


def cuts(v):
    a = np.sort(-v)
    rank = np.searchsorted(a,-v,side="right")
    return -a[np.percentile(rank,e.B,method="higher")[::-1]-1]


def rank(x,c):
    return np.interp(x,c,e.RANK,left=0,right=1)


def ranks(x,v,model,cal):
    result = {}
    for name in METHODS[:-1]:
        if name=="confidence":
            result[name] = (rank(score(x,model[name]),cuts(score(v,model[name]))),None)
            continue
        m = model["hard" if name=="calibrated" else name]
        fit = cal if name=="calibrated" else None
        p = probabilities(logits(x,m),fit)
        pv = probabilities(logits(v,m),fit)
        result[name] = (rank(p[:,0]-p[:,1],cuts(pv[:,0]-pv[:,1])),p)
    return result


def reliability_features(x,c,g,p):
    return np.column_stack([np.clip(x,-5,5),c,g,g-c,abs(g-c),p,p[:,0]*p[:,1]])


def train(k,target,block):
    names = [s for s in e.N if e.FAMILY[s] not in ("NL",target)]
    sets = [e.oof(k)]+[block[s] for s in names]
    dom = np.concatenate([np.repeat(d,len(t[0])) for d,t in zip(["NL"]+[e.FAMILY[s] for s in names],sets)])
    x,a,b = (np.concatenate(col) for col in zip(*sets))
    base = e.new_gates()[str(k)]
    x = (x-base["center"])/base["scale"]
    v = (np.vstack([block[s][0] for s in e.VAL])-base["center"])/base["scale"]
    y = np.column_stack([(a>0).astype(int),events(a,b)])
    sub = {}
    oof = np.empty((len(x),2))
    for d in np.unique(dom):
        fit = dom!=d
        sub[d] = fit_base(x[fit],y[fit],dom[fit])
        oof[~fit] = logits(x[~fit],sub[d]["hard"])
    # Nested calibration for the reliability targets. Never fit on the held source.
    meta = []
    for d in np.unique(dom):
        fit = dom!=d
        nested = np.empty_like(oof)
        for other in np.unique(dom[fit]):
            tr = fit & (dom!=other)
            idx = dom==other
            if np.unique(dom[tr]).size==1:
                # Out-of-fold mining inside the final single domain.
                parts = np.arange(tr.sum())%3
            else:
                parts = dom[tr]
            m = fit_base(x[tr],y[tr],parts)
            nested[idx] = logits(x[idx],m["hard"])
        cal = calibrator(nested[fit],y[fit,1:],dom[fit])
        pred = ranks(x[~fit],v,sub[d],cal)
        c = pred["confidence"][0]
        g,p = pred["calibrated"]
        # Learn which priority direction is useful for a correctable vs noncorrectable case.
        # Only disagreements over a validation decile are used to fit this classifier.
        active = abs(g-c)>.10
        utility = np.where(g>c,y[~fit,1],1-y[~fit,1])
        meta.append((reliability_features(x[~fit],c,g,p)[active],utility[active],dom[~fit][active]))
    mx,my,md = (np.concatenate(col) for col in zip(*meta))
    return dict(center=base["center"],scale=base["scale"],sources=["NL_train"]+names,
                models=fit_base(x,y,dom),cal=calibrator(oof,y[:,1:],dom),
                reliability=linear(mx,my,mass(md),C=.1),meta_n=len(my),
                counts=y.sum(0).tolist(),n=len(y))


def predict(model,x,v):
    x,v = [(z-model["center"])/model["scale"] for z in (x,v)]
    pred = ranks(x,v,model["models"],model["cal"])
    c = pred["confidence"][0]
    g,p = pred["calibrated"]
    trust = expit(score(reliability_features(x,c,g,p),model["reliability"]))
    flag = (abs(g-c)>.10)&(trust<.5)
    pred["learned"] = (np.where(flag,c,g),p)
    return pred,trust,flag


def lock():
    data = e.data()
    result = dict(primary="L10 learned minus matched confidence. Equal mean over nine budgets.",
                  independent="KITTI 00, xz 25/50/200 m, first 1500 stride 5, from 1800 stride 2, within 10m",
                  bins=10,blocks=20,models={})
    for k in DEPTHS:
        for target in TARGETS:
            result["models"][f"{k}_{target}"] = train(k,target,data[322,k])
        print("fitted",k,flush=True)
    result["sources_sha256"] = {name:hashlib.sha256((e.Path(__file__).parent/name).read_bytes()).hexdigest()
                                for name in ("exp20_model.py","exp20_fetch.py")}
    dest = OUT/"frozen.json"
    content = json.dumps(result,indent=2)
    if dest.exists() and dest.read_text()!=content:
        raise ValueError("Frozen models differ")
    dest.write_text(content)
    print(hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        lock()
