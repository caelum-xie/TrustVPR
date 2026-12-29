"""EXP-21 source-only calibration and budget-conditioned residual ranking."""
import json
import hashlib
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from threadpoolctl import threadpool_limits
from . import exp20_model as m
from .exp20_model import e
from .exp21_fetch import OUT

CAL = ("raw","temperature","positive","isotonic")
RANKERS = ("pair","budget","hard","budget_hard")
METHODS = ("confidence",*CAL,*RANKERS)
LOCK20 = "7aa1d8ef45e4289b4d3b906b9399495c5143ff08b4fa58c4e7db5f30a53f351a"


def calibrate(z,y,w,method):
    if method=="isotonic":
        iso = IsotonicRegression(out_of_bounds="clip").fit(z,y,sample_weight=w)
        return [iso.X_thresholds_.tolist(),iso.y_thresholds_.tolist()]
    if method=="raw":
        return [1.,0.]
    def objective(v):
        u = v[0]*z+v[1]
        r = w*(expit(u)-y)
        return w@(np.logaddexp(0,u)-y*u),np.array([r@z,r.sum()])
    bounds = [(.01,100.),(0.,0.) if method=="temperature" else (-20.,20.)]
    fit = minimize(objective,[1.,0.],jac=True,bounds=bounds,method="L-BFGS-B")
    assert fit.success
    return fit.x.tolist()


def probabilities(z,params,method):
    # Preserve the marginal order of each binary task. These are separate
    # forecasts, not a joint distribution. Report mass violations explicitly.
    p = []
    for col,(a,b) in enumerate(params):
        p.append(np.interp(z[:,col],a,b) if method=="isotonic" else expit(a*z[:,col]+b))
    return np.column_stack(p)


def priority(s,v):
    cuts = m.cuts(v)
    if (np.diff(cuts)>0).all():
        return m.rank(s,cuts)
    # Flat isotonic regions receive a common mid-percentile.
    knots,ix,num = np.unique(cuts,return_index=True,return_counts=True)
    mid = (ix+1+(num-1)*.5)/10.
    return np.interp(s,knots,mid,left=0,right=1)


def edges(x,gain,confidence,groups,dom):
    rng = np.random.default_rng(2101)
    pairs = []
    quant = np.zeros(len(x))
    for group in np.unique(groups):
        idx = np.flatnonzero(groups==group)
        quant[idx] = (rankdata(confidence[idx])-.5)/len(idx)
        i,j = np.where(gain[idx,None]>gain[idx][None,:])
        keep = rng.choice(len(i),min(4096,len(i)),replace=False)
        if len(keep):
            pairs.append(np.column_stack([idx[i[keep]],idx[j[keep]]]))
    i,j = np.vstack(pairs).T
    assert np.all(gain[i]>gain[j]) and np.all(dom[i]==dom[j])
    near = np.linalg.norm(x[i]-x[j],axis=1)
    hard = (quant[j]>=quant[i]) | ((gain[j]<0)&(quant[j]>=.5)) | (near<=np.percentile(near,20))
    return i,j,quant,hard


def residual(diff,offset,w):
    # Keep confidence as a fixed offset. A penalty on the correction limits
    # drift when there are few informative pairs.
    p = w/w.sum()
    def objective(v):
        z = offset+diff@v
        return p@np.logaddexp(0,-z)+.05*(v@v),diff.T@(p*(expit(z)-1))+.10*v
    r = minimize(objective,np.zeros(diff.shape[1]),jac=True,method="L-BFGS-B")
    assert r.success
    return r.x.tolist()


def train(k,model,block):
    sets = [e.oof(k)]+[block[s] for s in model["sources"][1:]]
    dom = np.concatenate([np.repeat(d,len(t[0])) for d,t in zip(["NL"]+
                    [e.FAMILY[s] for s in model["sources"][1:]],sets)])
    grp = np.concatenate([np.repeat(np.arange(6),340)]+[np.repeat(j+6,len(t[0])) for j,t in enumerate(sets[1:])])
    x,a,b = (np.concatenate(c) for c in zip(*sets))
    x = (x-model["center"])/model["scale"]
    y = m.events(a,b)
    z = np.zeros_like(y,dtype=float)
    c = np.zeros(len(x))
    for source in np.unique(dom):
        fit = dom!=source
        w = m.mass(dom[fit])
        for j in (0,1):
            z[~fit,j] = m.score(x[~fit],m.linear(x[fit],y[fit,j],w))
        c[~fit] = m.score(x[~fit],m.linear(x[fit],(a[fit]>0).astype(int),w))
    params = {name:[calibrate(z[:,j],y[:,j],m.mass(dom),name) for j in (0,1)] for name in CAL}
    gain = y[:,0]-y[:,1]
    i,j,q,hard = edges(x,gain,c,grp,dom)
    ranks = {}
    for name in RANKERS:
        ranks[name] = {}
        for budget in (e.B if "budget" in name else [0]):
            w = (gain[i]-gain[j]).astype(float)
            if budget:
                cut = 1-budget/100
                # Focus on pairs that straddle or lie near this budget's boundary.
                dist = np.maximum(np.minimum(q[i],q[j])-cut,0)+np.maximum(cut-np.maximum(q[i],q[j]),0)
                w *= .1+np.exp(-dist/.10)
            if "hard" in name:
                w *= np.where(hard,3.,1.)
            for d in np.unique(dom):
                idx = dom[i]==d
                w[idx] /= w[idx].sum()
            ranks[name][str(budget)] = residual(x[i]-x[j],c[i]-c[j],w)
    return dict(cal=params,rank=ranks,n=len(x),pairs=len(i),hard_pairs=int(hard.sum()),sources=model["sources"])


def predict(x,v,model,fit):
    x,v = [(a-model["center"])/model["scale"] for a in (x,v)]
    c,cv = (m.score(a,model["models"]["confidence"]) for a in (x,v))
    z,zv = (m.logits(a,model["models"]["raw"]) for a in (x,v))
    yield "confidence",[(c,priority(c,cv))]*9,None
    for name in CAL:
        p,pv = [probabilities(a,fit["cal"][name],name) for a in (z,zv)]
        for j in (0,1):
            assert (np.diff(p[np.argsort(z[:,j]),j])>=-1e-12).all()
        s,t = p[:,0]-p[:,1],pv[:,0]-pv[:,1]
        yield name,[(s,priority(s,t))]*9,p
    for name in RANKERS:
        settings = []
        for b in e.B:
            coef = fit["rank"][name][str(b if "budget" in name else 0)]
            s,t = c+x@coef,cv+v@coef
            settings.append((s,priority(s,t)))
        yield name,settings,None


def freeze():
    prev = m.OUT/"frozen.json"
    assert hashlib.sha256(prev.read_bytes()).hexdigest()==LOCK20
    old = json.loads(prev.read_text())["models"]
    blocks = e.data()
    cfg = dict(primary="L10 budget_hard vs confidence, nine-budget mean, nine historical and Tokyo separately",
               independent="Tokyo 24/7 subset v2. Day front gallery, sunset and night left/right. 25/50/200 m, group by location.",
               seed=2101,base_sha=LOCK20,models={})
    for key,model in old.items():
        k = int(key.split("_")[0])
        cfg["models"][key] = train(k,model,blocks[322,k])
    path = OUT/"frozen.json"
    content = json.dumps(cfg,indent=2)
    if path.exists() and path.read_text()!=content:
        raise ValueError("EXP-21 freeze changed")
    path.write_text(content)
    print(hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=="__main__":
    with threadpool_limits(limits=1):
        freeze()
