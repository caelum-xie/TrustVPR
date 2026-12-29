"""EXP-07: infer continuity from consecutive first-stage descriptors, then fuse AB/ABC."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from threadpoolctl import threadpool_limits

from . import temporal as tr
from .temporal import r, og, est, MODELS, B
from .retrieval import l2_normalize, top_k_scores

OUT = Path("results/fusion")
POLICIES = ("F0","AB","ABC","hard","soft","history_hard","history_soft")


def pairs(cache,a,split):
    """Balanced local (1-3 frames) and distant (>20) pairs within each traversal."""
    rng = np.random.default_rng(og.SEED)
    x,y = [],[]
    for bank in cache["salad" if a=="shared" else "dinov2"].values():
        v = l2_normalize(bank.select(r.nordland.ROUTE_SPLITS[split]).vectors[:,:r.DIM if a=="shared" else None])
        i = np.repeat(np.arange(len(v)-3),3)
        j = i+np.tile([1,2,3],len(v)-3)
        far = rng.integers(len(v),size=len(i))
        while (bad := abs(far-i)<=20).any():
            far[bad] = rng.integers(len(v),size=bad.sum())
        for dest,label in [(j,1),(far,0)]:
            x.extend(np.einsum("ij,ij->i",v[i],v[dest]))
            y.extend([label]*len(i))
    return np.array(x,dtype=float),np.array(y)


def fit_reliability(nl,a):
    x,y = pairs(nl,a,"train")
    center,scale = x.mean(),x.std()
    lr = LogisticRegression(C=1.0).fit(((x-center)/scale)[:,None],y)
    slope = float(lr.coef_[0,0]/scale)
    bias = float(lr.intercept_[0]-center*slope)
    v,z = pairs(nl,a,"validation")
    fpr,tpr,thr = roc_curve(z,expit(slope*v+bias))
    i = int(np.argmax(tpr-fpr))
    return dict(slope=slope,bias=bias,threshold=float(thr[i]),validation_tpr=float(tpr[i]),
                validation_fpr=float(fpr[i]),train_pairs=len(x),validation_pairs=len(v))


def reliability(v,cal):
    """v is a single sequence of L2-normalized descriptors. No route IDs or metadata."""
    rho = np.zeros(len(v))
    sim = np.einsum("ij,ij->i",v[1:],v[:-1]).astype(float)
    rho[1:] = expit(cal["slope"]*sim+cal["bias"])
    return rho


def recent_votes(rho,threshold):
    """Fraction of previous five transitions classified as local. Zero marks a cold start."""
    votes = np.zeros_like(rho,dtype=float)
    for values,out in zip(np.atleast_2d(rho),np.atleast_2d(votes)):
        recent = []
        for j,p in enumerate(values):
            if p==0:
                recent.clear()
            out[j] = np.mean(recent) if recent else 1.
            if p!=0:
                recent.append(p>=threshold)
                recent = recent[-5:]
    return votes


def fuse(ab,abc,rho,threshold,align):
    mapped = align["slope"]*ab+align["bias"]
    votes = recent_votes(rho,threshold)
    return {"hard":np.where(rho>=threshold,abc,mapped),"soft":rho*abc+(1-rho)*mapped,
            "history_hard":np.where(votes>=.5,abc,mapped),
            "history_soft":votes*abc+(1-votes)*mapped}


def predict(models,key,x):
    scaler,model = models[key]
    return est.score(key[2],model,scaler.transform(x))


def train(nl,params):
    choice = {(a,t,m):"ABC" for a in og.ARCH for t in est.TARGETS for m in MODELS}
    models = tr.fit(nl,params,choice)
    pairs = r.nordland.NL_EXPERIMENTS
    val = tr.features(nl,pairs,r.nordland.ROUTE_SPLITS["validation"])
    cal = {a:fit_reliability(nl,a) for a in og.ARCH}
    align = {}
    for a,t,m in choice:
        ab,abc = [predict(models,(a,t,m,c),np.vstack([val[e,a][1][c] for e in pairs])) for c in ("AB","ABC")]
        slope = float(abc.std()/ab.std())
        align[a,t,m] = dict(slope=slope,bias=float(abc.mean()-slope*ab.mean()))
    protocol = dict(reliability=cal,align={"_".join(k):v for k,v in align.items()},
                    prior="ABC frozen EXP-05 validation deciles",seed=og.SEED)
    (OUT/"calibration.json").write_text(json.dumps(protocol,indent=2)+"\n",encoding="utf8")
    print(cal,flush=True)
    return models,cal,align


def calls(score,prior,reset):
    if reset:
        mask = np.array([[tr.reset_calls(p,prior,b) for b in B] for p in score])
    else:
        mask = og.online(-score,prior)
    assert np.all(mask.sum(2)==score.shape[1]*np.array(B)//100)
    return np.packbits(mask,axis=2)


def replay(cache,pairs,part,models,cal,align,params):
    for (e,a),route in r.routes(cache,pairs,part).items():
        ref,q = (cache["salad" if a=="shared" else "dinov2"][k].select(part) for k in pairs[e])
        end = r.DIM if a=="shared" else None
        v = l2_normalize(q.vectors[:,:end])
        ix,_ = top_k_scores(r.cosine_scores(q.vectors[:,:end],ref.vectors[:,:end]),10)
        ids = np.array([f.number for f in ref.frames])[ix]
        np.testing.assert_array_equal(ids[:,0],route.first)
        name = e+"_"+a+".npz"
        old = dict(np.load(tr.OUT/name))
        paths = tr.schedules(len(ids))
        pack = {}
        for k,z in dict(ids=route.ids,first=route.first,full=route.full,**paths).items():
            np.testing.assert_array_equal(old[k],z)
            pack[k] = z
        allidx = np.concatenate([p.ravel() for p in paths.values()])
        extra = []
        for cond,idx in paths.items():
            reset = cond.startswith("reset")
            for p in idx:
                extra.append(tr.histories(route.x[p],ids[p],reset))
            rho = np.stack([reliability(v[p],cal[a]) for p in idx])
            if reset:
                rho[:,::tr.RESET] = 0
            pack["rho_"+cond] = rho
            pack["votes_"+cond] = recent_votes(rho,cal[a]["threshold"])
        matrices = {c:np.column_stack([route.x[allidx]]+[np.vstack([z[k] for z in extra]) for k in c])
                    for c in ("AB","ABC")}
        for t in est.TARGETS:
            for m in MODELS:
                scores = {c:predict(models,(a,t,m,c),matrices[c]) for c in matrices}
                priors = {c:{int(k):v for k,v in params[a,t,m,c]["prior"].items()} for c in matrices}
                start = 0
                for cond,idx in paths.items():
                    values = {c:s[start:start+idx.size].reshape(idx.shape) for c,s in scores.items()}
                    start += idx.size
                    values.update(fuse(values["AB"],values["ABC"],pack["rho_"+cond],
                                       cal[a]["threshold"],align[a,t,m]))
                    for c in POLICIES:
                        key = "_".join((t,m,c,cond))
                        if c=="F0":
                            pack[key] = old[key]
                            continue
                        mask = calls(values[c],priors.get(c,priors["ABC"]),cond=="reset_both")
                        if c in matrices:
                            np.testing.assert_array_equal(mask,old[key])
                        pack[key] = mask
        np.savez_compressed(OUT/name,**pack)
        print(e,a,flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    params = {(v["architecture"],v["target"],v["model"],v["config"]):v
              for v in json.loads((tr.PREV/"calibration.json").read_bytes())}
    nl = r.banks(r.nordland,r.nordland.NL_EXPERIMENTS)
    fitted = train(nl,params)
    replay(nl,r.nordland.NL_EXPERIMENTS,r.nordland.ROUTE_SPLITS["test"],*fitted,params)
    gp = r.gardens_point.GP_EXPERIMENTS
    replay(r.banks(r.gardens_point,gp),gp,slice(None),*fitted,params)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
