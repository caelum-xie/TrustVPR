"""Source-only short-window exchange classification, L10 GeM."""
from pathlib import Path
import json
import hashlib
import numpy as np
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from .exp24_model import e, m, priority, ridge, project, OUT as SOURCE

OUT = Path("results/exp26")
WINDOWS = (4,8,16)
METHODS = ("direct","hard","cost","reject")


def pairs(spec,bank):
    sets = [e.oof(10)]+[bank[s] for s in spec["sources"][1:]]
    domains = ["NL"]+[e.FAMILY[s] for s in spec["sources"][1:]]
    x,a,f = (np.concatenate(c) for c in zip(*sets))
    dom = np.concatenate([np.repeat(d,len(t[0])) for d,t in zip(domains,sets)])
    group = np.concatenate([np.repeat(np.arange(6),340)]+[
        np.repeat(j+6,len(t[0])) for j,t in enumerate(sets[1:])])
    x = (x-spec["center"])/spec["scale"]
    v = (np.vstack([bank[s][0] for s in e.VAL])-spec["center"])/spec["scale"]
    cp = np.empty(len(x))
    for d in np.unique(dom):
        tr = dom!=d
        gate = m.linear(x[tr],(a[tr]>0).astype(int),m.mass(dom[tr]))
        cp[~tr] = priority(m.score(x[~tr],gate),m.score(v,gate))
    rng = np.random.default_rng(2601)
    rows = []
    for b in e.B:
        for gid in np.unique(group):
            idx = np.flatnonzero(group==gid)
            ref = e.decisions(cp[None,idx],b,True)[0]
            for w in WINDOWS:
                for lo in range(0,len(idx),w):
                    q = idx[lo:lo+w]
                    take = ref[lo:lo+w]
                    u,d = q[~take],q[take]
                    size = len(u)*len(d)
                    if size:
                        choose = rng.choice(size,min(16,size),replace=False)
                        rows.append(np.column_stack((u[choose//len(d)],d[choose%len(d)],
                                                     np.full(len(choose),b),np.full(len(choose),w))))
    i,j,b,w = np.vstack(rows).T
    assert np.all(group[i]==group[j]) and np.all(i!=j)
    g = (f==0).astype(int)-(a==0)
    r = a-f
    # Positive risk saving is desirable. Count newly severe mistakes on either side.
    severe = ((f[i]==10)&(a[i]!=10))|((a[j]==10)&(f[j]!=10))
    return features(x[i],x[j],b),np.sign(g[i]-g[j]),(r[i]-r[j])/10,dom[i],w,g[j]==1,severe


def features(a,d,b):
    a,d = np.clip(a,-4,4),np.clip(d,-4,4)
    return np.column_stack((a,d,np.abs(a-d),a*d,np.broadcast_to(np.asarray(b)/100-.5,len(a))))


def linear(x,y,weight):
    fit = LogisticRegression(C=.02,max_iter=500,tol=1e-5).fit(x,y,sample_weight=weight)
    assert np.array_equal(fit.classes_,[-1,0,1]) and fit.n_iter_.max()<500
    return np.column_stack((fit.intercept_,fit.coef_)).tolist()


def value(x,coef):
    t = np.asarray(coef)
    probs = softmax(x@t[:,1:].T+t[:,0],axis=1)
    return probs[:,2]-probs[:,0]


def fit(spec,bank):
    x,y,r,domain,w,harm,severe = pairs(spec,bank)
    group = np.char.add(domain.astype(str),w.astype(str))
    weights = m.mass(group)
    held = np.empty(len(y))
    for d in np.unique(domain):
        tr = domain!=d
        held[~tr] = value(x[~tr],linear(x[tr],y[tr],m.mass(group[tr])))
    # False positives from a source-held-out classifier. Neutral pairs get less weight.
    hard = (held>0)&(y<=0)
    mult = 1+hard*np.where(y<0,3.,1.)
    cost = 1+2.*harm+3.*severe+np.maximum(-r,0)
    result = dict(sources=spec["sources"],counts=np.bincount(y+1).tolist(),
                  pairs=len(y),hard=int(hard.sum()),hard_negative=int((hard&(y<0)).sum()),
                  risk=ridge(x,r,weights,.03))
    for name,factor in zip(METHODS[:3],(np.ones(len(y)),mult,cost)):
        mass = weights*factor
        result[name] = linear(x,y,mass*len(y)/mass.sum())
    return result


def scores(feat,model,name=None):
    risk = project(feat,model["risk"])
    names = METHODS[:3] if name in (None,"reject") else (name,)
    raw = {k:value(feat,model[k]) for k in names}
    if name in (None,"reject"):
        stack = np.stack(list(raw.values()))
        # Refuse non-consensus pairs. Penalize disagreement in candidate ranking.
        raw["reject"] = np.where(stack.min(0)>0,stack.mean(0)-stack.std(0),-np.inf)
    return {k:np.where((risk>=0)&(v>0),v,-np.inf) for k,v in raw.items()}


def train():
    OUT.mkdir(exist_ok=True,parents=True)
    prior = SOURCE/"frozen.json"
    assert hashlib.sha256(prior.read_bytes()).hexdigest()==json.loads((SOURCE/"audit.json").read_text())["frozen"]
    specs = json.loads(prior.read_text())["models"]
    bank = e.data()[322,10]
    info = dict(seed=2601,windows=WINDOWS,depth=10,methods=METHODS,
                primary="Equal scenes and budgets. Paired R1 vs EXP25 joint and Guard. One-sided simultaneous 95% lower bounds across 4 methods x 3 windows for each comparator.",
                exp24=hashlib.sha256(prior.read_bytes()).hexdigest(),
                script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),models={})
    for target in m.TARGETS:
        spec = specs["10_"+target]
        assert all(e.FAMILY[s]!=target for s in spec["sources"][1:])
        model = fit(spec,bank)
        info["models"][target] = model
        print(target,model["counts"],model["hard_negative"],flush=True)
    (OUT/"frozen.json").write_text(json.dumps(info,indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        train()
