"""Source-only fitting of two conditional value models and their exchange score."""
import json
import hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from .exp22_eval import load, prev, m, e
from .exp21_model import priority

OUT = Path("results/exp24")
WINDOW = 32


def ridge(x, y, w, penalty):
    z = np.column_stack((np.ones(len(x)), x))
    t = z.T*(w/w.sum())
    reg = np.diag([0.]+[penalty]*x.shape[1])
    return np.linalg.solve(t@z+reg, t@y).tolist()


def project(x, coef):
    return np.asarray(coef)[0]+x@np.asarray(coef)[1:]


def side_fit(x, y, domain):
    w = m.mass(domain)
    # y contains correction, regression and normalized localization risk saved.
    return dict(events=[m.linear(x, y[:,j].astype(int), w/9, C=.3) for j in (0,1)],
                risk=ridge(x,y[:,2],w,.05))


def predict(x, model):
    p = m.probabilities(m.logits(x,model["events"]))
    return np.column_stack((p[:,0]-p[:,1],project(x,model["risk"])))


def joint_features(a,d):
    return np.concatenate((a,d,a*d),axis=-1)


def design(x, b):
    return np.column_stack((np.clip(x,-5,5),np.full(len(x),b/100-.5)))


def fit(k, spec, block):
    sets = [e.oof(k)]+[block[s] for s in spec["sources"][1:]]
    domains = ["NL"]+[e.FAMILY[s] for s in spec["sources"][1:]]
    x,a,f = (np.concatenate(col) for col in zip(*sets))
    x = (x-spec["center"])/spec["scale"]
    val = (np.vstack([block[s][0] for s in e.VAL])-spec["center"])/spec["scale"]
    dom = np.concatenate([np.repeat(d,len(t[0])) for d,t in zip(domains,sets)])
    group = np.concatenate([np.repeat(np.arange(6),340)]+[
        np.repeat(j+6,len(t[0])) for j,t in enumerate(sets[1:])])
    y = np.column_stack((m.events(a,f),(a-f)/10))
    # Simulate the two candidate pools with a held-source correctness gate.
    cp = np.empty(len(x))
    for name in np.unique(dom):
        tr = dom!=name
        gate = m.linear(x[tr],(a[tr]>0).astype(int),m.mass(dom[tr]))
        cp[~tr] = priority(m.score(x[~tr],gate),m.score(val,gate))
    masks, pairs = [], []
    rng = np.random.default_rng(2401)
    for j,b in enumerate(e.B):
        ref = np.zeros(len(x),bool)
        for group_id in np.unique(group):
            idx = np.flatnonzero(group==group_id)
            ref[idx] = e.decisions(cp[None,idx],b,True)[0]
            for start in range(0,len(idx),WINDOW):
                q = idx[start:start+WINDOW]
                add, drop = q[~ref[q]], q[ref[q]]
                if len(add)*len(drop):
                    # Uniform sample of actual feasible pairs, without label selection.
                    u = rng.choice(len(add)*len(drop),min(64,len(add)*len(drop)),replace=False)
                    pairs.append(np.column_stack((add[u//len(drop)],drop[u%len(drop)]))+j*len(x))
        masks.append(ref)
    mask = np.concatenate(masks)
    xx = np.vstack([design(x,b) for b in e.B])
    yy, dd = np.tile(y,(9,1)), np.tile(dom,9)
    oof = np.empty((len(xx),2))
    models = {}
    for name, pool in (("add",~mask),("drop",mask)):
        for domain in np.unique(dd):
            train, test = pool&(dd!=domain),pool&(dd==domain)
            sub = side_fit(xx[train],yy[train],dd[train])
            oof[test] = predict(xx[test],sub)
        models[name] = side_fit(xx[pool],yy[pool],dd[pool])
    i,j = np.vstack(pairs).T
    assert np.all(~mask[i]&mask[j]&(dd[i]==dd[j]))
    target = np.column_stack((yy[:,0]-yy[:,1],yy[:,2]))
    # Fit the residual around the signed difference, regularized towards add - cost.
    baseline = oof[i]-oof[j]
    coef = ridge(joint_features(oof[i],oof[j]),target[i]-target[j]-baseline,m.mass(dd[i]),.02)
    return dict(**models,joint=coef,sources=spec["sources"],n=len(x),pairs=len(i),
                center=spec["center"],scale=spec["scale"])


def train():
    OUT.mkdir(exist_ok=True,parents=True)
    models = load()[0]
    bank = e.data()
    fitted = {}
    for k in m.DEPTHS:
        for target in m.TARGETS:
            key = f"{k}_{target}"
            spec = models[key]
            assert all(e.FAMILY[s]!=target for s in spec["sources"][1:])
            fitted[key] = fit(k,spec,bank[322,k])
        print("trained",k,flush=True)
    (OUT/"frozen.json").write_text(json.dumps(dict(models=fitted,window=WINDOW,
        primary="L10 equal scenes and budgets, buffered joint vs Guard, estimated risk saving >= 0",
        source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        train()
